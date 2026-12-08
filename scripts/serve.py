"""Serve a trained policy over websocket.

    python scripts/serve.py --checkpoint <dir> [--embodiment <tag>] [--num-steps N] \
        [--device cuda] [--host 0.0.0.0 --port 8000]

Everything is read from the checkpoint dir via ``Policy.from_checkpoint``:
``metadata.pt`` (the training config -> model + processor rebuilt through the
same registry/factories), ``model.safetensors`` (weights), and ``norm_stats.pt``
(per-embodiment normalization stats). No manual config/stats injection.

Multi-embodiment: the saved stats + modality configs cover EVERY embodiment in
the training mix, so a single checkpoint can serve all of them. The websocket
client selects one per request by including ``"embodiment_tag"`` in the obs
dict; ``Policy.infer`` then picks that embodiment's action keys + denorm stats.
``--embodiment`` sets the default used when the client omits the tag.

Note: ``action_horizon`` is a model design choice (it's intrinsic to the action
head's output shape, read from the checkpoint's config) — it is NOT a serving
knob. ``--num-steps`` is the unrelated flow-matching denoising-step count.
"""

import argparse
import hashlib
import importlib.metadata
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for p in (str(_ROOT), str(_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from z_sight.policy.policy import COMPILE_MODES, Policy
from z_sight.inference_protocol import QWEN35_FLOW_SAMPLING, SIM_EMBODIMENTS, validate_sim_checkpoint_keys


def checkpoint_provenance(checkpoint: Path) -> tuple[dict, dict]:
    """Hash the files actually consumed by Policy.from_checkpoint once at startup."""
    hashes, signatures = {}, {}
    for name in ("model.safetensors", "metadata.pt", "norm_stats.pt"):
        path = checkpoint / name
        if name == "norm_stats.pt" and not path.exists():
            hashes[name] = None
            continue
        stat = path.stat()
        signatures[name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    return hashes, signatures


def serving_implementation() -> dict:
    """Fingerprint loaded repository Python sources and relevant runtime versions."""
    paths = {Path(__file__).resolve(), _ROOT / "src/z_sight/deploy/server.py"}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(_ROOT / "src") and path.suffix == ".py":
                paths.add(path)
    files = {str(path.relative_to(_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}
    versions = {}
    for name in ("torch", "transformers", "numpy", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        commit = subprocess.check_output(["git", "-c", f"safe.directory={_ROOT}", "rev-parse", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"source_commit": commit, "files": files, "versions": versions}


def main():
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Serve a Z-sight policy over websocket.")
    ap.add_argument(
        "--checkpoint", required=True,
        help="Checkpoint dir (metadata.pt + model.safetensors + norm_stats.pt).",
    )
    ap.add_argument(
        "--embodiment", default=None,
        help="Default embodiment tag (name or value) when the client omits one.",
    )
    ap.add_argument(
        "--num-steps", type=int, default=10,
        help="Flow-matching denoising steps for predict (default 10). NOT action_horizon.",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile-mode", choices=COMPILE_MODES, default="auto")
    ap.add_argument(
        "--warmup", action=argparse.BooleanOptionalAction, default=True,
        help="Warm the policy before accepting requests (use --no-warmup to skip).",
    )
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")
    ap.add_argument(
        "--image-size", type=int, nargs="+", default=[256], metavar="N",
        help="Raw camera frame size: one int (square) or two ints H W. Used for warmup "
             "(compiled kernels / CUDA graphs are specialised per input shape, so give the "
             "real camera resolution).",
    )
    args = ap.parse_args()
    if len(args.image_size) not in (1, 2):
        ap.error("--image-size takes one int (square) or two ints H W")
    image_size = args.image_size[0] if len(args.image_size) == 1 else tuple(args.image_size)

    from z_sight.data.gr00t.embodiment_tags import EmbodimentTag

    default_tag = EmbodimentTag.resolve(args.embodiment) if args.embodiment else None
    checkpoint = Path(args.checkpoint).resolve()
    checkpoint_hashes, checkpoint_signatures = checkpoint_provenance(checkpoint)
    policy = Policy.from_checkpoint(
        checkpoint,
        embodiment_tag=default_tag,
        num_steps=args.num_steps,
        device=args.device,
        compile_mode=args.compile_mode,
    )
    metadata = policy.server_metadata()
    if SIM_EMBODIMENTS.intersection(metadata.get("embodiments", {})):
        validate_sim_checkpoint_keys(policy.checkpoint_load_keys)
    if args.warmup:
        policy.warmup(image_size=image_size)

    for name, signature in checkpoint_signatures.items():
        stat = (checkpoint / name).stat()
        if signature != (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns):
            raise RuntimeError(f"Checkpoint changed while loading: {checkpoint / name}")

    model = getattr(policy.model, "model", None)
    model_config = getattr(model, "config", None)
    sampling_family = None
    if (type(model).__module__.startswith("z_sight.models.vla.")
            and str(getattr(model_config, "qwen_model_id", "")).lower().startswith("qwen/qwen3.5")
            and getattr(model_config, "model_type", None) in {"flow", "flow_fast"}
            and getattr(model_config, "expert_deltanet", None) == "torch"):
        sampling_family = QWEN35_FLOW_SAMPLING
    metadata["checkpoint"] = {
        "sha256": checkpoint_hashes["model.safetensors"],
        "files": checkpoint_hashes,
        "num_steps": args.num_steps,
        "compile_mode": args.compile_mode,
        "sampling_family": sampling_family,
        "load_keys": policy.checkpoint_load_keys,
        "implementation": serving_implementation(),
    }
    from z_sight.deploy.server import WebsocketPolicyServer

    WebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
