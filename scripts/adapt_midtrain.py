"""Create the weights-only post-training warm start from the Stage-2 (mid-training) checkpoint.

``init_from`` loads with ``strict=False``, which tolerates missing keys but not shape mismatches, so the 48-D action
projections of the mid-trained model cannot be loaded into a model with another action width (LIBERO 7, RoboTwin 14,
SIMPLE 36, real G1 78). This drops the three width-dependent tensors; the model builder initializes them at the
target width. Everything else is kept, so one output serves every post-training config. Normalization statistics and
optimizer state are not carried over.

    python scripts/adapt_midtrain.py --source pretrained/midtrain --output pretrained/midtrain-adapted
"""
import argparse
import hashlib
import json
from pathlib import Path

DROPPED = ("action_in_proj.weight", "action_out_proj.weight", "action_out_proj.bias")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True, help="directory holding the mid-trained model.safetensors")
    p.add_argument("--output", type=Path, required=True, help="directory to create; must not exist")
    args = p.parse_args()
    from safetensors.torch import load_file, save_file

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    weights = args.source / "model.safetensors"
    state = load_file(str(weights))
    removed = {key: list(state.pop(key).shape) for key in DROPPED}
    args.output.mkdir(parents=True)
    save_file(state, str(args.output / "model.safetensors"))
    receipt = {"source": str(args.source.resolve()), "source_sha256": sha256(weights), "removed": removed,
               "output_sha256": sha256(args.output / "model.safetensors")}
    (args.output / "adaptation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
