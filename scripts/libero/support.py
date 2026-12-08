"""Standard-library-only identities and append-only journals for LIBERO evaluation."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SCHEMA = "omni-libero-eval-v1"
SUITES = ("spatial", "object", "goal", "10")
STANDARD_LIMITS = dict(zip(SUITES, (220, 280, 300, 520)))
# A non-empty salt re-draws every episode's sampling noise; it measures how much of a model's
# failure set is per-rollout luck. Such a run is labelled diagnostic, never a protocol number.
SEED_SALT = os.environ.get("ZSIGHT_LIBERO_SEED_SALT", "")
# A limit scale > 1 multiplies every suite's step budget; such a run is diagnostic, not a
# protocol number, because the references all score at the 220/280/300/520 budgets.
LIMIT_SCALE = float(os.environ.get("ZSIGHT_LIBERO_LIMIT_SCALE", "1") or 1)


def suite_limit(suite, protocol, scale=1.0):
    return int(round(STANDARD_LIMITS[suite] * scale))
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
DATA_REVISION = "ee018b997c430bb12b5bf3c892d744798c5a2f91"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from z_sight.inference_protocol import SIM_COMPILE_MODE, SIM_DENOISING_STEPS, SEEDED_INFERENCE_MODES, supports_seeded_inference, validate_sim_checkpoint_keys

# Euler steps for the action flow at inference. The protocol pins 10; any other value is a
# diagnostic sweep of the sampler, never a protocol number.
DENOISE_STEPS = int(os.environ.get("ZSIGHT_LIBERO_DENOISE_STEPS", SIM_DENOISING_STEPS))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def evaluator_code():
    files = ("scripts/libero/evaluate.py", "scripts/libero/support.py", "src/z_sight/deploy/sim_observations.py", "src/z_sight/inference_protocol.py")
    return {name: file_sha256(ROOT / name) for name in files}


def source_commit():
    """Commit of this checkout, or "unknown" outside a git work tree (e.g. a source archive)."""
    try:
        return subprocess.check_output(["git", "-c", f"safe.directory={ROOT}", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def new_manifest(checkpoint_sha256, *, protocol="standard", exec_horizon=8, compile_mode=SIM_COMPILE_MODE,
                 seed_salt=SEED_SALT, limit_scale=LIMIT_SCALE, denoise_steps=DENOISE_STEPS, exec_horizon_by_suite=None):
    if protocol != "standard":
        raise ValueError("Invalid protocol")
    if not valid_sha(checkpoint_sha256) or exec_horizon < 1:
        raise ValueError("Require checkpoint SHA256 and positive exec horizon")
    tasks, count, initial, seed = range(10), 50, "benchmark", 7
    manifest = {
        "schema": SCHEMA, "split": "final", "checkpoint_sha256": checkpoint_sha256,
        "dataset": {"repo": "yuanty/LIBERO-fastwam", "revision": DATA_REVISION},
        "libero_commit": LIBERO_COMMIT, "mujoco": "3.3.2", "protocol": protocol,
        "wait_steps": 10,
        "exec_horizon": exec_horizon, "num_steps": denoise_steps, "compile_mode": compile_mode,
        "diagnostic": (compile_mode != SIM_COMPILE_MODE or bool(seed_salt) or limit_scale != 1
                       or denoise_steps != SIM_DENOISING_STEPS),
        "camera_size": 512, "initial_states": initial, "inference_seed_salt": seed_salt,
        "limit_scale": limit_scale,
        "renderer_vendor": "NVIDIA Corporation",
        "inference_seed_scheme": "sha256(omni-libero-v1,suite,task,episode,replan,environment_seed[,salt]):first32bits",
        "code": evaluator_code(),
        "source_commit": source_commit(),
        "jobs": [{"suite": suite, "task": task, "episodes": list(range(count)), "seed": seed,
                  "max_steps": suite_limit(suite, protocol, limit_scale)}
                 for suite in SUITES for task in tasks],
    }
    if exec_horizon_by_suite:
        if not set(exec_horizon_by_suite) <= set(SUITES) or min(exec_horizon_by_suite.values()) < 1:
            raise ValueError(f"exec_horizon_by_suite keys must be in {SUITES} with positive values")
        manifest["exec_horizon_by_suite"] = {suite: int(value) for suite, value in sorted(exec_horizon_by_suite.items())}
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest):
    if manifest.get("schema") != SCHEMA or not valid_sha(manifest.get("checkpoint_sha256")):
        raise ValueError("Invalid manifest schema/checkpoint")
    split, protocol = manifest.get("split"), manifest.get("protocol")
    if split != "final" or protocol != "standard":
        raise ValueError("Invalid manifest split/protocol")
    tasks, count, initial, seed = range(10), 50, "benchmark", 7
    expected = {(suite, task) for suite in SUITES for task in tasks}
    seen = set()
    for job in manifest["jobs"]:
        key = (job["suite"], job["task"])
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected/duplicate task: {key}")
        seen.add(key)
        limit = suite_limit(job["suite"], protocol, manifest.get("limit_scale", 1))
        if job["episodes"] != list(range(count)) or job["seed"] != seed or job["max_steps"] != limit:
            raise ValueError(f"Invalid episode set/seed/limit: {key}")
    if seen != expected or manifest["initial_states"] != initial:
        raise ValueError("Manifest task coverage or initial states mismatch")
    if manifest["wait_steps"] != 10 or manifest["exec_horizon"] < 1:
        raise ValueError("Invalid execution protocol")
    if manifest["mujoco"] != "3.3.2" or manifest["libero_commit"] != LIBERO_COMMIT:
        raise ValueError("Unsupported simulator revision")
    steps = manifest.get("num_steps")
    if manifest.get("camera_size") != 512 or type(steps) is not int or not 1 <= steps <= 50:
        raise ValueError("Unsupported image size or denoising steps")
    if manifest.get("renderer_vendor") != "NVIDIA Corporation":
        raise ValueError("This GPU campaign requires NVIDIA EGL rendering")
    salt = manifest.get("inference_seed_salt", "")
    scale = manifest.get("limit_scale", 1)
    if type(salt) is not str or type(scale) not in (int, float) or not 1 <= scale <= 10:
        raise ValueError("Invalid inference seed salt or limit scale")
    if manifest.get("compile_mode") not in SEEDED_INFERENCE_MODES or manifest.get("diagnostic") != (
            manifest["compile_mode"] != SIM_COMPILE_MODE or bool(salt) or scale != 1
            or steps != SIM_DENOISING_STEPS):
        raise ValueError("Invalid serving mode or diagnostic label")


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    validate_manifest(manifest)
    return manifest


def episode_seed(job, episode):
    # Benchmark reset noise is also fixed per episode, making restart order immaterial.
    return job["seed"] + episode


def inference_seed(job, episode, replan, salt=""):
    value = ["omni-libero-v1", job["suite"], job["task"], episode, replan, episode_seed(job, episode)]
    if salt:
        value.append(salt)
    return int(digest(value)[:8], 16)


def append_record(stream, record):
    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def read_journal(path):
    """A truncated final line is visible as incomplete, never silently counted."""
    data = Path(path).read_bytes()
    records, offset, tail = [], 0, b""
    for raw in data.splitlines(keepends=True):
        if not raw.endswith(b"\n"):
            tail = raw
            break
        try:
            record = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"Corrupt complete JSONL line in {path} at byte {offset}") from exc
        records.append(record)
        offset += len(raw)
    if records and records[0].get("type") != "protocol":
        raise ValueError(f"Missing protocol header: {path}")
    return records, offset, tail


def validate_renderer(renderer, required_vendor="NVIDIA Corporation"):
    if not isinstance(renderer, dict) or any(
        not isinstance(renderer.get(key), str) or not renderer[key]
        for key in ("vendor", "renderer", "opengl_version")
    ):
        raise ValueError("Missing active EGL GL_VENDOR/GL_RENDERER/GL_VERSION provenance")
    if renderer["vendor"] != required_vendor or any(
        marker in renderer["renderer"].lower() for marker in ("llvmpipe", "softpipe", "software")
    ):
        raise ValueError(
            f"GPU campaign requires NVIDIA EGL; found {renderer}. "
            "Expose the allocated GPU and select its NVIDIA EGL vendor JSON."
        )


def server_identity(server):
    """Shared scientific identity of a policy server: checkpoint and protocol, without
    ``checkpoint.implementation`` (serving commit, source hashes, library versions),
    which journals still record but which may differ across restarts and machines."""
    checkpoint = {key: value for key, value in server.get("checkpoint", {}).items() if key != "implementation"}
    return {"checkpoint": checkpoint, "video_history": server.get("video_history"),
            "embodiments": server.get("embodiments"), "inference_seed": server.get("inference_seed")}


def validate_records(records, manifest, job):
    header = records[0]
    if header.get("schema") != SCHEMA or header.get("manifest_sha256") != digest(manifest) or header.get("job") != job:
        raise ValueError("Journal does not match manifest/task; refusing resume or aggregation")
    server = header["server"]
    checkpoint = server.get("checkpoint", {})
    if checkpoint.get("sha256") != manifest["checkpoint_sha256"] or checkpoint.get("compile_mode") != manifest["compile_mode"]:
        raise ValueError("Server checkpoint/compile mode mismatch")
    if not supports_seeded_inference(checkpoint.get("compile_mode"), checkpoint.get("sampling_family")):
        raise ValueError("Server sampling family/mode lacks seed validation")
    if checkpoint.get("num_steps") != manifest["num_steps"]:
        raise ValueError("Denoising steps differ from manifest")
    validate_sim_checkpoint_keys(checkpoint.get("load_keys"))
    if not server.get("inference_seed", {}).get("supported"):
        raise ValueError("Server does not support reproducible per-request inference seeds")
    files = checkpoint.get("files", {})
    if files.get("model.safetensors") != manifest["checkpoint_sha256"] or any(not valid_sha(files.get(name)) for name in ("metadata.pt", "norm_stats.pt")):
        raise ValueError("Incomplete checkpoint/config/normalization provenance")
    tag = f"libero_{job['suite']}_fastwam"
    contract = server.get("embodiments", {}).get(tag, {})
    # action_horizon is a property of the MODEL, not of the protocol, which fixes the executed steps
    # (8), the per-suite budgets, the episode set and the seed scheme. Accept the chunk lengths
    # this campaign trains; the served contract is recorded in every journal header.
    if contract.get("action_keys") != {"action": 7} or contract.get("action_horizon") not in (32, 30, 24, 20, 16, 12, 8) \
            or contract.get("state_keys") != {"state": 8}:
        raise ValueError("Invalid LIBERO action/state contract")
    # The model's history and its future targets share one temporal stride (see
    # z_sight/models/vla/modality.py), so an arm that densifies the foresight anchors also densifies
    # the input history and must be SERVED at the stride it was trained with. Allowed: the
    # midtrain default 3x10, a single current frame, the 3x5 variant, and 3x8, which a 16-step
    # action chunk forces because vision_expert_stride must divide action_horizon.
    if server.get("video_history") not in ({"frames": 3, "stride_steps": 10},
                                           {"frames": 1, "stride_steps": 10},
                                           {"frames": 2, "stride_steps": 10},   # 20/10 -> 2x10
                                           {"frames": 3, "stride_steps": 5},
                                           {"frames": 3, "stride_steps": 8}, {"frames": 4, "stride_steps": 8},   # 32/8 -> 4x8
                                           # img_history_size == action_horizon / vision_expert_stride:
                                           # the MEM encoder sees as many history frames as the
                                           # foresight stream predicts. 30/10 -> 3x10, 16/8 -> 2x8,
                                           # 16/4 -> 4x4, 12/4 -> 3x4, 8/4 -> 2x4.
                                           {"frames": 2, "stride_steps": 8}, {"frames": 4, "stride_steps": 4},
                                           {"frames": 3, "stride_steps": 4},
                                           {"frames": 2, "stride_steps": 4}, {"frames": 1, "stride_steps": 16}):
        raise ValueError("Invalid LIBERO history contract")
    completed, errors, started = {}, [], Counter()
    renderer = None
    for record in records[1:]:
        kind = record.get("type")
        if kind == "renderer":
            renderer = record.get("renderer")
        elif kind == "resume":
            # A new process must query its own active context before any rollout.
            renderer = None
        elif kind in ("episode_start", "episode", "episode_error"):
            validate_renderer(renderer, manifest["renderer_vendor"])
            episode = record.get("episode")
            if type(episode) is not int or episode not in job["episodes"] or record.get("environment_seed") != episode_seed(job, episode):
                raise ValueError("Unexpected episode identity/seed")
            if episode in completed:
                raise ValueError(f"Attempt after completed episode {episode}")
            if kind == "episode_start":
                started[episode] += 1
            elif not started[episode]:
                raise ValueError("Episode outcome without episode_start")
            if kind == "episode":
                if type(record.get("success")) is not bool or type(record.get("steps")) is not int or not 1 <= record["steps"] <= job["max_steps"]:
                    raise ValueError("Invalid episode outcome")
                if not isinstance(record.get("seconds"), (int, float)) or not math.isfinite(record["seconds"]) or record["seconds"] < 0:
                    raise ValueError("Invalid episode timing")
                completed[episode] = record
            elif kind == "episode_error":
                errors.append(record)
        elif kind not in ("resume", "task_error", "recovery", "task_complete", "pause"):
            raise ValueError(f"Unexpected journal record {kind}")
    return completed, errors


def aggregate(manifest, paths):
    jobs = {(job["suite"], job["task"]): job for job in manifest["jobs"]}
    results, errors, task_errors, files, shared_server_identity, task_assets = {}, [], [], [], None, {}
    renderers = []
    uninitialized = []
    for path in sorted(map(Path, paths)):
        records, _, tail = read_journal(path)
        if not records:
            if path.name not in {f"task_{suite}_{task:02d}.jsonl" for suite, task in jobs}:
                raise ValueError(f"Unexpected uninitialized task file: {path}")
            artifact = {"path": str(path), "sha256": file_sha256(path), "truncated_tail_bytes": len(tail)}
            files.append(artifact)
            uninitialized.append(artifact)
            continue
        job = records[0].get("job", {})
        key = (job.get("suite"), job.get("task"))
        if key not in jobs:
            raise ValueError(f"Unexpected task file: {path}")
        completed, failed = validate_records(records, manifest, jobs[key])
        renderers.extend({"suite": key[0], "task": key[1], "file": str(path), **record}
                         for record in records if record.get("type") == "renderer")
        assets = {field: records[0].get(field) for field in ("task_name", "language", "bddl_sha256", "initial_states_file_sha256", "libero_commit", "mujoco")}
        if key in task_assets and assets != task_assets[key]:
            raise ValueError(f"Different simulator assets for task {key}")
        task_assets[key] = assets
        identity = server_identity(records[0]["server"])
        if shared_server_identity is None:
            shared_server_identity = identity
        elif identity != shared_server_identity:
            raise ValueError(f"Mixed server models/configs/contracts: {path}")
        for episode, result in completed.items():
            result_key = (*key, episode)
            if result_key in results:
                raise ValueError(f"Duplicate completed episode {result_key}; do not combine repeated evaluations")
            results[result_key] = result
        errors.extend({"suite": key[0], "task": key[1], "file": str(path), **record} for record in failed)
        task_errors.extend({"suite": key[0], "task": key[1], "file": str(path), **record} for record in records if record.get("type") == "task_error")
        files.append({"path": str(path), "sha256": file_sha256(path), "truncated_tail_bytes": len(tail)})
    expected = {(*key, ep) for key, job in jobs.items() for ep in job["episodes"]}
    missing = sorted(expected - results.keys())
    tasks, suites = {}, {}
    for key, job in jobs.items():
        rows = [results[(*key, ep)] for ep in job["episodes"] if (*key, ep) in results]
        successes = sum(row["success"] for row in rows)
        complete = len(rows) == len(job["episodes"])
        tasks[f"{key[0]}/{key[1]}"] = {"completed": len(rows), "expected": len(job["episodes"]), "successes": successes, "success_rate": successes / len(rows) if complete else None}
    for suite in SUITES:
        rows = [value for (row_suite, _, _), value in results.items() if row_suite == suite]
        count = sum(len(job["episodes"]) for (row_suite, _), job in jobs.items() if row_suite == suite)
        successes = sum(row["success"] for row in rows)
        suites[suite] = {"completed": len(rows), "expected": count, "successes": successes, "success_rate": successes / count if len(rows) == count else None}
    total = len(expected)
    successes = sum(record["success"] for record in results.values())
    return {"schema": SCHEMA, "manifest_sha256": digest(manifest), "checkpoint_sha256": manifest["checkpoint_sha256"], "split": manifest["split"], "protocol": manifest["protocol"],
            "compile_mode": manifest["compile_mode"], "num_steps": manifest["num_steps"], "diagnostic": manifest["diagnostic"],
            "complete": not missing, "completed": len(results), "expected": total, "successes": successes,
            "success_rate": successes / total if not missing else None,
            "success_rate_bounds": [successes / total, (successes + len(missing)) / total],
            "seconds_completed": sum(row["seconds"] for row in results.values()),
            "mean_seconds_completed": sum(row["seconds"] for row in results.values()) / len(results) if results else None,
            "tasks": tasks, "suites": suites, "missing": [list(key) for key in missing], "infrastructure_errors": errors,
            "task_errors": task_errors, "uninitialized_journals": uninitialized,
            "renderer_vendor": manifest["renderer_vendor"], "renderers": renderers,
            "input_files": files, "server_identity": shared_server_identity}
