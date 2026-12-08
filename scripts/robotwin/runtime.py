"""Shared boundary to the RoboTwin simulator, independent of model deps."""
from __future__ import annotations

import hashlib
import fcntl
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from z_sight.inference_protocol import SIM_COMPILE_MODE, SIM_DENOISING_STEPS


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path, *, recover: bool = False) -> tuple[list[dict], list[dict]]:
    """Read a journal, repairing only an unterminated tail under the caller's lock.

    A valid last JSON object is always retained, including completed failures.
    Invalid newline-terminated records are corruption and must never be skipped.
    Recovery preserves the original tail and a durable receipt before changing
    the journal. Read-only callers report an incomplete tail without mutating it.
    """
    if not path.exists():
        return [], []
    raw = path.read_bytes()
    rows, offset = [], 0
    tail = None
    lines = raw.split(b"\n")
    for index, part in enumerate(lines):
        terminated = index < len(lines) - 1
        if not part and not terminated:
            break
        line = part + (b"\n" if terminated else b"")
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            if terminated:
                raise ValueError(f"Corrupt complete JSONL record at {path}:{offset}") from error
            tail = {"action": "discard_incomplete_tail", "offset": offset}
            break
        if not isinstance(row, dict):
            raise ValueError(f"JSONL record is not an object at {path}:{offset}")
        rows.append(row)
        if not terminated:
            tail = {"action": "append_missing_newline", "offset": offset}
        offset += len(line)
    audit = [json.loads(p.read_text()) for p in sorted(path.parent.glob(path.name + ".recovery-*.json"))]
    for receipt in audit:
        artifact = path.parent / receipt["tail_artifact"]
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != receipt["tail_sha256"]:
            raise ValueError(f"Recovery tail differs from its receipt: {artifact}")
    if tail is not None:
        tail_bytes = raw[tail["offset"]:]
        receipt = {**tail, "journal": path.name, "original_size": len(raw),
                   "original_sha256": hashlib.sha256(raw).hexdigest(),
                   "tail_sha256": hashlib.sha256(tail_bytes).hexdigest()}
        if recover:
            stamp = f"{time.time_ns()}-{os.getpid()}"
            artifact = path.with_name(path.name + f".recovery-{stamp}.bin")
            receipt_path = artifact.with_suffix(".json")
            receipt_temp = artifact.with_suffix(".json.tmp")
            receipt.update(tail_artifact=artifact.name, recovery_unix=time.time())
            for destination, contents in ((artifact, tail_bytes),
                                          (receipt_temp, (json.dumps(receipt, sort_keys=True) + "\n").encode())):
                with destination.open("xb") as stream:
                    stream.write(contents)
                    stream.flush()
                    os.fsync(stream.fileno())
            receipt_temp.replace(receipt_path)
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            with path.open("r+b") as stream:
                if stream.read() != raw:
                    raise RuntimeError(f"Journal changed during recovery; hold its run lock: {path}")
                if tail["action"] == "discard_incomplete_tail":
                    stream.truncate(tail["offset"])
                else:
                    stream.seek(0, os.SEEK_END)
                    stream.write(b"\n")
                stream.flush()
                os.fsync(stream.fileno())
        else:
            receipt["pending_recovery"] = True
        audit.append(receipt)
    return rows, audit


def acquire_run_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError(f"Another worker owns this output: {path}") from None
    return stream  # Keep the handle alive until the process finishes.


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def enter_simulator(root: Path):
    root = root.resolve()
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "description" / "utils")]
    return importlib.import_module("script.eval_policy")


def build_task(module, task: str, condition: str):
    import yaml

    if condition not in {"demo_clean", "demo_randomized"}:
        raise ValueError(condition)
    with Path(f"task_config/{condition}.yml").open() as stream:
        args = yaml.safe_load(stream)
    with Path("task_config/_embodiment_config.yml").open() as stream:
        embodiments = yaml.safe_load(stream)
    if args["embodiment"] != ["aloha-agilex"]:
        raise ValueError("This benchmark requires dual aloha-agilex")
    # FastWAM training videos are 480x640 (Large_D435); the official task configs
    # default to D435 (240x320). Render at the training resolution.
    args["camera"]["head_camera_type"] = "Large_D435"
    args["camera"]["wrist_camera_type"] = "Large_D435"
    robot_file = embodiments["aloha-agilex"]["file_path"]
    head = module.get_camera_config(args["camera"]["head_camera_type"])
    config = module.get_embodiment_config(robot_file)
    args.update(task_name=task, task_config=condition, ckpt_setting="z_sight",
                left_robot_file=robot_file, right_robot_file=robot_file,
                left_embodiment_config=config, right_embodiment_config=config,
                dual_arm_embodied=True, head_camera_h=head["h"], head_camera_w=head["w"],
                eval_mode=True, eval_video_log=False, render_freq=0,
                save_data=False, policy_name="z_sight_policy")
    return module.class_decorator(task), args


def setup_episode(env, config: dict, episode: dict):
    # Upstream seeds NumPy and torch in setup_demo but leaves Python random
    # unseeded. Pin it as well because it controls instruction descriptions.
    random.seed(episode["seed"])
    env.setup_demo(now_ep_num=episode["episode_index"], seed=episode["seed"],
                   is_test=True, **config)


def close_env(env):
    if hasattr(env, "scene"):
        env.close_env(clear_cache=True)
