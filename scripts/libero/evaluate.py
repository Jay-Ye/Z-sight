"""Run/resume one LIBERO task against an identified, seeded policy checkpoint.

Prefer scripts/libero/manage.py to create immutable manifests and
assign task shards. Completed failures are outcomes, never candidates for retry.
Infrastructure errors remain in the journal and require --retry-errors.
"""
import argparse
from collections import deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
import traceback

from support import (
    server_identity,
    LIBERO_COMMIT, SCHEMA, STANDARD_LIMITS, append_record, digest, episode_seed,
    evaluator_code, file_sha256, inference_seed, new_manifest, read_journal,
    read_manifest, validate_records, validate_renderer, SIM_COMPILE_MODE, SEEDED_INFERENCE_MODES,
)


def renderer_metadata(env, egl_device_id, vendor_library_file):
    """Query the simulator's actual active context, never a guessed host GPU."""
    from OpenGL import GL

    env.env.sim._render_context_offscreen.gl_ctx.make_current()
    result = {}
    for name, key in (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER),
                      ("opengl_version", GL.GL_VERSION)):
        value = GL.glGetString(key)
        result[name] = value.decode() if value is not None else None
    result.update(egl_device_id=egl_device_id, egl_vendor_library_file=str(vendor_library_file),
                  egl_vendor_library_file_sha256=file_sha256(vendor_library_file))
    return result


TRACE = bool(os.environ.get("ZSIGHT_LIBERO_TRACE"))


def main(argv=None, support=None):
    if support is None:
        import support
    server_identity = support.server_identity
    LIBERO_COMMIT, SCHEMA = support.LIBERO_COMMIT, support.SCHEMA
    new_manifest, read_manifest = support.new_manifest, support.read_manifest
    validate_records, evaluator_code = support.validate_records, support.evaluator_code
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--suite", choices=list(STANDARD_LIMITS), required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--max-new-episodes", type=int,
                   help="Bound a smoke run without reducing the manifest's required coverage")
    # Retain the old one-task command for full standard evaluations. Arbitrary
    # smoke subsets intentionally cannot masquerade as a complete manifest.
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--episodes", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--exec-horizon", type=int, default=8)
    p.add_argument("--compile-mode", choices=sorted(SEEDED_INFERENCE_MODES), default=SIM_COMPILE_MODE)
    p.add_argument("--egl-device-id", type=int, default=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")))
    p.add_argument("--egl-vendor-library-file", type=Path,
                   default=os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"))
    args = p.parse_args(argv)
    if args.max_new_episodes is not None and args.max_new_episodes < 1:
        p.error("max-new-episodes must be positive")
    if args.manifest:
        manifest = read_manifest(args.manifest)
        if args.checkpoint_sha256 and args.checkpoint_sha256 != manifest["checkpoint_sha256"]:
            p.error("Explicit checkpoint SHA differs from manifest")
    else:
        manifest = new_manifest(args.checkpoint_sha256,
                                exec_horizon=args.exec_horizon, compile_mode=args.compile_mode)
    jobs = [job for job in manifest["jobs"] if job["suite"] == args.suite and job["task"] == args.task]
    if len(jobs) != 1:
        p.error("Task is absent from the manifest")
    job = jobs[0]
    if (args.episodes is not None and args.episodes != len(job["episodes"])) or (args.seed is not None and args.seed != job["seed"]):
        p.error("Episode count/seed must equal the immutable manifest")
    if manifest["code"] != evaluator_code():
        raise ValueError("Evaluator code differs from manifest; use the recorded revision")
    if args.egl_device_id < 0 or not args.egl_vendor_library_file.is_file():
        p.error("Require a nonnegative EGL device index and a mounted NVIDIA EGL vendor JSON")
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_device_id)
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(args.egl_vendor_library_file.resolve())
    import mujoco
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from z_sight.deploy.client.websocket_client_policy import WebsocketClientPolicy
    from z_sight.deploy.sim_observations import FrameHistory, libero_observation, libero_env_action

    if mujoco.__version__ != manifest["mujoco"]:
        raise RuntimeError(f"Requires MuJoCo {manifest['mujoco']}, found {mujoco.__version__}")
    # Bind-mounted source may have a different numeric owner in the simulator
    # container. This command-local exception is only for read-only git queries.
    git = ["git", "-c", "safe.directory=*", "-C", get_libero_path("bddl_files")]
    libero_commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if libero_commit != LIBERO_COMMIT:
        raise RuntimeError(f"Wrong LIBERO source revision: {libero_commit}")
    subprocess.run([*git, "diff", "--quiet", "HEAD"], check=True)
    suite_name = f"libero_{job['suite']}"
    # A manifest may fix a different executed horizon per source suite (exec is a protocol field either way).
    job_exec = manifest.get("exec_horizon_by_suite", {}).get(job["suite"], manifest["exec_horizon"])
    if hasattr(support, "load_task"):
        task, bddl_file, states_file, initial = support.load_task(manifest, job)
    else:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        task = suite.get_task(job["task"])
        bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        states_file = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        initial = torch.load(states_file, map_location="cpu", weights_only=False)
    if max(job["episodes"]) >= len(initial):
        raise ValueError("Insufficient unique benchmark initial states")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+" if args.resume else "x+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = WebsocketClientPolicy(args.host, args.port)
        meta = client.get_server_metadata()
        tag = f"{suite_name}_fastwam"
        contract = meta["embodiments"][tag]
        if contract["action_keys"] != {"action": 7} or job_exec > contract["action_horizon"]:
            raise ValueError("Server action contract mismatch")
        header = {"type": "protocol", "schema": SCHEMA, "manifest_sha256": digest(manifest), "job": job,
                  "checkpoint_sha256": manifest["checkpoint_sha256"], "server": meta,
                  "task_name": task.name, "language": task.language,
                  "bddl_sha256": file_sha256(bddl_file), "initial_states_file_sha256": file_sha256(states_file),
                  "libero_commit": libero_commit, "mujoco": mujoco.__version__,
                  "machine": socket.gethostname(), "created_unix": time.time(), "exec_horizon": job_exec}
        validate_records([header], manifest, job)
        completed, errors = {}, []
        if stream.tell():
            records, good_end, tail = read_journal(args.output)
            if records:
                completed, errors = validate_records(records, manifest, job)
                old = records[0]
                if server_identity(old["server"]) != server_identity(header["server"]):
                    raise ValueError("Resume identity mismatch: server")
                for field in ("task_name", "language", "bddl_sha256", "initial_states_file_sha256", "libero_commit", "mujoco"):
                    if old[field] != header[field]:
                        raise ValueError(f"Resume identity mismatch: {field}")
            if tail:
                # Preserve the torn bytes as an artifact before repairing only the
                # incomplete final line. Complete JSON lines are never rewritten.
                artifact = args.output.with_name(args.output.name + f".torn-{time.time_ns()}.bin")
                artifact.write_bytes(tail)
                stream.seek(good_end)
                stream.truncate()
                if not records:
                    append_record(stream, header)
                append_record(stream, {"type": "recovery", "artifact": str(artifact), "bytes": len(tail)})
            unresolved_errors = {row["episode"] for row in errors} - completed.keys()
            if unresolved_errors and not args.retry_errors:
                raise RuntimeError(f"Unresolved infrastructure errors {sorted(unresolved_errors)}; inspect journal then use --retry-errors")
            append_record(stream, {"type": "resume", "unix": time.time(), "machine": socket.gethostname(), "completed": sorted(completed)})
        else:
            append_record(stream, header)
        if len(completed) == len(job["episodes"]):
            print(json.dumps({"complete": True, "output": str(args.output), "resumed_without_rollouts": True}), flush=True)
            return
        history = FrameHistory(meta["video_history"]["frames"], meta["video_history"]["stride_steps"])
        env = None
        new_episodes = 0
        try:
            env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file), camera_heights=manifest["camera_size"], camera_widths=manifest["camera_size"])
            renderer = renderer_metadata(env, args.egl_device_id, args.egl_vendor_library_file)
            append_record(stream, {"type": "renderer", "renderer": renderer,
                                   "machine": socket.gethostname(), "unix": time.time()})
            validate_renderer(renderer, manifest["renderer_vendor"])
            for episode in job["episodes"]:
                if episode in completed:
                    continue
                started = time.monotonic()
                identity = {"episode": episode, "environment_seed": episode_seed(job, episode)}
                append_record(stream, {"type": "episode_start", **identity, "unix": time.time()})
                step, replan, inference_seconds, sim_seconds = 0, 0, 0.0, 0.0
                try:
                    seed = identity["environment_seed"]
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    env.seed(seed)
                    obs = env.reset()
                    obs = env.set_init_state(initial[episode])
                    initial_state_sha256 = hashlib.sha256(np.asarray(env.get_sim_state(), dtype="<f8").tobytes()).hexdigest()
                    for _ in range(manifest["wait_steps"]):
                        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                    history.reset()
                    pending = deque()
                    client.reset()
                    success = False
                    trace = [] if TRACE else None
                    for step in range(job["max_steps"]):
                        images, state = libero_observation(obs)
                        history.append(images)
                        if trace is not None:
                            trace.append([round(float(v), 5) for v in np.asarray(state).ravel()[:8]])
                        if not pending:
                            tick = time.monotonic()
                            reply = client.infer({"images": history.stacked(), "states": {"state": state},
                                                  "text": task.language, "embodiment_tag": tag,
                                                  "inference_seed": inference_seed(job, episode, replan,
                                                      manifest.get("inference_seed_salt", ""))})
                            inference_seconds += time.monotonic() - tick
                            replan += 1
                            chunk = np.asarray(reply["action"])
                            if chunk.ndim != 2 or chunk.shape[1] != 7 or len(chunk) < job_exec or not np.isfinite(chunk).all():
                                raise ValueError(f"Invalid action chunk: {chunk.shape}")
                            pending.extend(chunk[:job_exec])
                        tick = time.monotonic()
                        obs, _, done, _ = env.step(libero_env_action(pending.popleft()).tolist())
                        sim_seconds += time.monotonic() - tick
                        success = bool(env.check_success())
                        if success or done:
                            break
                    record = {"type": "episode", **identity, "success": success, "steps": step + 1,
                              "seconds": time.monotonic() - started, "inference_seconds": inference_seconds,
                              "simulation_seconds": sim_seconds, "replans": replan,
                              "initial_state_sha256": initial_state_sha256,
                              "termination": "success" if success else ("environment_done" if done else "step_limit")}
                    if trace is not None:
                        # Per-step proprioception of this rollout; written beside the journal so a
                        # stalled episode can be characterised without re-running the simulator.
                        args.output.with_name(f"trace_{job['suite']}_{job['task']:02d}_{episode:02d}.json").write_text(
                            json.dumps({"suite": job["suite"], "task": job["task"], "episode": episode,
                                        "success": success, "steps": step + 1, "state": trace}))
                    append_record(stream, record)
                    print(json.dumps(record), flush=True)
                    completed[episode] = record
                    new_episodes += 1
                except BaseException as exc:
                    append_record(stream, {"type": "episode_error", **identity, "seconds": time.monotonic() - started,
                                           "steps_attempted": step + 1, "error": type(exc).__name__, "traceback": traceback.format_exc()})
                    raise
                if args.max_new_episodes is not None and new_episodes >= args.max_new_episodes and len(completed) < len(job["episodes"]):
                    append_record(stream, {"type": "pause", "reason": "max_new_episodes", "completed": len(completed), "unix": time.time()})
                    return
            append_record(stream, {"type": "task_complete", "episodes": len(completed), "unix": time.time()})
        except BaseException as exc:
            append_record(stream, {"type": "task_error", "error": type(exc).__name__, "traceback": traceback.format_exc(), "unix": time.time()})
            raise
        finally:
            if env is not None:
                env.close()


if __name__ == "__main__":
    main()
