"""Prepare immutable LIBERO manifests, run desktop shards, and audit results.

This process is CPU-side orchestration. Each shard uses one policy server and
runs tasks sequentially; use separate shard indices for other desktops. Keep
manifest and task JSONL files unchanged when copying them for aggregation.
"""
import argparse
import os
import json
from pathlib import Path
import subprocess
import sys
import time

from support import SUITES, SIM_COMPILE_MODE, SEEDED_INFERENCE_MODES, aggregate, append_record, digest, new_manifest, read_manifest


def assign_jobs(manifest, shard_count):
    """Greedy deterministic assignment using maximum rollout steps as cost."""
    assignments, costs = [[] for _ in range(shard_count)], [0] * shard_count
    jobs = sorted(manifest["jobs"], key=lambda job: (-job["max_steps"], SUITES.index(job["suite"]), job["task"]))
    for job in jobs:
        shard = min(range(shard_count), key=lambda index: (costs[index], index))
        assignments[shard].append(job)
        costs[shard] += job["max_steps"] * len(job["episodes"])
    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("manifest", help="Create the 2,000-rollout specification")
    create.add_argument("--checkpoint-sha256", required=True)
    create.add_argument("--exec-horizon", type=int, default=8)
    create.add_argument("--exec-horizon-by-suite", nargs="+", default=[], metavar="SUITE=N",
                        help="per-suite override of --exec-horizon, e.g. object=13 goal=11 10=12")
    create.add_argument("--compile-mode", choices=sorted(SEEDED_INFERENCE_MODES), default=SIM_COMPILE_MODE,
                        help="off marks the manifest diagnostic; canonical scores use reduce-overhead")
    create.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run", help="Run/resume this desktop's assigned tasks against one server")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--shard-count", type=int, default=1)
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8000)
    run.add_argument("--sim-python", default=sys.executable)
    run.add_argument("--egl-device-id", type=int, default=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")))
    run.add_argument("--egl-vendor-library-file", type=Path,
                     default=Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json"))
    run.add_argument("--task-timeout-seconds", type=int, default=14400)
    run.add_argument("--retry-errors", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    report = sub.add_parser("aggregate", help="Reject conflicting/duplicate data; incomplete results have no official SR")
    report.add_argument("--manifest", type=Path, required=True)
    report.add_argument("--results-dir", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.command == "manifest":
        by_suite = {item.split("=", 1)[0]: int(item.split("=", 1)[1]) for item in args.exec_horizon_by_suite}
        manifest = new_manifest(args.checkpoint_sha256, exec_horizon=args.exec_horizon,
                                compile_mode=args.compile_mode, exec_horizon_by_suite=by_suite)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        print(json.dumps({"manifest": str(args.output), "sha256": digest(manifest), "jobs": len(manifest["jobs"]),
                          "episodes": sum(len(job["episodes"]) for job in manifest["jobs"])}))
        return
    manifest = read_manifest(args.manifest)
    if args.command == "aggregate":
        paths = list(args.results_dir.rglob("task_*.jsonl"))
        result = aggregate(manifest, paths)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output)
        print(json.dumps({key: result[key] for key in ("complete", "completed", "expected", "success_rate", "success_rate_bounds", "mean_seconds_completed")}))
        if args.require_complete and (not result["complete"] or result["diagnostic"]):
            raise SystemExit(2)
        return
    if not 0 <= args.shard_index < args.shard_count or args.task_timeout_seconds < 1 or args.egl_device_id < 0:
        parser.error("Require valid shard indices, positive timeout and nonnegative EGL device index")
    jobs = assign_jobs(manifest, args.shard_count)[args.shard_index]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Prevent reusing a results directory for a different checkpoint or manifest.
    identity_file = args.output_dir / "manifest.json"
    if identity_file.exists():
        if read_manifest(identity_file) != manifest:
            raise ValueError("Output directory belongs to a different manifest")
    else:
        with identity_file.open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
    receipts = args.output_dir / f"orchestrator_shard_{args.shard_index}.jsonl"
    failed = []
    for job in jobs:
        stem = f"task_{job['suite']}_{job['task']:02d}"
        output = args.output_dir / f"{stem}.jsonl"
        cmd = [args.sim_python, str(Path(__file__).with_name("evaluate.py")), "--manifest", str(args.manifest.resolve()),
               "--suite", job["suite"], "--task", str(job["task"]), "--host", args.host, "--port", str(args.port),
               "--output", str(output.resolve()), "--resume", "--egl-device-id", str(args.egl_device_id),
               "--egl-vendor-library-file", str(args.egl_vendor_library_file.resolve())]
        if args.retry_errors:
            cmd.append("--retry-errors")
        if args.dry_run:
            print(json.dumps({"task": stem, "command": cmd}))
            continue
        started = time.time()
        log_path = args.output_dir / f"{stem}.attempt-{time.time_ns()}.log"
        with log_path.open("x") as log:
            try:
                completed = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.task_timeout_seconds)
                status, code = "exited", completed.returncode
            except subprocess.TimeoutExpired:
                status, code = "timeout", None
        with receipts.open("a") as stream:
            append_record(stream, {"manifest_sha256": digest(manifest), "job": job, "started_unix": started,
                                   "seconds": time.time() - started, "status": status, "returncode": code,
                                   "log": str(log_path), "command": cmd})
        print(json.dumps({"task": stem, "status": status, "returncode": code, "log": str(log_path)}), flush=True)
        if code != 0:
            failed.append(stem)
    if failed:
        raise SystemExit(f"Tasks failed or timed out; inspect retained logs/journals: {failed}")


if __name__ == "__main__":
    main()
