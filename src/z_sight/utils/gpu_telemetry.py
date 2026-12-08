"""Optional per-node GPU samples alongside a training run, without CUDA init."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import time


@contextmanager
def record_gpu_telemetry(run_name: str):
    """Opt in with ZSIGHT_GPU_TELEMETRY_ROOT; only local rank zero samples."""
    root = os.environ.get("ZSIGHT_GPU_TELEMETRY_ROOT")
    if not root or int(os.environ.get("LOCAL_RANK", "0")) != 0:
        yield
        return
    if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("GPU telemetry requires a simple run name")
    directory = Path(root) / run_name
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{socket.gethostname()}_{os.getpid()}_{time.time_ns()}"
    csv_path = directory / f"{stem}.csv"
    error_path = directory / f"{stem}.stderr"
    receipt_path = directory / f"{stem}.json"
    fields = ["timestamp", "index", "uuid", "name", "driver_version", "utilization.gpu",
              "utilization.memory", "memory.used", "memory.total", "power.draw",
              "power.limit", "temperature.gpu", "clocks.sm", "clocks.mem", "pstate"]
    command = ["nvidia-smi", "--query-gpu=" + ",".join(fields),
               "--format=csv,nounits", "--loop-ms=5000"]
    receipt = {"run_name": run_name, "host": socket.gethostname(), "parent_pid": os.getpid(),
               "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "source_commit": os.environ.get("ZSIGHT_CODE_SHA"), "command": command,
               "csv": str(csv_path), "stderr": str(error_path), "state": "starting"}

    def save():
        temporary = receipt_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(receipt_path)

    proc = None
    with csv_path.open("xb") as output, error_path.open("xb") as errors:
        try:
            try:
                proc = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                        stdout=output, stderr=errors)
                receipt.update(state="sampling", monitor_pid=proc.pid)
            except OSError as error:
                receipt.update(state="unavailable", error=str(error))
                logging.getLogger(__name__).warning("GPU telemetry unavailable: %s", error)
            save()
            yield
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                receipt.update(returncode=proc.returncode,
                               state="stopped" if csv_path.stat().st_size else "no_samples")
            receipt["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
            save()
