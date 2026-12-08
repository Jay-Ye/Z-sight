"""Copy an immutable dataset to node-local storage before starting data workers.

One process per node performs the copy under flock. Every copied file is hashed
while streaming and atomically published; a completed inventory binds the local
tree to the exact source/revision. Partial copies belong to this cache and can
be retried. This does not rewrite dataset metadata or reencode video.
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def cache_dataset(source: Path, cache_root: Path, identity: str, workers: int = 8) -> Path:
    source, cache_root = source.resolve(), cache_root.resolve()
    if not source.is_dir() or workers < 1 or Path(identity).name != identity:
        raise ValueError("Expected a source directory, positive workers and simple cache identity")
    if cache_root.is_relative_to(source) or source.is_relative_to(cache_root):
        raise ValueError("Dataset source and local cache must be separate trees")
    cache_root.mkdir(parents=True, exist_ok=True)
    owner = {"source": str(source), "identity": identity}
    directory = cache_root / identity
    receipt_path = cache_root / f"{identity}.complete.json"
    marker = cache_root / f"{identity}.owner.json"
    with (cache_root / f"{identity}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["owner"] != owner or not directory.is_dir():
                raise ValueError(f"Cache completion receipt does not match requested input: {directory}")
            print(f"node-local data cache ready: {directory}", flush=True)
            return directory
        if marker.exists():
            if json.loads(marker.read_text()) != owner:
                raise ValueError(f"Cache ownership mismatch: {directory}")
        elif directory.exists():
            raise FileExistsError(f"Refusing to overwrite unowned cache: {directory}")
        else:
            marker.write_text(json.dumps(owner) + "\n")
        files = []
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Immutable dataset cache does not accept symlinks: {path}")
            if path.is_file():
                files.append((path, path.relative_to(source), path.stat().st_size))
        if not files:
            raise ValueError(f"Empty dataset source: {source}")
        total = sum(length for _, _, length in files)
        already_allocated = sum((directory / relative).stat().st_size
                                for _, relative, _ in files if (directory / relative).is_file())
        transient = min(workers, len(files)) * max(length for _, _, length in files)
        required = max(0, total - already_allocated) + transient + 10 * 1024**3
        if shutil.disk_usage(cache_root).free < required:
            raise OSError(f"Node-local cache needs {required / 1024**3:.1f}GiB free including copy/reserve: {cache_root}")
        if cache_root.is_relative_to("/dev/shm"):
            memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            available = int(memory["MemAvailable"].split()[0]) * 1024
            if available < required + 64 * 1024**3:
                raise OSError("Insufficient available host RAM for dataset tmpfs cache plus64GiB training reserve")
        started = time.monotonic()
        directory.mkdir(exist_ok=True)
        print(f"node-local data copy: {len(files)} files, {total / 1024**3:.2f}GiB, {source} -> {directory}", flush=True)

        def copy_file(item):
            path, relative, size = item
            destination = directory / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".z-sight-copying")
            digest = hashlib.sha256()
            count = 0
            with path.open("rb") as src, temporary.open("wb") as dst:
                while block := src.read(1024 * 1024):
                    digest.update(block)
                    dst.write(block)
                    count += len(block)
            if count != size:
                raise ValueError(f"Source length changed during caching: {path}")
            temporary.replace(destination)
            return {"path": str(relative), "bytes": count, "sha256": digest.hexdigest()}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(copy_file, files))
        receipt = {"owner": owner, "files": records, "bytes": total,
                   "seconds": time.monotonic() - started}
        temporary = receipt_path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump(receipt, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(receipt_path)
        print(f"node-local data copy complete in {receipt['seconds']:.1f}s: {directory}", flush=True)
        return directory


def localize_entries(entries, spec):
    """Copy ``spec.source_root`` once per node and rewrite every ``dataset_path`` under it.

    The caller's config keeps source paths (checkpoint metadata stays node-independent).
    """
    source = Path(spec.source_root).resolve()
    cached = cache_dataset(source, Path(spec.cache_root), spec.identity, workers=spec.workers)
    out = []
    for entry in entries:
        path = Path(entry.dataset_path).resolve() if entry.dataset_path else None
        if path is not None and path.is_relative_to(source):
            entry = entry.model_copy(update={"dataset_path": str(cached / path.relative_to(source))})
        out.append(entry)
    return out
