"""Stream the pinned RoboTwin split tar without making a concatenated archive.

Only regular files/directories under robotwin2.0 are accepted. The destination
must not exist; failures leave a visibly partial tree for inspection. Original
downloaded parts are never modified. The download receipt must already have
been verified by the downloader; part sizes are checked again here.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tarfile
import time
from pathlib import Path, PurePosixPath


class PartReader(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                try:
                    self.current = next(self.paths).open("rb")
                except StopIteration:
                    return 0
            n = self.current.readinto(buffer)
            if n:
                return n
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-receipt", required=True, type=Path)
    parser.add_argument("--parts-root", type=Path, help="Override original download directory (e.g. a container mount)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--max-extracted-gib", type=int, default=200)
    parser.add_argument("--reserve-gib", type=int, default=100)
    args = parser.parse_args()
    source = json.loads(args.download_receipt.read_text())
    if source["revision"] != "aac262c35d02cc71b2f6ef670bd65fd9f2bb2547":
        raise ValueError("Unexpected source revision")
    paths = [Path(item["path"]) for item in source["files"]]
    if args.parts_root is not None:
        paths = [args.parts_root / p.name for p in paths]
    if len(paths) != 8 or [p.name for p in paths] != [f"robotwin2.0.tar.gz.part-{i:02d}" for i in range(8)]:
        raise ValueError("Expected exactly eight ordered archive parts")
    for path, record in zip(paths, source["files"], strict=True):
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Size mismatch: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    total_bytes = files = 0
    manifest_hash = hashlib.sha256()
    with io.BufferedReader(PartReader(paths), 8 * 1024 * 1024) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                relative = PurePosixPath(member.name)
                if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "robotwin2.0":
                    raise ValueError(f"Unsafe tar member: {member.name}")
                target = args.output.joinpath(*relative.parts[1:])
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise ValueError(f"Unsupported tar member: {member.name} ({member.type!r})")
                total_bytes += member.size
                if total_bytes > args.max_extracted_gib * 1024**3:
                    raise RuntimeError("Extraction exceeds configured size ceiling")
                if files % 1000 == 0 and shutil.disk_usage(args.output).free < args.reserve_gib * 1024**3:
                    raise RuntimeError("Extraction reached configured free disk reserve")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                if target.stat().st_size != member.size:
                    raise ValueError(f"Extracted size mismatch: {target}")
                manifest_hash.update(f"{relative.as_posix()}\t{member.size}\n".encode())
                files += 1
                if files % 1000 == 0:
                    print(json.dumps({"files": files, "bytes": total_bytes, "seconds": round(time.time() - started, 1)}), flush=True)
    result = {"source": source, "output": str(args.output.resolve()), "files": files,
              "bytes": total_bytes, "manifest_name_size_sha256": manifest_hash.hexdigest(),
              "seconds": time.time() - started, "complete": True}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
