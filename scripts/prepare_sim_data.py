"""Download and prepare the public LIBERO / RoboTwin 2.0 training data (FastWAM releases, pinned revisions).

    python scripts/prepare_sim_data.py --root data --benchmark libero robotwin

LIBERO   -> <root>/LIBERO-fastwam/lerobot_v30/libero_{spatial,object,goal,10}_no_noops_lerobot
RoboTwin -> <root>/robotwin2.0-clean480 (the 2,500 clean demonstrations, 480x640), built from the full archive
            <root>/robotwin2.0-v3 (50 tasks x 550 episodes)

Every download is checked against a pinned sha256 and the recomputed normalization statistics must equal the ones
checked into assets/stats. Downloads resume; a finished step is reused only when its receipt and file inventory match.
RoboTwin needs about 250 GB of free space under <root>.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

LIBERO_REV = "ee018b997c430bb12b5bf3c892d744798c5a2f91"
ROBOTWIN_REV = "aac262c35d02cc71b2f6ef670bd65fd9f2bb2547"
PART_SHAS = (
    "49417e1c73317e42c2d2d458bc0b64980447fd5ae1173c5dd164439d81cdedd6",
    "5a10906a44dd4ff7c736f4689b58d647c47cec03705bb6c43690df10f3534f4f",
    "3feff5278b19b87ed5ba4f3959c337f75adee241b67c9074b8a6b909a01d92d0",
    "1a28fc08d7ae1cdf5dae0677c7e446ba8b69690ade573478acd714abe8d02ec6",
    "ee9c062bc8a288dd68ae4929ead34ab716cda0685acfb1ab26e9b21f1e191b59",
    "69590746fa93d2b9c1ee767e37fa4c91503d54dcde7b7db32bfd85838eed3f99",
    "b69f2a619ff98447d334853be83f203be732b37d6370d36f32e4396562206ec9",
    "51739b991ef9e49ab3af67153278693ae344fef2a630f62f55d8ed1f421b37a2",
)
REPO = Path(__file__).resolve().parents[1]
DATA_SCRIPTS = REPO / "scripts" / "data"
COMPLETE_FILE = ".z_sight_staging_complete.json"
ROBOTWIN_STATS_SHA = "0d6e3b539d0897de96bacd7ba82d8d403df7da8b4dfe63b524aeaace220e115d"
# Checked-in assets/stats/<key>/stats.json; a recomputation that differs is a staging error.
LIBERO_STATS_SHA = {
    "libero_spatial_fastwam_ee018b997c": "9d0ad1bde6b736e9b6b7b75aff03f52aefd3707e9da62c832ad324e84769056b",
    "libero_object_fastwam_ee018b997c": "66c681fc0b01b500b95f2b1f58c617790bc6f7930fa2610be7e6f2a05c18a72e",
    "libero_goal_fastwam_ee018b997c": "2ac7bd26b53bd029e5e6cbcef38c28390b3913863fa2b6dff7de2cd95791c155",
    "libero_10_fastwam_ee018b997c": "f0593a1431855a0b3f479d71feaee4deb3cf7162dc8a27a4a2d4e3b47b1e423e",
}
ROBOTWIN_INFO_SHA = "441a98fffe047bb642dba617bd6d89bbe313dd1379858744844536d73c493609"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def run(script, *args):
    subprocess.run([sys.executable, str(DATA_SCRIPTS / script),
                    *map(str, args)], check=True, cwd=REPO)


def verified(path, expected):
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def install_stats(source, target, expected):
    verified(source, expected)
    if target.exists():
        verified(target, expected)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # Link a fully fsynced temporary file into place without ever replacing an
    # existing stats file. A killed writer cannot publish a truncated JSON file.
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".z-sight-stats-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(source.read_bytes())
        stream.flush()
        os.fchmod(stream.fileno(), 0o644)
        os.fsync(stream.fileno())
    try:
        try:
            os.link(temporary, target)
        except FileExistsError:
            verified(target, expected)
    finally:
        temporary.unlink()


def inventory(directory):
    """Hash data/metadata bytes and every media filename/size without re-reading 79GB video."""
    digest, count, size = hashlib.sha256(), 0, 0
    for parent, dirs, names in os.walk(directory):
        dirs.sort()
        for name in sorted(names):
            if name == COMPLETE_FILE:
                continue
            path = Path(parent) / name
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink in extracted/converted dataset: {path}")
            length = path.stat().st_size
            content = None if path.suffix == ".mp4" else sha256(path)
            digest.update(json.dumps([str(path.relative_to(directory)), length, content], separators=(",", ":")).encode() + b"\n")
            count += 1
            size += length
    return {"sha256": digest.hexdigest(), "files": count, "bytes": size,
            "method": "all filenames/sizes; content SHA256 for non-MP4 files"}


def ensure_built(root, name, final, receipt_path, build, validate, *, legacy_receipt_name=None):
    """Build only in a marker-owned temp tree; receipt travels in atomic directory rename.

    An existing final tree is never removed, overwritten, or automatically repaired.
    A retry removes only this phase's temp directory with its exact ownership marker.
    """
    if final.exists():
        internal = final / COMPLETE_FILE
        source = internal if internal.exists() else receipt_path
        if not source.exists() and legacy_receipt_name:
            source = final / legacy_receipt_name
        if not source.exists():
            raise ValueError(f"Existing final directory has no completion receipt; preserved: {final}")
        receipt = json.loads(source.read_text())
        receipt = validate(final, receipt, final)
        write_json(receipt_path, receipt)
        return receipt
    temporary = root / ".staging_tmp" / name
    marker = root / "staging_receipts" / f"owned_{name}.json"
    owner = {"schema": "z-sight-staging-owned-v1", "root": str(root), "temporary": str(temporary), "phase": name}
    if marker.exists() and json.loads(marker.read_text()) != owner:
        raise ValueError(f"Unrecognized staging ownership marker; preserved: {marker}")
    if temporary.exists() or temporary.is_symlink():
        if not marker.exists() or temporary.is_symlink():
            raise ValueError(f"Unowned temporary path; preserved: {temporary}")
        # A crash after validation but before rename needs no repeated extraction.
        completed = temporary / COMPLETE_FILE
        if completed.exists():
            receipt = validate(temporary, json.loads(completed.read_text()), final)
            final.parent.mkdir(parents=True, exist_ok=True)
            temporary.rename(final)
            write_json(receipt_path, receipt)
            return receipt
        shutil.rmtree(temporary)
    write_json(marker, owner)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    child_receipt = temporary / ".z_sight_staging_child.json"
    build(temporary, child_receipt)
    receipt = json.loads(child_receipt.read_text())
    child_receipt.unlink()
    # Child receipts use the temporary output path; pin the published identity
    # before validation/rename so the completion record moves atomically with data.
    receipt["output"] = str(final)
    receipt = validate(temporary, receipt, final)
    write_json(temporary / COMPLETE_FILE, receipt)
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(final)
    write_json(receipt_path, receipt)
    return receipt


def validate_extraction(directory, receipt, final):
    if (receipt.get("complete"), receipt.get("source", {}).get("revision"), receipt.get("output")) != (True, ROBOTWIN_REV, str(final)):
        raise ValueError("Incomplete/wrong extraction receipt or output path")
    if [item.get("sha256") for item in receipt["source"]["files"]] != list(PART_SHAS):
        raise ValueError("Extraction was not made from the pinned archive parts")
    verified(directory / "meta/info.json", ROBOTWIN_INFO_SHA)
    current = inventory(directory)
    if (current["files"], current["bytes"]) != (110004, 79933646123):
        raise ValueError("Extracted file count/byte total differs from pinned archive")
    if receipt.get("staging_inventory", current) != current:
        raise ValueError("Extracted data differs from its completed inventory")
    return dict(receipt, staging_inventory=current)


def validate_conversion(directory, receipt, final, v2):
    import pyarrow.parquet as pq

    if (receipt.get("complete"), receipt.get("source_revision"), receipt.get("source"), receipt.get("output")) != (True, ROBOTWIN_REV, str(v2), str(final)):
        raise ValueError("Incomplete/wrong conversion source revision or input/output paths")
    if (receipt.get("episodes"), receipt.get("frames"), receipt.get("fps"), receipt.get("data_files"), receipt.get("video_files")) != (27500, 6075103, 50, 550, 82500):
        raise ValueError("Unexpected conversion counts")
    if receipt.get("stats_sha256") != ROBOTWIN_STATS_SHA or receipt.get("stats_key") != "robotwin_fastwam_aac262c35d":
        raise ValueError("Conversion normalization differs from audited data")
    verified(directory / "meta/stats.json", ROBOTWIN_STATS_SHA)
    verified(v2 / "meta/info.json", ROBOTWIN_INFO_SHA)
    info = json.loads((directory / "meta/info.json").read_text())
    if (info.get("codebase_version"), info.get("total_episodes"), info.get("total_frames"), info.get("fps")) != ("v3.0", 27500, 6075103, 50):
        raise ValueError("Converted info.json differs from pinned dataset")
    episodes = pq.read_table(directory / "meta/episodes/chunk-000/file-000.parquet", columns=["episode_index", "length", "dataset_from_index", "dataset_to_index"]).to_pydict()
    if episodes["episode_index"] != list(range(27500)) or sum(episodes["length"]) != 6075103:
        raise ValueError("Incomplete converted episode metadata")
    start = 0
    for length, low, high in zip(episodes["length"], episodes["dataset_from_index"], episodes["dataset_to_index"], strict=True):
        if low != start or high != low + length:
            raise ValueError("Noncontiguous converted episode offsets")
        start = high
    data_files = sorted((directory / "data").rglob("*.parquet"))
    videos = list((directory / "videos").rglob("*.mp4"))
    if len(data_files) != 550 or sum(pq.ParquetFile(path).metadata.num_rows for path in data_files) != 6075103 or len(videos) != 82500:
        raise ValueError("Missing/truncated converted data/video files")
    if pq.ParquetFile(directory / "meta/tasks.parquet").metadata.num_rows != receipt["tasks"]:
        raise ValueError("Converted task metadata is incomplete")
    current = inventory(directory)
    if receipt.get("staging_inventory", current) != current:
        raise ValueError("Converted data differs from its completed inventory")
    # A second checkout sharing the data volume also needs the checked stats.
    stats = REPO / "assets/stats" / receipt["stats_key"] / "stats.json"
    install_stats(directory / "meta/stats.json", stats, ROBOTWIN_STATS_SHA)
    return dict(receipt, staging_inventory=current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--benchmark", nargs="+", choices=["libero", "robotwin"], default=["libero", "robotwin"])
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Serialize staging on a shared volume; separate jobs must never race writes.
    import fcntl
    with (root / ".staging.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.time()
        receipts = root / "staging_receipts"
        benchmarks = sorted(set(args.benchmark))
        data = {}
        if "libero" in benchmarks:
            libero = root / "LIBERO-fastwam"
            snapshot_download("yuanty/LIBERO-fastwam", repo_type="dataset",
                              revision=LIBERO_REV, allow_patterns=["lerobot_v30/**"], local_dir=libero)
            temporary_parent = root / ".staging_tmp"
            temporary_parent.mkdir(parents=True, exist_ok=True)
            # This context owns only its newly created directory. Incomplete
            # directories left by an earlier killed process are not deleted.
            with tempfile.TemporaryDirectory(dir=temporary_parent, prefix="libero_stats_") as temporary:
                run("libero_stats.py", "--data-root", libero / "lerobot_v30", "--stats-root", temporary)
                produced = {source.parent.name: source for source in Path(temporary).glob("*/stats.json")}
                if set(produced) != set(LIBERO_STATS_SHA):
                    raise ValueError(f"LIBERO stats suites {sorted(produced)} != {sorted(LIBERO_STATS_SHA)}")
                for key, source in produced.items():
                    install_stats(source, REPO / "assets/stats" / key / source.name, LIBERO_STATS_SHA[key])
            data["libero"] = {"root": str(libero / "lerobot_v30"), "revision": LIBERO_REV,
                              "files": [{"path": str(p.relative_to(libero)),
                                         "bytes": p.stat().st_size, "sha256": sha256(p)}
                                        for p in sorted((libero / "lerobot_v30").rglob("*")) if p.is_file()]}

        if "robotwin" in benchmarks:
            parts = root / "robotwin2.0-fastwam"

            def download_part(i):
                path = Path(hf_hub_download("yuanty/robotwin2.0-fastwam", repo_type="dataset",
                                           revision=ROBOTWIN_REV,
                                           filename=f"robotwin2.0.tar.gz.part-{i:02d}", local_dir=parts))
                record = verified(path, PART_SHAS[i])
                if record["bytes"] != (10737418240 if i < 7 else 3924503300):
                    raise ValueError(f"Incorrect part length: {path}")
                print(json.dumps({"part": i, "verified": True}), flush=True)
                return record

            with ThreadPoolExecutor(max_workers=4) as pool:
                files = list(pool.map(download_part, range(8)))
            download_receipt = receipts / "robotwin_download.json"
            write_json(download_receipt, {"revision": ROBOTWIN_REV, "files": files})
            v2 = root / "robotwin2.0-v21"
            v3 = root / "robotwin2.0-v3"
            extraction_receipt = receipts / "robotwin_extraction.json"

            def build_extraction(temporary, receipt_path):
                run("extract_robotwin.py", "--download-receipt", download_receipt,
                    "--parts-root", parts, "--output", temporary, "--receipt", receipt_path)

            ensure_built(root, "robotwin_extraction", v2, extraction_receipt,
                         build_extraction, validate_extraction)
            conversion_receipt = receipts / "robotwin_conversion.json"

            def build_conversion(temporary, receipt_path):
                run("convert_robotwin_v3.py", "--v2-root", v2, "--v3-root", temporary,
                    "--extraction-receipt", extraction_receipt, "--receipt", receipt_path,
                    "--stats-root", temporary / ".staging_stats")
                shutil.rmtree(temporary / ".staging_stats")

            ensure_built(root, "robotwin_conversion", v3, conversion_receipt,
                         build_conversion, lambda directory, receipt, final: validate_conversion(directory, receipt, final, v2))
            clean = root / "robotwin2.0-clean480"
            if not (clean / "meta" / "info.json").exists():
                run("subset_robotwin_clean.py", "--src", v3, "--out", clean, "--tasks", 50)
            data["robotwin"] = {"root": str(v3), "clean_root": str(clean), "revision": ROBOTWIN_REV,
                                "download_receipt": str(download_receipt),
                                "conversion_receipt": str(conversion_receipt)}
        result = {"complete": True, "root": str(root), "data": data, "seconds": time.time() - started}
        write_json(receipts / f"ready_{'_'.join(benchmarks)}.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
