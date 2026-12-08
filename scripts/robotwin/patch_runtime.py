"""Apply RoboTwin's upstream runtime patches and optional Blackwell OIDN fix.

Run inside the isolated simulator environment. --oidn-lib-dir points to lib/
from https://github.com/RenderKit/oidn/releases/tag/v2.3.3 (Linux x86_64).
The downloaded archive SHA256 used here is
3c385230d9e6f63527ba72f2229594dbac5051674219d72e0044b5d0b841796f.
OIDN2.3.3 adds Blackwell support; Sapien3.0.0b1 bundles unsupported OIDN2.0.1.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oidn-lib-dir", type=Path)
    parser.add_argument("--receipt-dir", required=True, type=Path)
    args = parser.parse_args()
    import sapien
    import mplib
    output = args.receipt_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sapien_path = Path(sapien.__file__).parent
    loader = sapien_path / "wrapper/urdf_loader.py"
    source = loader.read_text()
    source = source.replace('with open(urdf_file, "r")', 'with open(urdf_file, "r", encoding="utf-8")')
    source = source.replace('with open(srdf_file, "r")', 'with open(srdf_file, "r", encoding="utf-8")')
    loader.write_text(source)
    planner = Path(mplib.__file__).parent / "planner.py"
    source = planner.read_text()
    old = "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:"
    new = "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:"
    if old not in source and new not in source:
        raise ValueError("Unexpected MPLib source; inspect before applying upstream patch")
    planner.write_text(source.replace(old, new))
    if args.oidn_lib_dir:
        expected = {"libOpenImageDenoise.so.2.3.3": "9ac9dcd18318cae879efb01c14cff72c2c4275428a15e5ab6e94c8ff8a43c4dc",
                    "libOpenImageDenoise_core.so.2.3.3": "eadb2437d6ac4a88e5746980495ba1091f7d14745e3000b82a9382093d22f351",
                    "libOpenImageDenoise_device_cuda.so.2.3.3": "12b3ff87cfa4b6a90481b757f5a56ee69380a45e3dcaeadf8dd22cb73d4f714a"}
        for name, sha in expected.items():
            if digest(args.oidn_lib_dir / name) != sha:
                raise ValueError(f"OIDN library SHA mismatch: {name}")
        target_dir = sapien_path / "oidn_library"
        backup = output / "oidn_before_patch"
        if not backup.exists():
            shutil.copytree(target_dir, backup)
        for source in args.oidn_lib_dir.glob("*.so*"):
            target = target_dir / source.name
            if target.exists() or target.is_symlink():
                target.unlink()
            if source.is_symlink():
                target.symlink_to(source.readlink())
            else:
                shutil.copy2(source, target)
        # Sapien's _oidn_tricks.py loads these exact filenames through ctypes.
        for name in ("libOpenImageDenoise", "libOpenImageDenoise_core", "libOpenImageDenoise_device_cuda"):
            alias = target_dir / (name + ".so.2.0.1")
            if alias.exists() or alias.is_symlink():
                alias.unlink()
            alias.symlink_to(name + ".so.2.3.3")
    packages = {name: version(name) for name in ("numpy", "scipy", "sapien", "mplib", "torch", "nvidia_curobo", "warp-lang", "open3d", "toppra")}
    hashes = {str(path.relative_to(sapien_path)): digest(path) for path in (sapien_path / "oidn_library").glob("*.so*")}
    receipt = {"packages": packages, "oidn_libraries": hashes,
               "patched_sources": {str(loader): digest(loader), str(planner): digest(planner)}}
    (output / "runtime_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
