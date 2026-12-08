"""Training experiment configs. Each module exposes ``get_config() -> LaunchConfig``.

Configs live in role-based subpackages (``baselines/<baseline>``, ``officials``,
``sweeping``, ``smoke``). Launch commands name an experiment by its bare module
name, e.g. ``qwen35pi_unified_mix_fast_pretrain_fitted``; the resolver below finds
it wherever it lives. A dotted name (``officials.qwen35pi_...``) is imported as-is.
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from pathlib import Path
from types import ModuleType


def _walk(package: str) -> dict[str, list[str]]:
    """basename -> fully qualified module names, over every subpackage."""
    root = importlib.import_module(package)
    found: dict[str, list[str]] = {}
    for info in pkgutil.walk_packages(root.__path__, prefix=package + "."):
        if info.ispkg:
            continue
        found.setdefault(info.name.rsplit(".", 1)[-1], []).append(info.name)
    return found


def experiment_module_name(exp: str, package: str = "configs.train") -> str:
    """Fully qualified module for *exp*: dotted names pass through, bare names are
    searched across the subpackages and must match exactly one module."""
    if "." in exp:
        return f"{package}.{exp}"
    found = _walk(package)
    matches = found.get(exp, [])
    if len(matches) == 1:
        return matches[0]
    if not matches:
        by_folder: dict[str, list[str]] = {}
        for base, names in found.items():
            for name in names:
                rel = name[len(package) + 1:]
                folder = rel.rsplit(".", 1)[0] if "." in rel else "."
                by_folder.setdefault(folder, []).append(base)
        listing = "\n".join(
            f"  {folder}: {', '.join(sorted(bases))}" for folder, bases in sorted(by_folder.items())
        )
        raise ValueError(f"unknown experiment {exp!r}. Available:\n{listing}")
    raise ValueError(
        f"experiment name {exp!r} is ambiguous: {', '.join(sorted(matches))}. "
        "Use the dotted form or rename one of them."
    )


def load_experiment(exp: str, package: str = "configs.train") -> ModuleType:
    """Import the experiment module (see :func:`experiment_module_name`)."""
    return importlib.import_module(experiment_module_name(exp, package))


def experiment_file(exp: str, package: str = "configs.train") -> Path:
    """Source file of the experiment module, without importing it."""
    spec = importlib.util.find_spec(experiment_module_name(exp, package))
    if spec is None or spec.origin is None:
        raise ValueError(f"experiment {exp!r} has no source file")
    return Path(spec.origin)
