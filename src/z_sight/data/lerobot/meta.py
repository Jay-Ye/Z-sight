"""Light, read-only v3 metadata + episode-level access used by the shard cache.

Reads meta/info.json, meta/episodes/*/*.parquet and meta/tasks.parquet
directly (pandas/pyarrow); no lerobot import. Episode rows are contiguous in
the v3 data parquets, located via per-episode chunk/file indices.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from z_sight.data.lerobot.hf_source import UrlFor


def _episode_tasks(episodes: pd.DataFrame) -> dict[int, tuple[str, ...]]:
    """Map episode id -> task strings from the v3 ``tasks`` column, when present."""
    if "tasks" not in episodes.columns:
        return {}
    out: dict[int, tuple[str, ...]] = {}
    for episode_index, tasks in zip(episodes["episode_index"], episodes["tasks"]):
        if tasks is None:
            names: tuple[str, ...] = ()
        else:
            names = tuple(str(task) for task in tasks)
        out[int(episode_index)] = names
    return out


class V3DatasetMeta:
    def __init__(self, root: Path | str, url_for: UrlFor | None = None):
        self.root = Path(root)
        # Remote roots hand us a URL resolver: data/video files are read over
        # range requests rather than downloaded. meta/ is local under root.
        self._url_for = url_for
        info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(info["fps"])
        self.features = info["features"]
        self.splits = {
            str(name): str(spec) for name, spec in info.get("splits", {}).items()
        }
        self._data_tpl = info["data_path"]
        self._video_tpl = info.get("video_path")
        self.video_keys = [k for k, v in self.features.items() if v["dtype"] == "video"]
        episode_files = sorted(self.root.glob("meta/episodes/*/*.parquet"))
        eps = pd.concat(
            [
                pd.read_parquet(p, columns=self._episode_columns(episode_files[0]))
                for p in episode_files
            ],
            ignore_index=True,
        ).sort_values("episode_index").reset_index(drop=True)
        self.episodes = eps
        self.episode_lengths = [int(x) for x in eps["length"]]
        self.num_episodes = len(eps)
        self.episode_tasks = _episode_tasks(eps)

        # Bad-trajectory / idle-step filtering.
        # discarded_episode_indices: whole episodes to drop (from info.json)
        # step_filter: per-episode allowed step indices (from meta/step_filter.jsonl).
        self.discarded_episode_indices: set[int] = {
            int(i) for i in info.get("discarded_episode_indices", [])
        }
        # Overlay, not whole-file precedence: UNION in a repo-store info.json's
        # discarded_episode_indices too, so a stale store snapshot can't shadow
        # the dataset's own schema.
        from z_sight.data.stats_store import store_dir

        store_info_path = store_dir(self.root) / "info.json"
        if store_info_path.exists():
            store_info = json.loads(store_info_path.read_text())
            self.discarded_episode_indices |= {
                int(i) for i in store_info.get("discarded_episode_indices", [])
            }
        self.step_filter: dict[int, np.ndarray] = self._load_step_filter()

        tasks = pd.read_parquet(self.root / "meta" / "tasks.parquet")
        if "task" in tasks.columns and "task_index" in tasks.columns:  # layout A
            self._task_by_index: dict[int, str] = {
                int(ti): str(s) for ti, s in zip(tasks["task_index"], tasks["task"])
            }
        elif "task_index" in tasks.columns:  # layout B
            self._task_by_index = {
                int(row["task_index"]): str(idx) for idx, row in tasks.iterrows()
            }
        else:
            raise ValueError(
                f"{self.root}/meta/tasks.parquet has no 'task_index' column "
                f"(columns={list(tasks.columns)}); cannot map task indices to strings."
            )
        self.episode_task_indices = self._first_task_indices()

    def _first_task_indices(self) -> list[int | None]:
        """Row-ordered first task id of every episode; None for an episode without one.

        The v3 ``tasks`` column holds task strings (standard LeRobot) or task ids (the
        psi0 packs); both resolve through ``meta/tasks.parquet``. Consumed by the tempered
        per-task sampling (``sharding.task_keep_probs``), which keys tasks by id.
        """
        if "tasks" not in self.episodes.columns:
            return [None] * self.num_episodes
        index_by_name = {name: idx for idx, name in self._task_by_index.items()}
        out: list[int | None] = []
        for tasks in self.episodes["tasks"]:
            if tasks is None or len(tasks) == 0:
                out.append(None)
                continue
            first = tasks[0]
            if isinstance(first, (int, np.integer)):
                out.append(int(first))
                continue
            name = str(first)
            if name not in index_by_name:
                raise ValueError(
                    f"{self.root}: episode task {name!r} is not in meta/tasks.parquet"
                )
            out.append(index_by_name[name])
        return out

    def _episode_columns(self, sample_file: Path) -> list[str]:
        """The handful of episode columns this loader reads.
        """
        import pyarrow.parquet as pq

        wanted = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
        for vk in self.video_keys:
            wanted += [
                f"videos/{vk}/chunk_index",
                f"videos/{vk}/file_index",
                f"videos/{vk}/from_timestamp",
            ]
        # Arrow (top-level) names: the parquet leaf names list a list-typed column such
        # as ``tasks`` only as its ``element`` leaf.
        available = set(pq.ParquetFile(sample_file).schema_arrow.names)
        missing = [c for c in ("episode_index", "length") if c not in available]
        if missing:
            raise ValueError(
                f"{sample_file} is missing required episode column(s) {missing}; "
                f"got {sorted(available)[:10]}..."
            )
        return [c for c in wanted if c in available]

    def _load_step_filter(self) -> dict[int, np.ndarray]:
        """Per-episode allowed step indices, read from meta/step_filter.jsonl.

        Each JSONL line is ``{"episode_index": int, "step_indices": [...]}`` where
        ``step_indices`` are the steps to REMOVE (e.g. idle frames). Resolved via
        the repo stats store first, the dataset's own ``meta/`` second -- the same
        precedence as every other stats sidecar (``find_stats_file``), so a
        store-only mirror (e.g. from a streaming ``hf://`` scan) is picked up with
        no dataset-side write.
        """
        from z_sight.data.stats_store import find_stats_file

        path = find_stats_file(self.root, "meta/step_filter.jsonl")
        if path is None:
            return {}
        step_filter: dict[int, np.ndarray] = {}
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ep = int(rec["episode_index"])
                all_idx = np.arange(self.episode_lengths[ep])
                remove = np.asarray(rec.get("step_indices", []), dtype=np.int64)
                step_filter[ep] = np.setdiff1d(all_idx, remove)
        return step_filter

    def episode_ids(
        self,
        *,
        task_names: list[str] | None = None,
        episode_split: str | None = None,
    ) -> set[int] | None:
        """Episode ids matching a task list and/or a named ``info.json`` split.

        ``None`` means the caller asked for no selection. An explicit selection that
        matches nothing raises, so a typo cannot silently train on zero episodes.
        """
        if not task_names and not episode_split:
            return None
        chosen = set(range(self.num_episodes))
        if episode_split:
            spec = self.splits.get(episode_split)
            if spec is None:
                raise KeyError(
                    f"episode split {episode_split!r} is not in info.json splits "
                    f"{sorted(self.splits)}"
                )
            start_s, sep, end_s = spec.partition(":")
            if not sep:
                raise ValueError(
                    f"info.json split {episode_split!r} must be 'start:end', got {spec!r}"
                )
            chosen &= set(range(int(start_s), int(end_s)))
        if task_names:
            if not self.episode_tasks:
                raise ValueError(
                    f"{self.root} episode metadata has no 'tasks' column, so task "
                    f"names {task_names} cannot be selected."
                )
            wanted = set(task_names)
            chosen &= {
                ep for ep, names in self.episode_tasks.items() if wanted.intersection(names)
            }
        if not chosen:
            raise ValueError(
                f"{self.root}: no episodes match tasks={task_names} split={episode_split!r}"
            )
        return chosen

    def task_strings(self, task_indices: np.ndarray) -> list[str]:
        return [self._task_by_index[int(t)] for t in task_indices]

    def _resolve(self, relpath: str) -> Path | str:
        """Repo-relative path -> local path, or an ``hf://`` URL when remote.

        Callers hand the result to pyarrow/torchcodec, both of which read a URL
        over range requests as readily as a local file.
        """
        if self._url_for is not None:
            return self._url_for(relpath)
        return self.root / relpath

    def data_file(self, episode_index: int) -> Path | str:
        row = self.episodes.iloc[episode_index]
        return self._resolve(
            self._data_tpl.format(
                chunk_index=int(row["data/chunk_index"]),
                file_index=int(row["data/file_index"]),
            )
        )

    def read_episode_table(self, episode_index: int, columns: list[str]) -> pd.DataFrame:
        # Always fetch episode_index for row filtering; deduplicate if caller included it.
        extra = "episode_index"
        fetch_cols = list(dict.fromkeys(columns + [extra]))  # dedup, preserve order
        df = pd.read_parquet(self.data_file(episode_index), columns=fetch_cols)
        out = df[df["episode_index"] == episode_index].reset_index(drop=True)
        assert len(out) == self.episode_lengths[episode_index], (
            f"episode {episode_index}: expected {self.episode_lengths[episode_index]} rows, "
            f"got {len(out)}"
        )
        # Return only requested columns (drop episode_index if caller didn't ask for it)
        return out[columns]

    def read_episode_tables(
        self, episode_indices: list[int], columns: list[str]
    ) -> dict[int, pd.DataFrame]:
        """Batch variant of read_episode_table: each distinct data parquet is
        read ONCE and sliced per episode (~27x faster than per-episode reads
        when many episodes share one v3 file — the common case)."""
        from collections import defaultdict

        by_file: dict[Path | str, list[int]] = defaultdict(list)
        for ep in episode_indices:
            by_file[self.data_file(ep)].append(ep)
        fetch_cols = list(dict.fromkeys(columns + ["episode_index"]))
        out: dict[int, pd.DataFrame] = {}
        for path, eps in by_file.items():
            df_file = pd.read_parquet(path, columns=fetch_cols)
            for ep in eps:
                df = df_file[df_file["episode_index"] == ep].reset_index(drop=True)
                assert len(df) == self.episode_lengths[ep], (
                    f"episode {ep}: expected {self.episode_lengths[ep]} rows, got {len(df)}"
                )
                out[ep] = df[columns]
        return out

    def video_file(self, video_key: str, episode_index: int) -> Path | str:
        row = self.episodes.iloc[episode_index]
        return self._resolve(
            self._video_tpl.format(
                video_key=video_key,
                chunk_index=int(row[f"videos/{video_key}/chunk_index"]),
                file_index=int(row[f"videos/{video_key}/file_index"]),
            )
        )

    def video_from_timestamp(self, video_key: str, episode_index: int) -> float:
        return float(self.episodes.iloc[episode_index][f"videos/{video_key}/from_timestamp"])
