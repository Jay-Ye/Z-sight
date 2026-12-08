"""Shard assembly.

Fill rules:
- close the current shard early if adding an episode would push it past
  2 * shard_size (bounds shard-size variance / wasted decode work)
- a lone episode longer than shard_size becomes its own shard (episodes are
  the indivisible unit)
- flush the partial tail; drop the empty tail produced by an exact boundary
"""
from __future__ import annotations

import numpy as np


def generate_shards(
    episode_lengths: list[int],
    shard_size: int,
    seed: int | None,
    *,
    step_filter: dict[int, np.ndarray] | None = None,
    discard_indices: set[int] | None = None,
) -> tuple[list[list[int]], np.ndarray]:
    """Pack episode indices into shards of ~shard_size total timesteps.

    Args:
        episode_lengths: timestep count per episode (index = episode id).
        shard_size: target timesteps per shard.
        seed: global-shuffle seed; None keeps the natural episode order
            (useful for tests and deterministic eval).
        step_filter: optional {episode id -> allowed step indices}. When an
            episode is keyed, its *effective* length (and thus its contribution
            to shard sizes) is the number of allowed steps, not its raw length.
            Absent episodes keep their full length.
        discard_indices: optional set of episode ids to drop entirely (bad
            trajectories, from info.json's ``discarded_episode_indices``).

    Returns:
        (shards, shard_lengths): list of episode-id lists and an int array of
        per-shard *effective* timestep totals.
    """
    assert episode_lengths and all(n > 0 for n in episode_lengths), (
        "episode_lengths must be non-empty with all positive values"
    )
    assert shard_size > 0, f"shard_size must be positive, got {shard_size}"
    step_filter = step_filter or {}
    discard_indices = discard_indices or set()

    def eff_len(ep: int) -> int:
        if ep in step_filter:
            return int(len(step_filter[ep]))
        return int(episode_lengths[ep])

    order = list(range(len(episode_lengths)))
    if seed is not None:
        rng = np.random.default_rng([0x5A4D, int(seed)])
        order = [int(i) for i in rng.permutation(len(episode_lengths))]

    shards: list[list[int]] = [[]]
    shard_lengths: list[int] = []
    curr = 0
    expected_total = 0
    for ep in order:
        if ep in discard_indices:
            continue
        n = eff_len(ep)
        if n <= 0:  # fully filtered episode contributes no steps
            continue
        expected_total += n
        if curr > 0 and curr + n > 2 * shard_size:
            shard_lengths.append(curr)
            shards.append([])
            curr = 0
        shards[-1].append(ep)
        curr += n
        if curr >= shard_size:
            shard_lengths.append(curr)
            shards.append([])
            curr = 0
    if shards[-1]:
        shard_lengths.append(curr)
    else:
        shards.pop()

    assert shards, "no episodes left after discard/step filtering"
    assert len(shards) == len(shard_lengths)
    return shards, np.asarray(shard_lengths, dtype=np.int64)


def task_keep_probs(
    episode_lengths: list[int],
    episode_tasks: list[int | None],
    power: float,
    *,
    include: set[int] | None = None,
) -> np.ndarray:
    """Per-episode keep probability that tempers the per-task sample shares.

    With every frame equally likely (the default), task t receives a share of the samples
    proportional to its frame count F_t. Thinning task t's frames by
    ``(F_t / F_min) ** (power - 1)`` makes that share proportional to ``F_t ** power``
    instead: ``power=1`` keeps everything, ``power=0.5`` is square-root tempering,
    ``power=0`` equalizes the tasks. The shortest task always keeps every frame.

    ``episode_lengths[i]`` is the number of frames episode i contributes (after any step
    filter); ``episode_tasks[i]`` is its task id (None => the episode is its own task);
    ``include`` restricts the frame counts (and the returned probabilities) to those
    episodes — the others get 0, as does any task whose frame count is 0. Returns a float
    array indexed by episode id.
    """
    if not 0.0 <= power <= 1.0:
        raise ValueError(f"task_sample_power must be in [0, 1], got {power}")
    n = len(episode_lengths)
    if len(episode_tasks) != n:
        raise ValueError(f"episode_tasks has {len(episode_tasks)} entries for {n} episodes")
    ids = list(range(n)) if include is None else sorted(i for i in include if 0 <= i < n)
    keep = np.zeros(n, dtype=np.float64)
    keep[ids] = 1.0
    if power == 1.0 or not ids:
        return keep

    def key(i: int) -> object:
        return episode_tasks[i] if episode_tasks[i] is not None else ("episode", i)

    frames: dict[object, int] = {}
    for i in ids:
        frames[key(i)] = frames.get(key(i), 0) + int(episode_lengths[i])
    positive = [f for f in frames.values() if f > 0]
    f_min = min(positive) if positive else 1
    for i in ids:
        f = frames[key(i)]
        keep[i] = (f / f_min) ** (power - 1.0) if f > 0 else 0.0
    return keep


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finalizer — a deterministic, platform-independent uint64 hash."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def val_episode_indices(num_episodes: int, val_fraction: float, seed: int) -> set[int]:
    """Episode ids held out for validation.

    Each episode is assigned independently by hashing ``(seed, episode id)`` to a
    uniform value in [0, 1) and holding it out when that value < ``val_fraction``.
    The assignment depends on the episode *id* only — so appending episodes to a 
    dataset never moves an existing episode between splits (the new ones simply 
    get their own draw).
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    if val_fraction == 0.0 or num_episodes <= 0:
        return set()
    ids = np.arange(num_episodes, dtype=np.uint64)
    h = _splitmix64(ids ^ _splitmix64(np.asarray(int(seed) & 0xFFFFFFFFFFFFFFFF, dtype=np.uint64)))
    u = (h >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)  # [0, 1)
    return {int(i) for i in np.flatnonzero(u < val_fraction)}
