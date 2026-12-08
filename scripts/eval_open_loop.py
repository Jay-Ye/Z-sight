"""Open-loop offline eval: predicted vs ground-truth actions on held-out episodes.

Drives ``Policy.from_checkpoint``. For every sampled step of the val split it
feeds the model the dataset observation (frame + state + task text), decodes
the predicted chunk back to the RAW action space, and compares against the
ground-truth chunk in physical units (training losses live in normalized
spaces and are not comparable across recipes; this metric is).

Two naive baselines calibrate the scale:
  - ``repeat``: hold the previous action a[t-1] constant over the horizon
    (what a frozen controller would do);
  - ``mean``: predict the dataset per-dim mean action.
A model that has learned something must sit well below both.

Usage:
  python scripts/eval_open_loop.py \
      --checkpoint <run dir>/<step> --dataset-path <v3 dataset dir> \
      --embodiment real_g1 --stride 8
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))


def main() -> None:
    from z_sight.policy.policy import COMPILE_MODES, Policy

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-path", required=True)
    ap.add_argument("--embodiment", default="real_g1")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--val-split-seed", type=int, default=42)
    ap.add_argument("--stride", type=int, default=8, help="sample every N steps")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile-mode", choices=COMPILE_MODES, default="auto")
    ap.add_argument("--out", default=None, help="JSON output path (default: <ckpt>/offline_eval.json)")
    args = ap.parse_args()

    import torch  # noqa: F401  (Policy pulls it in anyway)

    from z_sight.data.embodiment_topology import get_topology
    from z_sight.data.gr00t.embodiment_tags import EmbodimentTag

    tag = EmbodimentTag.resolve(args.embodiment)
    policy = Policy.from_checkpoint(
        args.checkpoint, device=args.device, embodiment_tag=tag, compile_mode=args.compile_mode,
    )
    proc = policy.processor
    mcs = proc.get_modality_configs()[tag.value]
    horizon = len(mcs["action"].delta_indices)

    from z_sight.data.lerobot.sharded_dataset import ShardedV3SingleDataset

    topo = get_topology(args.embodiment)
    ds = ShardedV3SingleDataset(
        args.dataset_path, tag, mcs, columns=topo.columns, adapter=topo.adapter,
        shard_size=2000, seed=42, val_fraction=args.val_fraction,
        val_split_seed=args.val_split_seed, split="val",
    )
    ep_len = {int(e): int(n) for e, n in enumerate(ds.meta.episode_lengths)}
    # Supply history through the current frame, excluding future supervision frames.
    video_deltas = list(mcs["video"].delta_indices)
    cur = video_deltas.index(0)
    stats = ds.get_dataset_statistics()
    action_key = mcs["action"].modality_keys[0]
    mean_action = np.asarray(stats["action"][action_key]["mean"], dtype=np.float32)

    per_model: dict[str, list] = defaultdict(list)   # metric -> list per sample
    per_task: dict[str, list] = defaultdict(list)
    per_h: list[np.ndarray] = []                     # per-sample (H,) L1 profile
    n = 0
    for shard in ds.shards:
        cache = ds.build_cache(ds.shards.index(shard))
        for ep in shard:
            L = ep_len[int(ep)]
            for t in range(1, L - horizon, args.stride):
                vla = ds.build_vla_step(cache.get_window(ep, t), ep, t)
                gt = np.asarray(vla.actions[action_key], dtype=np.float32)  # (H, D) raw
                prev = np.asarray(
                    ds.build_vla_step(cache.get_window(ep, t - 1), ep, t - 1).actions[action_key][0],
                    dtype=np.float32,
                )
                obs = {
                    "images": {k: np.stack([np.asarray(f) for f in v[: cur + 1]])
                               for k, v in vla.images.items()},  # (T<=H, h, w, 3), oldest->current
                    "states": {k: np.asarray(v, dtype=np.float32).reshape(-1)
                               for k, v in vla.states.items()},
                    "text": vla.text or "",
                }
                pred = policy.infer(obs)["action"]  # (H, D) raw

                l1 = np.abs(pred - gt)
                per_model["l1"].append(l1.mean())
                per_model["mse"].append(((pred - gt) ** 2).mean())
                per_model["l1_body"].append(l1[:, :64].mean())
                per_model["l1_hand"].append(l1[:, 64:].mean())
                per_model["l1_repeat"].append(np.abs(prev[None, :] - gt).mean())
                per_model["l1_mean"].append(np.abs(mean_action[None, :] - gt).mean())
                per_h.append(l1.mean(axis=1))
                per_task[vla.text or "?"].append(l1.mean())
                n += 1

    summary = {
        "checkpoint": args.checkpoint,
        "n_samples": n,
        "val_episodes": sorted({int(e) for s in ds.shards for e in s}),
        "model_l1": float(np.mean(per_model["l1"])),
        "model_mse": float(np.mean(per_model["mse"])),
        "model_l1_body[0:64]": float(np.mean(per_model["l1_body"])),
        "model_l1_hand[64:78]": float(np.mean(per_model["l1_hand"])),
        "baseline_repeat_l1": float(np.mean(per_model["l1_repeat"])),
        "baseline_mean_l1": float(np.mean(per_model["l1_mean"])),
        "l1_by_horizon_step": [float(x) for x in np.mean(np.stack(per_h), axis=0)],
        "l1_by_task": {k: float(np.mean(v)) for k, v in per_task.items()},
    }
    out = Path(args.out) if args.out else Path(args.checkpoint) / "offline_eval.json"
    out.write_text(json.dumps(summary, indent=2))

    print(f"\n=== open-loop eval: {args.checkpoint} ===")
    print(f"samples: {n}  val episodes: {summary['val_episodes']}")
    print(f"model    L1 {summary['model_l1']:.4f}   MSE {summary['model_mse']:.4f}   "
          f"body {summary['model_l1_body[0:64]']:.4f}   hand {summary['model_l1_hand[64:78]']:.4f}")
    print(f"repeat-baseline L1 {summary['baseline_repeat_l1']:.4f}   "
          f"mean-baseline L1 {summary['baseline_mean_l1']:.4f}")
    h = summary["l1_by_horizon_step"]
    print(f"L1 by horizon step: h0 {h[0]:.4f} -> h{len(h)-1} {h[-1]:.4f}")
    for k, v in summary["l1_by_task"].items():
        print(f"  task {k[:50]!r}: L1 {v:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
