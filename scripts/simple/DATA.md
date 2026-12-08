# SIMPLE training data

Post-training on SIMPLE (`configs/train/simple.py`) reads two public LeRobot datasets of the Unitree G1
decoupled-WBC demonstrations, 17 tasks in total:

| Dataset | Tasks | Episodes | Frames |
|---|---:|---:|---:|
| [`USC-PSI-Lab/SIMPLE-decoupled-wbc-Teleop`](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-decoupled-wbc-Teleop) | 12 teleoperation tasks | 1,128 | 465,228 |
| [`USC-PSI-Lab/SIMPLE-decoupled-wbc-MP`](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-decoupled-wbc-MP) | 5 motion-planning tasks | 389 | 141,101 |

Both are published in LeRobot v2.1 (one parquet and one video per episode); the Z-sight loader reads LeRobot v3.0,
so they are converted once. The conversion does not re-encode video or change any recorded value.

## 1. Download (about 2.2 GB)

```bash
hf download USC-PSI-Lab/SIMPLE-decoupled-wbc-Teleop --repo-type dataset --local-dir data/simple_v21/SIMPLE-decoupled-wbc-Teleop
hf download USC-PSI-Lab/SIMPLE-decoupled-wbc-MP     --repo-type dataset --local-dir data/simple_v21/SIMPLE-decoupled-wbc-MP
```

## 2. Convert to LeRobot v3.0

The converter wraps the official LeRobot `v2.1 -> v3.0` tool. Install it on top of the model environment without
dependencies, so the pinned packages stay untouched:

```bash
pip install --no-deps -r docker/requirements-data.txt

for name in Teleop MP; do
  python scripts/data/convert_lerobot_v2_to_v3.py \
      --v2-root data/simple_v21/SIMPLE-decoupled-wbc-$name \
      --v3-root data/simple/SIMPLE-decoupled-wbc-$name \
      --embodiment simple_g1
done
```

The script recomputes frame-level statistics of the low-dimensional features (written to `meta/stats.json` of the
download and copied into the output), converts a staging copy with the official tool, and copies `meta/modality.json`
into the result. It takes about a minute per dataset.

## 3. Result

```
data/simple/
├── SIMPLE-decoupled-wbc-Teleop/      # meta/{info.json,stats.json,modality.json,tasks.parquet,episodes/}, data/, videos/
└── SIMPLE-decoupled-wbc-MP/
```

`configs/train/simple.py` looks for these two directories under `$ZSIGHT_SIMPLE_DATA` (default `data/simple`) and
samples them in proportion to their frame counts, i.e. uniformly over all frames. States and actions are normalized
with the minimum and maximum over both datasets.

```bash
accelerate launch --multi_gpu --num_processes 8 scripts/train.py simple
```
