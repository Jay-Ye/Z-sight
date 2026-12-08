# UniData

UniData is the data Z-sight is pre-trained and mid-trained on: about 4,730 hours of egocentric human video and robot
trajectories from four public sources, converted to one format ([LeRobot v3.0](https://github.com/huggingface/lerobot),
AV1 video, 30 fps) with one consistent set of keys, so the eight datasets can be mixed without per-source loaders.
The code that converts the raw datasets to this format is in the [UniData repository](https://github.com/Jay-Ye/UniData).

| Dataset | Source | Embodiment | Episodes | Frames | Hours | Cameras | Size |
|---|---|---|---:|---:|---:|---|---:|
| [`Jay-Ye/EgoDex-LeRobot-V3.0`](https://huggingface.co/datasets/Jay-Ye/EgoDex-LeRobot-V3.0) | EgoDex | human | 338,233 | 89.6M | 829 | ego, 360x640 | 559 GB |
| [`Jay-Ye/EgoVerse-Mecka-LeRobot-V3.0`](https://huggingface.co/datasets/Jay-Ye/EgoVerse-Mecka-LeRobot-V3.0) | EgoVerse | human | 41,612 | 89.2M | 826 | ego, 360x640 | 1.43 TB |
| [`Jay-Ye/EgoVerse-Scale-LeRobot-V3.0`](https://huggingface.co/datasets/Jay-Ye/EgoVerse-Scale-LeRobot-V3.0) | EgoVerse | human | 17,090 | 23.4M | 217 | ego, 480x640 | 508 GB |
| [`Jay-Ye/EgoVerse-Aria-LeRobot-V3.0`](https://huggingface.co/datasets/Jay-Ye/EgoVerse-Aria-LeRobot-V3.0) | EgoVerse | human | 44,747 | 11.2M | 104 | ego, 480x640 | 83 GB |
| [`jay-ye99/AgiBotWorld-Beta-gripper-LeRobot-V3.0`](https://huggingface.co/datasets/jay-ye99/AgiBotWorld-Beta-gripper-LeRobot-V3.0) | AgiBot World Beta | AgiBot A2D, grippers | 157,524 | 282.5M | 2,616 | head + 2 wrist, 480x640 | 9.0 TB |
| [`jay-ye99/AgiBotWorld-Beta-dexhand-LeRobot-V3.0`](https://huggingface.co/datasets/jay-ye99/AgiBotWorld-Beta-dexhand-LeRobot-V3.0) | AgiBot World Beta | AgiBot A2D, dexterous hands | 8,710 | 11.4M | 106 | head, 480x640 | 117 GB |
| [`Jay-Ye/HumanoidEveryday-G1-LeRobot-V3.0`](https://huggingface.co/datasets/Jay-Ye/HumanoidEveryday-G1-LeRobot-V3.0) | Humanoid Everyday | Unitree G1 | 4,064 | 1.78M | 16 | head, 480x640 | 12 GB |
| [`Jay-Ye/HumanoidEveryday-H1-LeRobot-V3.0`](https://huggingface.co/datasets/Jay-Ye/HumanoidEveryday-H1-LeRobot-V3.0) | Humanoid Everyday | Unitree H1 | 4,885 | 1.66M | 15 | head, 480x640 | 15 GB |

Human video: about 1,980 hours. Robot data: about 2,750 hours. Hours are frames divided by 30 fps.

### What is in each dataset

Every repository is a standard LeRobot v3.0 dataset:

```
meta/info.json            features, fps, episode and frame counts, file layout
meta/stats.json           per-feature statistics
meta/tasks.parquet        language instructions (indexed by task_index)
meta/episodes/            per-episode offsets and lengths
data/chunk-XXX/file-XXX.parquet                 low-dimensional features, one row per frame
videos/<camera key>/chunk-XXX/file-XXX.mp4      AV1 video, many episodes per file
```

| Datasets | Per-frame features (besides the video and the LeRobot index columns) |
|---|---|
| EgoDex | `observation.pose` (68 body and hand joints, 7-D pose each), `observation.pose_confidence`, camera intrinsics and extrinsics |
| EgoVerse (Mecka, Scale, Aria) | per hand: `observation.hand_keypoints.*` (21 x 3), `observation.wrist_pose.*`, `observation.ee_pose.*`; `observation.head_pose`, `observation.eye_gaze`, camera intrinsics and extrinsics |
| AgiBot World Beta (gripper / dexhand) | `observation.state` (55-D / 65-D), `action` (36-D / 46-D), intrinsics and extrinsics for every camera |
| Humanoid Everyday (G1 / H1) | `observation.state` (43-D / 39-D), `action` (14-D), `observation.imu`, per hand `observation.ee_pose.*`, `observation.wrist_pose.*`, `observation.hand_keypoints.*`, `observation.head_rmat`, camera intrinsics |

The camera key is `observation.images.ego` for human video and `observation.images.head` for robots (the AgiBot gripper
set adds `observation.images.hand_left` and `observation.images.hand_right`). The EgoVerse and AgiBot sets also keep the
original scene, sub-task and skill annotations as extra tables under `meta/`.

### Access

The datasets are gated: open the dataset page, accept the access conditions, then log in on your machine.

```bash
pip install -U huggingface_hub pyarrow
huggingface-cli login
```

### Streaming without downloading

Nothing has to be downloaded up front. Low-dimensional features and videos can be read straight from the Hub:

```python
import json
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

repo = "Jay-Ye/HumanoidEveryday-G1-LeRobot-V3.0"
fs = HfFileSystem()
root = f"datasets/{repo}"

info = json.load(fs.open(f"{root}/meta/info.json"))
print(info["total_episodes"], "episodes at", info["fps"], "fps")

# low-dimensional features: one parquet row per frame
files = sorted(fs.glob(f"{root}/data/*/*.parquet"))
with fs.open(files[0], "rb") as f:
    batch = next(pq.ParquetFile(f).iter_batches(batch_size=4))
print(batch.schema.names)

# video: decode frames through the same remote file handle (pip install torchcodec)
from torchcodec.decoders import VideoDecoder

videos = sorted(fs.glob(f"{root}/videos/observation.images.head/*/*.mp4"))
with fs.open(videos[0], "rb") as f:
    frame = VideoDecoder(f)[0]  # uint8 tensor, (3, 480, 640)
```

Video files hold many episodes each and are about 500 MB, so opening one remotely takes a while; decoding after that is
random access. Which rows of a video file belong to which episode is recorded in `meta/episodes/` (standard LeRobot v3.0 bookkeeping).
The Z-sight training code reads all eight repositories directly through `hf://datasets/<repo>` paths with this
mechanism, so pre-training and mid-training run without a local copy (see `configs/train/pretrain.py` and
`configs/train/midtrain.py`).

### Downloading

For repeated training a local copy is faster. Mind the sizes in the table above; the AgiBot gripper set alone is 9 TB.

```python
from huggingface_hub import snapshot_download

snapshot_download("Jay-Ye/HumanoidEveryday-G1-LeRobot-V3.0", repo_type="dataset", local_dir="data/he_g1")

# metadata only, to inspect a dataset before committing to the full download
snapshot_download("jay-ye99/AgiBotWorld-Beta-gripper-LeRobot-V3.0", repo_type="dataset",
                  local_dir="data/agibot_gripper", allow_patterns=["meta/*", "meta/**"])
```

### How Z-sight uses UniData

| Stage | Data | Hours |
|---|---|---:|
| 1. Pre-training (VLM with discrete FAST action tokens) | EgoDex, EgoVerse | about 2,000 |
| 2. Mid-training (foresight and action experts) | AgiBot World Beta, Humanoid Everyday, with human video replayed at 20% of the sampling mass | about 2,750 robot |
| 3. Post-training | demonstrations of the target robot or benchmark | |

### Real-robot data

[`Jay-Ye/Z-Sight-data`](https://huggingface.co/datasets/Jay-Ye/Z-Sight-data) holds the teleoperated Unitree G1
demonstrations used for the real-robot experiments: ten household tasks, 557 episodes, 243,600 frames at 10 Hz, one
LeRobot v3.0 dataset per task. See its dataset card for the task list and format.

### Sources and licenses

UniData is a re-formatted copy of existing datasets. The original authors hold the rights to the data, and each converted
dataset is distributed under the license of its source:

| Datasets | Source | License |
|---|---|---|
| EgoDex | [EgoDex](https://github.com/apple/ml-egodex) (Apple), [arXiv:2505.11709](https://arxiv.org/abs/2505.11709) | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| EgoVerse (Mecka, Scale, Aria) | [EgoVerse](https://egoverse.ai), [arXiv:2604.07607](https://arxiv.org/abs/2604.07607) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| AgiBot World Beta (gripper, dexhand) | [AgiBot World](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta), [arXiv:2503.06669](https://arxiv.org/abs/2503.06669) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Humanoid Everyday (G1, H1) | [Humanoid Everyday](https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday), [arXiv:2510.08807](https://arxiv.org/abs/2510.08807) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |

EgoDex and AgiBot World are for non-commercial use only. The terms of the source take precedence over anything stated
here. If you use UniData, please cite the original datasets alongside Z-sight.
