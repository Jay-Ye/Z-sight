<div align="center">

# $\mathcal{Z}$-sight: Unifying Vision-Language-Action and Latent World Modeling

<p>
  <a href="https://junjieye.com">Junjie Ye</a><sup>1,2*</sup>,
  <a href="https://zhaoy37.github.io">Yiqi Zhao</a><sup>2*</sup>,
  <a href="https://www.muchenxu.com/">Muchen Xu</a><sup>2*</sup>,
  <a href="https://celinawa.github.io/">Celina Shiyu Wang</a><sup>2</sup>,
  <a href="https://www.linkedin.com/in/hao-dong-711324309/">Hao Dong</a><sup>2</sup>,
  <a href="https://gelev97.github.io">Ruohai Ge</a><sup>2</sup>,
  <a href="https://rongxuezoe.github.io">Rong Xue</a><sup>2</sup>,
  <a href="https://personal-site-abc.pages.dev">Benjamin J Kolligs</a><sup>1</sup>,<br/>
  <a href="https://adityadutt09.github.io/">Aditya Dutt</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?hl=en&user=7P_TO5sAAAAJ">Sasanka Nagavalli</a><sup>1</sup>,
  <a href="https://www.linkedin.com/in/nassim-a-samad-8bb56733/">Nassim A. Samad</a><sup>1</sup>,
  <a href="http://robotics.usc.edu/~gaurav/">Gaurav S. Sukhatme</a><sup>2</sup>,
  <a href="https://jdeshmukh.github.io">Jyotirmoy V. Deshmukh</a><sup>2</sup>,
  <a href="https://yuewang.xyz">Yue Wang</a><sup>2†</sup>,
  <a href="https://yuliangguo.github.io">Yuliang Guo</a><sup>1†</sup>
</p>

<p>
  <sup>1</sup><a href="https://mavenrobotics.ai">Maven Robotics</a> &nbsp;&middot;&nbsp;
  <sup>2</sup><a href="https://www.usc.edu">University of Southern California</a><br/>
  <sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>†</sup>Equal advising</sub>
</p>

<p>
  <a href="https://junjieye.com/Z-sight/">
    <img src="https://img.shields.io/badge/Project%20Page-0071e3?logo=googlechrome&logoColor=white" alt="Project page"/>
  </a>
  <a href="https://arxiv.org/abs/2611.24940">
    <img src="https://img.shields.io/badge/arXiv-2611.24940-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"/>
  </a>
  <a href="https://huggingface.co/Jay-Ye/Z-sight">
    <img src="https://img.shields.io/badge/HF%20Checkpoints-Z--sight-ffd21e?logo=huggingface&logoColor=black" alt="Checkpoints"/>
  </a>
  <a href="https://huggingface.co/collections/Jay-Ye/unidata">
    <img src="https://img.shields.io/badge/HF%20Data-UniData-ffd21e?logo=huggingface&logoColor=black" alt="UniData"/>
  </a>
  <a href="https://github.com/Jay-Ye/UniData">
    <img src="https://img.shields.io/badge/Code-UniData-181717?logo=github&logoColor=white" alt="UniData code"/>
  </a>
  <a href="https://huggingface.co/datasets/Jay-Ye/Z-Sight-data">
    <img src="https://img.shields.io/badge/HF%20Data-Real%20robot-ffd21e?logo=huggingface&logoColor=black" alt="Real-robot data"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2ea44f" alt="Apache 2.0 license"/>
  </a>
</p>

<a href="https://junjieye.com/Z-sight/">
  <img src="assets/teaser.gif" alt="Z-sight controlling a Unitree G1 humanoid in a real-world task" width="720"/>
</a>

</div>

---

Z-sight is a robot foundation model that predicts future spatial tokens in the visual token space of its own VLM and
denoises them jointly with continuous actions. A Qwen3.5-2B VLM encodes the instruction, the proprioceptive state and a
short camera history. Beside it, a foresight expert predicts future visual tokens and an action expert generates the
action chunk. The future targets come from an EMA teacher of the policy's own vision encoder, so targets and policy stay in
the same, co-evolving space.

## Contents

- [Checkpoints](#checkpoints)
- [Installation](#installation)
- [Evaluate a released checkpoint](#evaluate-a-released-checkpoint): [RoboTwin 2.0](#robotwin-20), [LIBERO](#libero), [SIMPLE](#simple), [real Unitree G1](#real-unitree-g1)
- [Train](#train): [pre-training](#stage-1-pre-training), [mid-training](#stage-2-mid-training), [post-training](#stage-3-post-training)
- [Data](#data)

## Checkpoints

All checkpoints are in [`Jay-Ye/Z-sight`](https://huggingface.co/Jay-Ye/Z-sight) on the Hugging Face Hub, one folder
each (`model.safetensors`, `metadata.pt` with the training config, `norm_stats.pt`).

| Folder | Stage | Trained on | Result |
|---|---|---|---|
| `pretrain` | 1, pre-training, 200k steps | EgoDex, EgoVerse | |
| `midtrain` | 2, mid-training, 300k steps | AgiBot World Beta, Humanoid Everyday, human replay | |
| `robotwin` | 3, post-training, 100k steps | RoboTwin 2.0 clean demonstrations, 50 tasks | 82.4 clean / 40.1 randomized |
| `libero` | 3, post-training, 80k steps | LIBERO, four suites jointly | 97.7 average |
| `simple` | 3, post-training, 50k steps | SIMPLE, 17 whole-body Unitree G1 tasks | 82.5 / 82.5 / 72.5 (level 0 / 1 / hard) |
| `real_g1` | 3, post-training, 20k steps | ten real Unitree G1 tasks | |

```bash
pip install -U huggingface_hub
hf download Jay-Ye/Z-sight --include 'robotwin/*' --local-dir checkpoints      # -> checkpoints/robotwin
```

## Installation

Everything runs in Docker. One Dockerfile with three build targets; build only the ones you need:

```bash
git clone https://github.com/Jay-Ye/Z-sight.git && cd Z-sight
docker build -f docker/Dockerfile --target model    -t z-sight:model    .   # training and policy server, no simulator
docker build -f docker/Dockerfile --target libero   -t z-sight:libero   .   # model + LIBERO simulator
docker build -f docker/Dockerfile --target robotwin -t z-sight:robotwin .   # model + RoboTwin 2.0 simulator
```

`model` contains no simulator. SIMPLE
is optional and is installed separately in its own environment by following its instructions. `libero` and `robotwin` each add one simulator on top of `model`. To use several, simply run
the `docker build` command of each target you need: it builds upon the `model` layers already on your
machine, so each additional image only adds its simulator.

Launch the container with the repository mounted:

```bash
docker run --gpus all --network host --shm-size 64g -it --rm \
    -v $PWD:/workspace -v $HOME/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN -e WANDB_API_KEY z-sight:model
```

## Evaluate a released checkpoint

Each benchmark has one command that starts the policy server, runs every rollout of the protocol used in the paper and
prints the success rates. All of them resume when rerun with the same output directory.

### RoboTwin 2.0

The evaluation runs on the unmodified official [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) code (tag
`release`) and follows its evaluation loop: on every scene seed the scripted expert runs first, and the policy is
evaluated with an unseen instruction on the seeds the expert solves. `setup_robotwin.sh` fetches the code and the
official assets.

```bash
docker run --gpus all --network host --shm-size 64g -it --rm -e NVIDIA_DRIVER_CAPABILITIES=all \
    -v $PWD:/workspace -v /path/to/robotwin_root:/robotwin z-sight:robotwin
# inside the container
scripts/robotwin/setup_robotwin.sh /robotwin                    # once; the assets are about 17 GB
hf download Jay-Ye/Z-sight --include 'robotwin/*' --local-dir checkpoints
scripts/robotwin/run_eval.sh checkpoints/robotwin /robotwin outputs/robotwin
```

Protocol: 50 tasks x 2 conditions (`demo_clean`, `demo_randomized`), 20 episodes each, 25 executed actions per replan,
10 denoising steps, two-frame history. `EPISODES=100` evaluates 100 episodes per cell. Details: [scripts/robotwin/README.md](scripts/robotwin/README.md).

### LIBERO

```bash
docker run --gpus all --network host --shm-size 64g -it --rm -e NVIDIA_DRIVER_CAPABILITIES=all \
    -v $PWD:/workspace z-sight:libero
# inside the container
hf download Jay-Ye/Z-sight --include 'libero/*' --local-dir checkpoints
scripts/libero/run_eval.sh checkpoints/libero outputs/libero
```

Protocol: 4 suites x 10 tasks x 50 benchmark initial states (2,000 rollouts), standard step limits, 10 denoising steps. Details: [scripts/libero/README.md](scripts/libero/README.md).

### SIMPLE

[SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE) runs in its own environment; Z-sight is served over
HTTP and SIMPLE queries it through two small agents that send the camera history.

```bash
# 1. policy server (z-sight:model)
hf download Jay-Ye/Z-sight --include 'simple/*' --local-dir checkpoints
python -m z_sight.deploy.simple_http_server --checkpoint checkpoints/simple --embodiment simple_g1 \
    --image-size 360 640 --host 127.0.0.1 --port 22085

# 2. SIMPLE at commit 5d6c6a8 (installed following its own instructions), on the same machine
git -C <SIMPLE_ROOT> checkout 5d6c6a8208468f6aa16bcc73e216e79efffd43ae
hf download USC-PSI-Lab/SIMPLE robots_g1.zip --repo-type dataset \
    --revision 0e8f23cce8f2e96717aa60a0e26bed9d56223c2d --local-dir /tmp/simple_g1
unzip -o -q /tmp/simple_g1/robots_g1.zip -d <SIMPLE_ROOT>/data && echo 2 > <SIMPLE_ROOT>/data/.robots_g1.zip.version
hf download USC-PSI-Lab/SIMPLE-eval --repo-type dataset --revision 09c4f2defad841086d5b5b2447579e26608c696e \
    --local-dir <SIMPLE_ROOT>/data/evals/simple-eval
cp scripts/simple/z_sight.py scripts/simple/z_sight_decoupled_wbc.py <SIMPLE_ROOT>/src/simple/baselines/
scripts/simple/run_eval.sh <SIMPLE_ROOT> z_sight 22085
python scripts/simple/summarize.py <SIMPLE_ROOT>/results/z_sight
```

Protocol: the 12 teleoperation tasks, domain-randomization levels 0 / 1 / hard, 10 episodes each, 30 executed actions
per replan, Isaac rendering always on.

### Real Unitree G1

The released code covers the policy server; robot-side control is not included.

```bash
hf download Jay-Ye/Z-sight --include 'real_g1/*' --local-dir checkpoints
python scripts/serve.py --checkpoint checkpoints/real_g1 --embodiment real_g1 --image-size 480 640 --port 8000
```

The server speaks a msgpack websocket protocol (`src/z_sight/deploy/server.py`). A request carries the last three head
camera frames (one per second), the proprioceptive state and the instruction; the reply is a 30-step action chunk. On
connect the server sends the expected camera names, state and action keys with their dimensions.

## Train

```bash
# one GPU
python scripts/train.py <config>
# N GPUs on one machine
accelerate launch --multi_gpu --num_processes N scripts/train.py <config>
```

`<config>` is a file name in `configs/train/` (`pretrain`, `midtrain`, `robotwin`, `libero`, `simple`, `real_g1`). Any
field can be overridden on the command line, for example `--train.batch_size 8 --train.num_train_steps 1000`; run with
`--help` for the full list. Checkpoints go to `$ZSIGHT_CHECKPOINT_DIR` (default `checkpoints/`), logs to Weights &
Biases (set `WANDB_MODE=disabled` to turn it off). The batch size in a config is per GPU, so use the listed GPU count,
or scale `--train.batch_size` / `--train.gradient_accumulation_steps` to keep the global batch.

| Config | Initialized from | Data | Reference GPUs | Batch per GPU (global) | Steps |
|---|---|---|---|---|---|
| `pretrain` | Qwen3.5-2B | UniData human video, streamed | 32x H200 | 32 (1024) | 200k |
| `midtrain` | `pretrain` | UniData robot data + human replay, streamed | 32x H200 | 32 (1024) | 300k |
| `robotwin` | `midtrain`, 14-D action interface | RoboTwin 2.0 clean, 2,500 demonstrations | 8x H200 | 32 (256) | 100k |
| `libero` | `midtrain`, 7-D action interface | LIBERO, four suites | 8x H200 | 16 (128) | 80k |
| `simple` | `midtrain`, G1 action interface | SIMPLE, 17 tasks | 8x H200 | 16 x 2 accumulation (256) | 50k |
| `real_g1` | `midtrain`, G1 action interface | ten real G1 tasks | 8x H200 | 16 (128) | 20k |

With every parameter trainable, `real_g1` at batch 16 peaks at about 75 GB on one 80 GB GPU.

### Stage 1: pre-training

Reference: 32 H200 GPUs (4 nodes x 8), batch 32 per GPU. The command below is for one 8-GPU node.

```bash
huggingface-cli login            # the UniData repositories are gated: accept the terms on each dataset page first
accelerate launch --multi_gpu --num_processes 8 scripts/train.py pretrain --train.gradient_accumulation_steps 4
```

The data is streamed from the Hub; nothing has to be downloaded first.

### Stage 2: mid-training

Reference: 32 H200 GPUs (4 nodes x 8), batch 32 per GPU, as in Stage 1.

```bash
hf download Jay-Ye/Z-sight --include 'pretrain/*' --local-dir pretrained       # or use your own Stage-1 run
accelerate launch --multi_gpu --num_processes 8 scripts/train.py midtrain --train.gradient_accumulation_steps 4
```

`ZSIGHT_INIT_FROM` selects another Stage-1 checkpoint (a run directory or a step directory).

### Stage 3: post-training

Reference: one node with 8 H200 GPUs for every benchmark, at the batch sizes of the table above.

Post-training starts from the mid-trained checkpoint with the action projections re-initialized at the width of the
target robot. Create that warm start once; every post-training config uses it:

```bash
hf download Jay-Ye/Z-sight --include 'midtrain/*' --local-dir pretrained
python scripts/adapt_midtrain.py --source pretrained/midtrain --output pretrained/midtrain-adapted
```

Then prepare the data and train:

```bash
python scripts/prepare_sim_data.py --root data --benchmark libero robotwin     # RoboTwin needs about 250 GB
accelerate launch --multi_gpu --num_processes 8 scripts/train.py robotwin
accelerate launch --multi_gpu --num_processes 8 scripts/train.py libero

# real Unitree G1
hf download Jay-Ye/Z-Sight-data --repo-type dataset --local-dir data/Z-Sight-data
accelerate launch --multi_gpu --num_processes 8 scripts/train.py real_g1

# SIMPLE: download and convert the two public datasets first, see scripts/simple/DATA.md
accelerate launch --multi_gpu --num_processes 8 scripts/train.py simple
```

Evaluate your own run with the commands of the previous section, passing the step directory of the run
(`checkpoints/z_sight/<exp_name>-<timestamp>/<step>`) instead of the released checkpoint.

## Data

| Use | Source |
|---|---|
| Pre-training, mid-training | UniData: about 4,730 hours of human video and robot trajectories in one format. See [UNIDATA.md](UNIDATA.md) for the datasets, streaming and licenses, and the [UniData repository](https://github.com/Jay-Ye/UniData) for the code that converts the raw datasets |
| RoboTwin 2.0 | [`yuanty/robotwin2.0-fastwam`](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam), from which `prepare_sim_data.py` extracts the clean demonstrations |
| LIBERO | [`yuanty/LIBERO-fastwam`](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) |
| SIMPLE | [`USC-PSI-Lab/SIMPLE-decoupled-wbc-Teleop`](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-decoupled-wbc-Teleop) and [`USC-PSI-Lab/SIMPLE-decoupled-wbc-MP`](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-decoupled-wbc-MP), converted as described in [scripts/simple/DATA.md](scripts/simple/DATA.md) |
| Real Unitree G1 | [`Jay-Ye/Z-Sight-data`](https://huggingface.co/datasets/Jay-Ye/Z-Sight-data): ten household tasks, 557 episodes |

Normalization statistics for every dataset are checked into `assets/stats/`, and the fitted action tokenizer into
`assets/tokenizers/`.

## Acknowledgements

This code builds on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B), the
[FAST](https://huggingface.co/physical-intelligence/fast) action tokenizer, the data pipeline of
[Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T), [LeRobot](https://github.com/huggingface/lerobot), and the
benchmarks [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and
[SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE). The RoboTwin and LIBERO training sets are the
preprocessed releases of [Fast-WAM](https://huggingface.co/yuanty).

## Citation

```bibtex
@article{ye2026zsight,
  title  = {Z-sight: Unifying Vision-Language-Action and Latent World Modeling},
  author = {Ye, Junjie and Zhao, Yiqi and Xu, Muchen and Wang, Celina Shiyu and
            Dong, Hao and Ge, Ruohai and Xue, Rong and Kolligs, Benjamin J and
            Dutt, Aditya and Nagavalli, Sasanka and Samad, Nassim A. and
            Sukhatme, Gaurav S. and Deshmukh, Jyotirmoy V. and Wang, Yue and
            Guo, Yuliang},
  journal = {arXiv preprint arXiv:2611.24940},
  year   = {2026}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). The datasets are distributed under the
licenses of their original sources, listed in [UNIDATA.md](UNIDATA.md).
