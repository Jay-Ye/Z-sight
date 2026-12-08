# RoboTwin 2.0 evaluation

Z-sight is evaluated on the official [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) simulator. The policy
runs in `scripts/serve.py` (model environment) and the simulator in its own environment; they talk over a websocket.

For the paper protocol two commands are enough, inside the `z-sight:robotwin` image:

```bash
scripts/robotwin/setup_robotwin.sh <ROOT>                              # once
scripts/robotwin/run_eval.sh <CHECKPOINT_DIR> <ROOT> <OUTPUT_DIR>
```

The rest of this page describes what they do.

## Simulator tree

`setup_robotwin.sh <ROOT>` creates `<ROOT>/RoboTwin`:

1. RoboTwin at tag `release`, commit `bf44be51cf5717a5595ce59447f2cf5263d2aa95`. This commit is on the `release` tag,
   not on `main`. The sources are used as they are; the evaluation loop lives in `evaluate.py` / `runtime.py`.
2. [CuRobo](https://github.com/NVlabs/curobo) v0.7.8 (commit `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`) checked out
   in `envs/curobo`.
3. The official assets: Hugging Face dataset `TianxingChen/RoboTwin2.0`, extracted to `RoboTwin/assets`, followed by
   the upstream `script/update_embodiment_config_path.py`. `embodiments.zip` and `background_texture.zip` are taken
   at revision `981c92aa34d8f94d4cff47e0d5bc2f7d4e0af042`; `objects.zip` is taken at revision
   `d84c2ed51c0185268845160907d3ec70348b2ffb`, the version used for the paper evaluation (later revisions remove one
   clutter object, which changes the randomized scenes).

   | Archive | Bytes | SHA256 |
   |---|---:|---|
   | embodiments.zip | 219859313 | 6b87d7d55e106d8ff25917e0538eb1e177fc549280e8a742a8cec3cb9f953fc6 |
   | objects.zip | 3737102394 | 85e5bfc3ddc438f7afddb88fbac9227dec7f42275a4f4d8d4613942c38eb89b2 |
   | background_texture.zip | 10970687027 | 54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070 |

## Runtime

The `robotwin` target of `docker/Dockerfile` builds the simulator environment in `/opt/venv-robotwin`
(`docker/requirements-robotwin.txt`: Sapien 3.0.0b1, MPLib 0.2.1, NumPy 1.26, CuRobo 0.7.8) next to the model
environment. Pointcloud observations are disabled, so PyTorch3D is not needed.

- Start the container with `--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all` and enough shared memory. If the NVIDIA
  Vulkan / EGL JSON files are missing in the container, mount the host's
  `/usr/share/vulkan/icd.d/nvidia_icd.json` and `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` at the same paths and
  set `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`.
- `patch_runtime.py` applies RoboTwin's upstream MPLib / URDF-loader patches. With `--oidn-lib-dir` it also replaces
  the Open Image Denoise libraries bundled with Sapien 3.0.0b1 (OIDN 2.0.1) by
  [OIDN 2.3.3](https://github.com/RenderKit/oidn/releases/tag/v2.3.3): the bundled version cannot denoise on
  RTX 50-series GPUs and silently returns noisy images. The Docker build does this.
- CuRobo is compiled for the GPU architectures in `TORCH_CUDA_ARCH_LIST` (`8.6;8.9;9.0+PTX` in the Dockerfile).
  Extend the list for other GPUs.
- `smoke.py --robotwin-root <ROOT>/RoboTwin --output smoke.json` resets one task, renders and steps it, without a
  policy. Use it to check a new machine.

## Evaluation

`run_eval.sh` starts the policy server and runs every cell (task x condition):

```bash
python scripts/serve.py --checkpoint <CHECKPOINT_DIR> --embodiment robotwin_fastwam \
    --compile-mode reduce-overhead --num-steps 10 --image-size 480 640 --host 127.0.0.1 --port 8300

/opt/venv-robotwin/bin/python -u scripts/robotwin/evaluate.py --robotwin-root <ROOT>/RoboTwin \
    --task <task> --condition <demo_clean|demo_randomized> --host 127.0.0.1 --port 8300 \
    --checkpoint-sha256 <sha256 of model.safetensors> \
    --exec-horizon 25 --render history_only --episodes 20 --output-dir <OUTPUT_DIR>/<task>_<condition>
```

`evaluate.py` follows the official evaluation loop of RoboTwin's `script/eval_policy.py`:

- Scene seeds start at 4,300,000 (`100000 * (1 + seed)`, seed 42) and are tried in order.
- On every seed the scripted expert runs first (`setup_demo(is_test=True)`, `play_once()`). A seed is skipped when
  the scene is unstable, the expert raises, or the expert does not solve the task (`plan_success` and
  `check_success()`).
- On an accepted seed the scene is set up again, an unseen instruction is drawn and the policy is rolled out up to
  the official step limit. This repeats until `--episodes` seeds have been evaluated.

Protocol of the paper:

- The 50 tasks of `tasks.txt` x 2 conditions, 20 episodes per cell.
- 14-D absolute joint actions (left arm 6 + gripper, right arm 6 + gripper); 25 actions executed per replan.
- 10 denoising steps, `reduce-overhead` compilation.
- Head and wrist cameras render at 480x640 (`Large_D435`), the resolution of the training data; the task configs
  default to 240x320. The policy receives the frame history it was trained with (two frames for the released
  checkpoint); the history length and stride are read from the server.

Seeding and resume:

- The simulator is seeded per scene: NumPy and torch by `setup_demo`, and Python's `random` (which fills in the
  instruction and which the official loop leaves unseeded) with the scene seed.
- Every policy request carries an inference seed derived from task, condition, scene seed and replan index, so results
  do not depend on how many workers share a server. Results are reproducible on a fixed software and hardware stack,
  not bitwise across GPU models.
- RoboTwin's stability check can reject a scene on one machine and accept it on another, so the evaluated seeds can
  differ slightly between machines, as with the official loop.
- Each cell writes `episodes.jsonl`: a protocol header, then one row per evaluated episode or skipped seed. Rerunning
  the same command resumes after the last recorded seed. An output directory belongs to one checkpoint and one
  protocol; a different setting needs a new directory.

Results:

```bash
python scripts/robotwin/tally.py <OUTPUT_DIR> --episodes 20
```

prints successes per task and the totals per condition.

`z_sight_policy/` is the policy client. It can also be linked into RoboTwin's `policy/` directory for the upstream
evaluation loop, but that loop does not pass scene seeds to the policy, so it is only suited to unseeded checks
(`seeded_inference: false` in `deploy_policy.yml`).
