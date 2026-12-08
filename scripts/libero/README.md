# LIBERO evaluation

The policy runs in `scripts/serve.py` (model environment); the simulator runs in a separate environment with NumPy 1.x
and queries it over a websocket. Inside the `z-sight:libero` image one command runs the paper protocol:

```bash
scripts/libero/run_eval.sh <CHECKPOINT_DIR> <OUTPUT_DIR>
```

The rest of this page describes what it does.

## Environment

- LIBERO at commit `8f1084e3132a39270c3a13ebe37270a43ece2a01`, installed from a clean git checkout (the evaluator
  reads the commit and refuses a modified tree), with the packages of `docker/requirements-libero.txt`
  (MuJoCo 3.3.2, robosuite 1.4.0). The `libero` target of `docker/Dockerfile` builds this in `/opt/venv-libero`.
- LIBERO must find its assets through `$LIBERO_CONFIG_PATH/config.yaml`.
- Rendering uses NVIDIA EGL. Start the container with `--gpus ... -e NVIDIA_DRIVER_CAPABILITIES=all` and make sure
  `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` exists in it (mount the host's file otherwise). Each task records the
  OpenGL vendor and renderer before its first episode; a software renderer is rejected.
  `--egl-device-id` and `--egl-vendor-library-file` select another device or JSON path.

## Protocol

A manifest binds one checkpoint (by the SHA256 of `model.safetensors`) to one protocol and a fixed set of rollouts.

Every manifest covers all 10 tasks of the 4 suites (`spatial`, `object`, `goal`, `10`), with the 50 benchmark initial
states of each task (2,000 rollouts) and environment seed 7 + episode index. Step limits 220 / 280 / 300 / 520 (Spatial / Object / Goal / Long), 10 wait steps before the first
action, 512x512 cameras, 10 denoising steps, `reduce-overhead` compilation. The number of actions executed per replan
is `--exec-horizon`, optionally overridden per suite. The paper uses Spatial 8, Object 13, Goal 11, Long 12:

```bash
python scripts/libero/manage.py manifest --checkpoint-sha256 <SHA256> \
    --exec-horizon 8 --exec-horizon-by-suite object=13 goal=11 10=12 --output <OUTPUT_DIR>/manifest.json
```

## Running

```bash
python scripts/serve.py --checkpoint <CHECKPOINT_DIR> --compile-mode reduce-overhead --num-steps 10 \
    --image-size 512 --port 8000

python scripts/libero/manage.py run --manifest <OUTPUT_DIR>/manifest.json --output-dir <OUTPUT_DIR>/shard0 \
    --shard-index 0 --shard-count 2 --host 127.0.0.1 --port 8000 --sim-python /opt/venv-libero/bin/python

python scripts/libero/manage.py aggregate --manifest <OUTPUT_DIR>/manifest.json --results-dir <OUTPUT_DIR> \
    --output <OUTPUT_DIR>/report.json --require-complete
```

- The server hashes the checkpoint files when it starts and reports them; the evaluator compares them with the
  manifest. It also requires that every model tensor was loaded (unused `vision_ema.*` teacher tensors in the
  checkpoint are the only accepted extras).
- Shards are disjoint sets of tasks with balanced step budgets. Run each shard index once, on one or several machines,
  with the same manifest and code. `--dry-run` prints the per-task commands. A task is limited to four hours by default
  (`--task-timeout-seconds`).
- Rerun the same command after an interruption: finished rollouts, successes and failures alike, are skipped and
  interrupted ones are rerun. Infrastructure errors are recorded separately and stop that task; after fixing the
  cause, add `--retry-errors`. A failed rollout is a failure and is never retried.
- `evaluate.py --suite S --task N --max-new-episodes 1 ...` runs a single rollout of one task as a quick check.
- `aggregate` writes per-task and per-suite counts. The overall success rate is reported only when every rollout of
  the manifest has an outcome; `--require-complete` exits with status 2 otherwise. Results from different
  checkpoints, protocols or manifests cannot be mixed, and duplicates are errors.

## Reproducibility

Every policy request carries an inference seed derived from suite, task, episode, environment seed and replan index,
so results do not depend on request order or on the number of shards. Results are reproducible on a fixed software and
hardware stack; compiled inference is not bitwise identical to eager inference or across GPU models. A manifest
created with `--compile-mode off` is labelled diagnostic and is rejected by `aggregate --require-complete`. The
manifest stores the hashes of the evaluator sources: after editing them, create a new manifest and do not merge old and
new results.
