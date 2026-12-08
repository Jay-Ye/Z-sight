#!/usr/bin/env bash
# One-command RoboTwin 2.0 evaluation (run inside the `z-sight:robotwin` image).
#
#   scripts/robotwin/run_eval.sh <CHECKPOINT_DIR> <ROBOTWIN_ROOT> <OUTPUT_DIR>
#
# <ROBOTWIN_ROOT> is the directory prepared by setup_robotwin.sh (contains RoboTwin/).
# Paper protocol: 50 tasks x {demo_clean, demo_randomized}, official evaluation loop with seed 42 and 20 episodes
# per cell, 25 executed actions per replan, 10 denoising steps. Rerun the same command to resume.
#
# Options (environment): EPISODES=20  EXEC_HORIZON=25  WORKERS=2  PORT=8300  GPU=0
#                        TASKS_FILE=scripts/robotwin/tasks.txt  CONDITIONS="demo_clean demo_randomized"
set -uo pipefail
CKPT=${1:?usage: run_eval.sh <CHECKPOINT_DIR> <ROBOTWIN_ROOT> <OUTPUT_DIR>}
ROOT=${2:?missing <ROBOTWIN_ROOT>}
OUT=${3:?missing <OUTPUT_DIR>}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
EPISODES=${EPISODES:-20}; EXEC_HORIZON=${EXEC_HORIZON:-25}; WORKERS=${WORKERS:-2}; PORT=${PORT:-8300}; GPU=${GPU:-0}
TASKS_FILE=${TASKS_FILE:-$HERE/tasks.txt}; CONDITIONS=${CONDITIONS:-"demo_clean demo_randomized"}
MODEL_PY=${MODEL_PYTHON:-/opt/venv/bin/python}; SIM_PY=${ROBOTWIN_PYTHON:-/opt/venv-robotwin/bin/python}
mkdir -p "$OUT"
SHA=$(sha256sum "$CKPT/model.safetensors" | cut -d' ' -f1)

cd "$REPO"
CUDA_VISIBLE_DEVICES=$GPU "$MODEL_PY" -u scripts/serve.py --checkpoint "$CKPT" --embodiment robotwin_fastwam \
    --compile-mode reduce-overhead --num-steps 10 --image-size 480 640 --host 127.0.0.1 --port "$PORT" \
    > "$OUT/policy_server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
echo "waiting for the policy server (first start compiles the model; this takes several minutes)"
until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "policy server exited; see $OUT/policy_server.log" >&2; exit 1; }
  sleep 10
done

run_cell() {
  local task=$1 cond=$2
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OIDN_NUM_THREADS=4 \
  OIDN_SET_AFFINITY=0 "$SIM_PY" -u "$HERE/evaluate.py" --robotwin-root "$ROOT/RoboTwin" \
      --task "$task" --condition "$cond" --host 127.0.0.1 --port "$PORT" --checkpoint-sha256 "$SHA" \
      --exec-horizon "$EXEC_HORIZON" --render history_only --episodes "$EPISODES" \
      --output-dir "$OUT/${task}_${cond}" >> "$OUT/${task}_${cond}.log" 2>&1 \
    || echo "cell ${task}_${cond} did not finish cleanly; see $OUT/${task}_${cond}.log" >&2
}
export -f run_cell; export HERE ROOT OUT PORT SHA EXEC_HORIZON EPISODES SIM_PY GPU
for task in $(cat "$TASKS_FILE"); do for cond in $CONDITIONS; do echo "$task $cond"; done; done \
  | xargs -P "$WORKERS" -L 1 bash -c 'run_cell "$0" "$1"'
"$SIM_PY" "$HERE/tally.py" "$OUT" --episodes "$EPISODES" --tasks-file "$TASKS_FILE"
