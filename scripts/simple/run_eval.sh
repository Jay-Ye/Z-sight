#!/usr/bin/env bash
# SIMPLE evaluation of a Z-sight checkpoint: every task x domain-randomization level, 10 episodes each.
#
#   1. serve the checkpoint (model environment, any GPU):
#        python -m z_sight.deploy.simple_http_server --checkpoint <CHECKPOINT_DIR> --embodiment simple_g1 \
#            --image-size 360 640 --host 127.0.0.1 --port 22085
#   2. run this script with the SIMPLE environment (see README, "SIMPLE"):
#        scripts/simple/run_eval.sh <SIMPLE_ROOT> <RESULT_TAG> [PORT]
#
# Paper protocol (the defaults): the 12 teleoperation tasks, levels 0 / 1 / hard, 10 episodes, one pass, Isaac
# rendering always on, the clip-aware agents of this directory (copied to <SIMPLE_ROOT>/src/simple/baselines/).
# SIMPLE commit 5d6c6a8 with robots_g1.zip of hub revision 0e8f23cc (see README); evaluation sets
# (USC-PSI-Lab/SIMPLE-eval, revision 09c4f2de) under <SIMPLE_ROOT>/data/evals/simple-eval/<task>/dr-level-<L>.
# Results: <SIMPLE_ROOT>/results/<RESULT_TAG>/<task>/dr-level-<L>/pass1/; rerun the same command to resume.
#
# Options: --tasks FILE  --levels "0 1 hard"  --passes 1  --episodes 10  --workers 2  --gpu 0  --no-video  --dry-run
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT=${1:?usage: run_eval.sh <SIMPLE_ROOT> <RESULT_TAG> [PORT] [options]}
MODEL_TAG=${2:?usage: run_eval.sh <SIMPLE_ROOT> <RESULT_TAG> [PORT] [options]}
shift 2
PORT=22085
case "${1:-}" in ''|--*) ;; *) PORT=$1; shift ;; esac
cd "$ROOT"
TASKS_FILE="$HERE/tasks_teleop.txt"
LEVELS="0 1 hard"
PASSES=1
EPISODES=10
WORKERS=2
GPU=${CUDA_VISIBLE_DEVICES:-0}
AGENT=z_sight
ISAAC_RENDER=${ISAAC_RENDER:-always}
VIDEO=1
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tasks) TASKS_FILE=$2; shift 2 ;;
    --levels) LEVELS=$2; shift 2 ;;
    --passes) PASSES=$2; shift 2 ;;
    --episodes) EPISODES=$2; shift 2 ;;
    --workers) WORKERS=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --no-video) VIDEO=0; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

RESULTS="$ROOT/results/$MODEL_TAG"
mkdir -p "$RESULTS"
LOG="$RESULTS/eval.log"
log() { echo "$(date +%m-%d\ %T) $*" | tee -a "$LOG"; }

curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null || curl -sf -m 5 "http://127.0.0.1:$PORT/healthz" >/dev/null \
  || { log "no policy server answering on port $PORT"; exit 1; }
log "model=$MODEL_TAG port=$PORT gpu=$GPU agent=$AGENT tasks=$TASKS_FILE levels=[$LEVELS] passes=$PASSES episodes=$EPISODES workers=$WORKERS"

VIDEO_FLAG=--save-video; [ "$VIDEO" = 1 ] || VIDEO_FLAG=--no-save-video

while read -r TASK; do
  [ -z "$TASK" ] && continue
  case "$TASK" in
    *Teleop*) CLI=eval-decoupled-wbc; POLICY=${AGENT}_decoupled_wbc; RENDER_FLAG="--isaac-render ${ISAAC_RENDER:-on-query}" ;;
    *)        CLI=eval;               POLICY=$AGENT;                 RENDER_FLAG="--isaac-render ${ISAAC_RENDER_MP:-always}" ;;
  esac
  DATA="data/evals/simple-eval/$TASK"
  [ -d "$DATA/dr-level-0/meta" ] || { log "SKIP $TASK: no eval set at $DATA"; continue; }
  for L in $LEVELS; do
    for P in $(seq 1 "$PASSES"); do
      OUT="$RESULTS/$TASK/dr-level-$L/pass$P"
      if [ -s "$OUT/result.json" ]; then
        log "done  $TASK L$L pass$P: $(python3 -c "import json;d=json.load(open('$OUT/result.json'));print(d['success'],'/',d['trials'])")"
        continue
      fi
      mkdir -p "$OUT"
      # several hosts may share this results dir (NAS): claim the cell with a lock, skip cells another host is running
      if ! ( set -o noclobber; echo "$(hostname) $(date -u +%FT%TZ)" > "$OUT/.running" ) 2>/dev/null; then
        if [ -n "$(find "$OUT/.running" -mmin -150 2>/dev/null)" ]; then log "skip  $TASK L$L pass$P: running on $(cat "$OUT/.running")"; continue; fi
        echo "$(hostname) $(date -u +%FT%TZ)" > "$OUT/.running"   # stale lock (>150 min): take over
      fi
      CMD=(.venv/bin/$CLI "simple/$TASK" "$POLICY" train --data-format lerobot --data-dir "$DATA/dr-level-$L"
           --host 127.0.0.1 --port "$PORT" --sim-mode mujoco_isaac --headless
           --num-episodes "$EPISODES" --episode-start 0 --num-workers "$WORKERS" --eval-dir "$OUT" $VIDEO_FLAG $RENDER_FLAG)
      log "run   $TASK L$L pass$P: ${CMD[*]}"
      [ "$DRY" = 1 ] && continue
      rm -f "$OUT/eval_stats.txt"
      t0=$(date +%s)
      # </dev/null: the eval CLI must not inherit the while-read loop's stdin (it swallowed the rest of the task list)
      CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl HEADLESS=1 PYTHONUNBUFFERED=1 "${CMD[@]}" > "$OUT/eval.log" 2>&1 < /dev/null
      rc=$?
      python3 - "$OUT" "$TASK" "$L" "$P" "$MODEL_TAG" "$rc" "$(( $(date +%s) - t0 ))" <<'PY'
import json, re, sys
out, task, level, p, model, rc, secs = sys.argv[1:]
eps = {}
try:
    for line in open(f"{out}/eval_stats.txt"):
        m = re.match(r"^(episode_\d+):\s*(True|False)", line.strip())
        if m:
            eps[m.group(1)] = m.group(2) == "True"
except FileNotFoundError:
    pass
res = {"model": model, "task": task, "level": int(level) if level.isdigit() else level, "pass": int(p), "trials": len(eps),
       "success": sum(eps.values()), "episodes": eps, "exit_code": int(rc), "seconds": int(secs)}
json.dump(res, open(f"{out}/result.json", "w"), indent=1)
print(f"{task} L{level} pass{p}: {res['success']}/{res['trials']} (rc={rc}, {secs}s)")
PY
      tail -1 "$OUT/result.json" >/dev/null
      log "$(python3 -c "import json;d=json.load(open('$OUT/result.json'));print('result', d['task'], 'L'+str(d['level']), 'pass'+str(d['pass']), d['success'],'/',d['trials'], 'rc', d['exit_code'], d['seconds'],'s')")"
      rm -f "$OUT/.running"
      if [ "$(python3 -c "import json;print(json.load(open('$OUT/result.json'))['trials'])")" = 0 ]; then
        log "  no episodes recorded; see $OUT/eval.log"
        rm -f "$OUT/result.json"   # retry on the next invocation
      fi
    done
  done
done < "$TASKS_FILE"
log "finished; summary: python3 $HERE/summarize.py $RESULTS"
