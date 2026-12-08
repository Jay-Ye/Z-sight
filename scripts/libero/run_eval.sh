#!/usr/bin/env bash
# One-command LIBERO evaluation (run inside the `z-sight:libero` image).
#
#   scripts/libero/run_eval.sh <CHECKPOINT_DIR> <OUTPUT_DIR>
#
# Paper protocol: 4 suites x 10 tasks x 50 benchmark initial states (2000 rollouts), standard step limits
# 220/280/300/520, 10 denoising steps, executed actions per replan: Spatial 8, Object 13, Goal 11, Long 12.
# Rerun the same command to resume; finished rollouts are never repeated.
#
# Options (environment): SHARDS=2 (parallel simulator workers)  PORT=8000  GPU=0  EGL_DEVICE=0
#                        EXEC="spatial=8 object=13 goal=11 10=12"
set -uo pipefail
CKPT=${1:?usage: run_eval.sh <CHECKPOINT_DIR> <OUTPUT_DIR>}
OUT=${2:?missing <OUTPUT_DIR>}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
SHARDS=${SHARDS:-2}; PORT=${PORT:-8000}; GPU=${GPU:-0}; EGL_DEVICE=${EGL_DEVICE:-0}
EXEC=${EXEC:-"spatial=8 object=13 goal=11 10=12"}
MODEL_PY=${MODEL_PYTHON:-/opt/venv/bin/python}; SIM_PY=${LIBERO_PYTHON:-/opt/venv-libero/bin/python}
EGL_JSON=${EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
mkdir -p "$OUT"
SHA=$(sha256sum "$CKPT/model.safetensors" | cut -d' ' -f1)

cd "$REPO"
[ -f "$OUT/manifest.json" ] || "$SIM_PY" "$HERE/manage.py" manifest --checkpoint-sha256 "$SHA" \
    --exec-horizon 8 --exec-horizon-by-suite $EXEC --output "$OUT/manifest.json"

CUDA_VISIBLE_DEVICES=$GPU "$MODEL_PY" -u scripts/serve.py --checkpoint "$CKPT" --compile-mode reduce-overhead \
    --num-steps 10 --image-size 512 --host 127.0.0.1 --port "$PORT" > "$OUT/policy_server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
echo "waiting for the policy server (first start compiles the model; this takes several minutes)"
until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "policy server exited; see $OUT/policy_server.log" >&2; exit 1; }
  sleep 10
done

pids=()
for i in $(seq 0 $((SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$SIM_PY" "$HERE/manage.py" run \
      --manifest "$OUT/manifest.json" --output-dir "$OUT/shard$i" --shard-index "$i" --shard-count "$SHARDS" \
      --host 127.0.0.1 --port "$PORT" --sim-python "$SIM_PY" --egl-device-id "$EGL_DEVICE" \
      --egl-vendor-library-file "$EGL_JSON" > "$OUT/shard$i.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || echo "a simulator shard stopped early; see $OUT/shard*.log" >&2; done
"$SIM_PY" "$HERE/manage.py" aggregate --manifest "$OUT/manifest.json" --results-dir "$OUT" \
    --output "$OUT/report.json" --require-complete
