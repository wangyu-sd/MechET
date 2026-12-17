#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

PY=/root/miniconda3/envs/meteor/bin/python
RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/fig5_passk_and_retrochimera_20261217
mkdir -p "$OUT"

echo "=== STEP 1: RetroChimera Specialist Baseline on heldout_frontier_test.jsonl (n=1,228) ==="
RC_PIDS=()
cleanup_rc() {
  for p in "${RC_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
}
trap cleanup_rc EXIT

for s in 0 1 2 3; do
  PORT=$((8999 + s))
  CUDA_VISIBLE_DEVICES="$s" "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port "$PORT" --device cuda --top-k 10 > "$OUT/rc_server_${s}.log" 2>&1 &
  RC_PIDS+=($!)
done

for s in 0 1 2 3; do
  PORT=$((8999 + s))
  OK=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "[wrapper] RetroChimera server #$s (port $PORT) READY after $((i*2))s"
      OK=1
      break
    fi
    sleep 2
  done
  [ "$OK" = "1" ] || { echo "[wrapper] RetroChimera server #$s failed"; cat "$OUT/rc_server_${s}.log"; exit 1; }
done

"$PY" -u scripts/eval_fig5_passk_and_retrochimera_4gpu.py --mode retrochimera --ports 8999,9000,9001,9002

echo "=== Stopping RetroChimera servers to free GPUs ==="
cleanup_rc
RC_PIDS=()
sleep 5

echo "=== STEP 2: 4-GPU DDP Pass@1/2/4/8 Test-Time Compute Scaling (n=1,228) ==="
/root/miniconda3/envs/meteor/bin/torchrun --nproc_per_node=4 --master_port=29625 \
  scripts/eval_fig5_passk_and_retrochimera_4gpu.py --mode passk
