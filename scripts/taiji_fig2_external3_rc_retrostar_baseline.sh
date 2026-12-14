#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast:/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

MODEL=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2e_ecritic_v2_8h20_20261204_01/merged_r64_bf16
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig2_external3_rc_retrostar_baseline_20261207
N5_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/stocks/n5_publication.txt
BUY_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/stocks/buyables_publication.txt
PY=/root/miniconda3/envs/meteor/bin/python
RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
mkdir -p "$OUT"

# Auto-detect A100 GPU count (expected 2xA100) and start 1 RetroChimera HTTP server per GPU
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
[ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ] && NUM_GPUS=1
echo "[wrapper] Pure RetroChimera+Retro* External-3 Baseline on ${NUM_GPUS}xA100"

RC_PIDS=()
for s in $(seq 0 $((NUM_GPUS - 1))); do
  PORT=$((8999 + s))
  CUDA_VISIBLE_DEVICES="$s" "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port "$PORT" --device cuda --top-k 25 > "$OUT/retrochimera_server_${s}.log" 2>&1 &
  RC_PIDS+=($!)
done
trap 'for p in "${RC_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT

for s in $(seq 0 $((NUM_GPUS - 1))); do
  PORT=$((8999 + s))
  RC_OK=0
  for i in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "[wrapper] RetroChimera HTTP server #$s (port $PORT) READY after $((i*2))s"
      RC_OK=1
      break
    fi
    if ! kill -0 "${RC_PIDS[$s]}" 2>/dev/null; then
      cat "$OUT/retrochimera_server_${s}.log" || true
      exit 1
    fi
    sleep 2
  done
  [ "$RC_OK" = "1" ] || exit 1
done

run_baseline() {
  local LABEL="$1"
  local TARGETS="$2"
  local STOCK="$3"
  local MAX_EXP="$4"
  if [ -f "$OUT/$LABEL/summary.json" ]; then
    echo "[wrapper] SKIP $LABEL (summary.json already exists)"
    return 0
  fi
  rm -rf "$OUT/$LABEL/sync"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    RC_PORT=$((8999 + (r % NUM_GPUS)))
    "$PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MODEL" \
      --label "$LABEL" \
      --targets-path "$TARGETS" \
      --stock-path "$STOCK" \
      --out-dir "$OUT" \
      --macro-server-url "http://127.0.0.1:${RC_PORT}" \
      --macro-top-k 25 \
      --max-expansions "$MAX_EXP" \
      --k-llm-candidates 0 \
      --llm-expansions 0 \
      --max-routes-out 32 \
      --disable-ecritic \
      --rank "$r" --world-size 8 \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
}

# Matched Pure RetroChimera + Retro* Baseline across all 3 External Benchmarks (500 targets total!)
run_baseline pure_rc_retrostar_paroutes_n5_100 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/paroutes_derived_n5_100/targets.jsonl "$N5_STOCK" 160
run_baseline pure_rc_retrostar_retrocast_mkt_cnv160 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/retrocast_mkt_cnv160/targets.jsonl "$BUY_STOCK" 160
run_baseline pure_rc_retrostar_cbyd240 /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/cbyd_stratified_240.jsonl "$BUY_STOCK" 140
