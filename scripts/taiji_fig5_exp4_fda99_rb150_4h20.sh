#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast:/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

MODEL=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2e_ecritic_v2_8h20_20261204_01/merged_r64_bf16
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/fig5_exp4_andor_fda99_rb150_20261217
STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retrobench_litefold_20261216/stocks/paroutes-archive-leaves.smi
FDA99=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/fig5_exp4_fda99_targets.jsonl
RB150=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retrobench_litefold_20261216/retrobench_test150_targets.jsonl
PY=/root/miniconda3/envs/meteor/bin/python
RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
mkdir -p "$OUT"

RC_PIDS=()
cleanup() { for p in "${RC_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

for s in 0 1 2 3; do
  PORT=$((8999 + s))
  CUDA_VISIBLE_DEVICES="$s" "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port "$PORT" --device cuda --top-k 25 > "$OUT/rc_server_${s}.log" 2>&1 &
  RC_PIDS+=($!)
done

for s in 0 1 2 3; do
  PORT=$((8999 + s))
  OK=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "[wrapper] RetroChimera server #$s READY"
      OK=1; break
    fi
    sleep 2
  done
  [ "$OK" = "1" ] || exit 1
done

run_pure_rc() {
  local LABEL="$1"
  local TARGETS="$2"
  local MAX_EXP="$3"
  [ -f "$OUT/$LABEL/summary.json" ] && { echo "[SKIP] $LABEL"; return 0; }
  rm -rf "$OUT/$LABEL/sync"; mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    RC_PORT=$((8999 + (r % 4)))
    "$PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MODEL" --label "$LABEL" --targets-path "$TARGETS" --stock-path "$STOCK" \
      --out-dir "$OUT" --macro-server-url "http://127.0.0.1:${RC_PORT}" --macro-top-k 25 \
      --max-expansions "$MAX_EXP" --k-llm-candidates 0 --llm-expansions 0 --max-routes-out 16 \
      --disable-ecritic --rank "$r" --world-size 8 >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; done
}

run_retroe() {
  local LABEL="$1"
  local TARGETS="$2"
  local MAX_EXP="$3"
  [ -f "$OUT/$LABEL/summary.json" ] && { echo "[SKIP] $LABEL"; return 0; }
  rm -rf "$OUT/$LABEL/sync"; mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3; do
    RC_PORT=$((8999 + r))
    CUDA_VISIBLE_DEVICES="$r" "$PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MODEL" --label "$LABEL" --targets-path "$TARGETS" --stock-path "$STOCK" \
      --out-dir "$OUT" --macro-server-url "http://127.0.0.1:${RC_PORT}" --macro-top-k 25 \
      --max-expansions "$MAX_EXP" --k-llm-candidates 4 --llm-expansions 16 --max-routes-out 16 \
      --rank "$r" --world-size 4 >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; done
}

echo "=== 1/3: Pure RetroChimera+Retro* on RetroBench test150 ==="
run_pure_rc pure_rc_retrostar_rb150 "$RB150" 140
echo "=== 2/3: Pure RetroChimera+Retro* on FDA-99 ==="
run_pure_rc pure_rc_retrostar_fda99 "$FDA99" 140
echo "=== 3/3: Retro-E-Plan Neuro-Symbolic AND-OR on FDA-99 ==="
run_retroe retroe_plan_fda99 "$FDA99" 140
echo "=== ALL EXP4 DONE ==="
