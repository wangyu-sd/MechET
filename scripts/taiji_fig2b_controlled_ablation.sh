#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast:/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

MODEL=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2d_v2_sft5_8h20_20261202_02/merged_r32_bf16
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206
URSA_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_benchmarks/r1r2_stock_rdkit2026_20261103_01/ursa_bbs_v1.guarded.stock.smi
PY=/root/miniconda3/envs/meteor/bin/python
mkdir -p "$OUT"

RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
CUDA_VISIBLE_DEVICES=0 "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port 8999 --device cuda --top-k 25 > "$OUT/retrochimera_server.log" 2>&1 &
RC_PID=$!
trap 'kill $RC_PID 2>/dev/null || true' EXIT
RC_OK=0
for i in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8999/health >/dev/null 2>&1; then
    echo "[wrapper] RetroChimera HTTP server READY (top_k=25) after $((i*2))s"
    RC_OK=1
    break
  fi
  if ! kill -0 "$RC_PID" 2>/dev/null; then
    cat "$OUT/retrochimera_server.log" || true
    exit 1
  fi
  sleep 2
done
[ "$RC_OK" = "1" ] || exit 1

run_ablation() {
  local LABEL="$1"
  local TARGETS="$2"
  local EXTRA_FLAG="$3"
  if [ -f "$OUT/$LABEL/summary.json" ]; then
    echo "[wrapper] SKIP $LABEL (summary.json already exists)"
    return 0
  fi
  rm -rf "$OUT/$LABEL/sync"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    "$PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MODEL" \
      --label "$LABEL" \
      --targets-path "$TARGETS" \
      --stock-path "$URSA_STOCK" \
      --out-dir "$OUT" \
      --macro-server-url http://127.0.0.1:8999 \
      --macro-top-k 25 \
      --max-expansions 160 \
      --k-llm-candidates 0 \
      --llm-expansions 0 \
      --max-routes-out 32 \
      --rank "$r" --world-size 8 \
      $EXTRA_FLAG \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
}

# 1. Pure RetroChimera + Retro* (NO E-Critic, NO Qwen3-8B, NO CRN-JEPA)
run_ablation pure_rc_retrostar_ursa_drugs100 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl "--disable-ecritic"
run_ablation pure_rc_retrostar_ursa_expert100 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl "--disable-ecritic"

# 2. RetroChimera + Retro* + E-Critic v2 (58-Rule + 7-Node Theory Graph, NO Qwen3-8B)
run_ablation rc_plus_ecritic_v2_ursa_drugs100 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl ""
run_ablation rc_plus_ecritic_v2_ursa_expert100 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl ""
