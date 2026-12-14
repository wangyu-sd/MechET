#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
METEOR_PY=/root/miniconda3/envs/meteor/bin/python
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast:/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
mkdir -p /dev/shm/vllm_ipc
export TMPDIR=/dev/shm/vllm_ipc
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

BASE=/aaa/fionafyang/buddy1/whaleywang/models/Qwen3-8B
LORA=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_bilevel_triple_gate_8h20_20261201_01/round-000024
MODEL=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_bilevel_triple_gate_8h20_20261201_01/merged_r24_bf16
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_stage2c_triple_gate_r24_fig23_eval_20261202
URSA_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_benchmarks/r1r2_stock_rdkit2026_20261103_01/ursa_bbs_v1.guarded.stock.smi
BUY_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/stocks/buyables_publication.txt
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
mkdir -p "$OUT"

if [ ! -f "$MODEL/config.json" ]; then
  echo "[merge] Merging $LORA -> $MODEL ..."
  "$METEOR_PY" scripts/merge_qwen3_lora.py --base-model "$BASE" --lora-dir "$LORA" --out-dir "$MODEL"
fi

VLLM_ROOT=/dev/shm/vllm_rt
if [ ! -d "$VLLM_ROOT/route_vllm_clean_20261110_01" ]; then
  mkdir -p "$VLLM_ROOT"
  tar -xf "$VLLM_TAR" -C "$VLLM_ROOT"
fi
VLLM_DIR="$VLLM_ROOT/route_vllm_clean_20261110_01"
VLLM_PY="$VLLM_DIR/venv/bin/python"
export PATH="$VLLM_DIR/venv/bin:$PATH"
[ -d "$VLLM_DIR/cuda_compat" ] && export LD_LIBRARY_PATH="$VLLM_DIR/cuda_compat:${LD_LIBRARY_PATH:-}"
SITE_VLLM="$VLLM_DIR/venv/lib/python3.11/site-packages"
SITE_METEOR="/root/miniconda3/envs/meteor/lib/python3.11/site-packages"
for pkg in rdkit rdkit.libs; do
  [ -e "$SITE_METEOR/$pkg" ] && [ ! -e "$SITE_VLLM/$pkg" ] && ln -s "$SITE_METEOR/$pkg" "$SITE_VLLM/$pkg"
done

run_8gpu_eval() {
  local LABEL="$1"
  local TARGETS="$2"
  local STOCK="$3"
  local ROLLOUTS="$4"
  local ROUNDS="$5"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="$r" "$VLLM_PY" -u scripts/retroe_v3_compact_harness_8h20.py \
      --backend vllm \
      --model-path "$MODEL" --label "$LABEL" \
      --targets-path "$TARGETS" --stock-path "$STOCK" --out-dir "$OUT" \
      --rollouts-per-target "$ROLLOUTS" --rounds "$ROUNDS" --early-stop-min-routes 10 \
      --rank "$r" --world-size 8 \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
}

# Fig 2: URSA-drugs-100 & URSA-expert-100 (B=32)
run_8gpu_eval ursa_drugs100_qwen3_8b_stage2c_r24_b32 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl "$URSA_STOCK" 32 4
run_8gpu_eval ursa_expert100_qwen3_8b_stage2c_r24_b32 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl "$URSA_STOCK" 32 4

# Fig 3 / Fig 5: CbyD-240 & SAR-40 (B=16)
run_8gpu_eval cbyd240_qwen3_8b_stage2c_r24_b16 /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/cbyd_stratified_240.jsonl "$BUY_STOCK" 16 2
run_8gpu_eval sar40_qwen3_8b_stage2c_r24_b16 /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/steerable_sar_40.jsonl "$URSA_STOCK" 16 2

# Wave 1: Qwen3-8B Self-Rule-Discovery on 100+ collected suspect training reactions (hot-reloads into live 8xH20!)
echo "[self-rule-discovery] Running Qwen3-8B Self-Rule-Discovery Wave 1..."
CUDA_VISIBLE_DEVICES=0 "$METEOR_PY" -u scripts/qwen3_self_discover_chemo_rules.py \
  --suspect-reactions-jsonl /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_bilevel_triple_gate_8h20_20261201_01/suspect_reactions.jsonl \
  --gold-train-jsonl /aaa/fionafyang/buddy1/whaleywang/MechET/data/retrochimera_hints_train_clean_20261130.jsonl \
  --rules-json /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/chemoselectivity_rules_v1.json \
  --model-path "$BASE" --max-fp-rate 0.02 --max-new-rules 6 \
  > "$OUT/self_rule_discovery_wave1.log" 2>&1 || true
