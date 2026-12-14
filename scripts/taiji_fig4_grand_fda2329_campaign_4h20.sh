#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast:/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p /dev/shm/vllm_ipc
export TMPDIR=/dev/shm/vllm_ipc
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

BASE=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v4_8h20_20261129_01/merged_best_bf16
LORA=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2g_autoreward_v4_4h20_20261207_01/round-000064
MERGED=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2g_autoreward_v4_4h20_20261207_01/merged_r64_bf16
JEPA_CKPT=/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/outputs/auto_research/pr18/full_corpus_pretrain_v1/train_full_8a100_v2/latest.pt
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig4_grand_campaign_20261214
CORPUS_DIR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/fig4_grand_corpora_20261214
URSA_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_benchmarks/r1r2_stock_rdkit2026_20261103_01/ursa_bbs_v1.guarded.stock.smi
GREEN_STOCK="$CORPUS_DIR/green_waste_stock.txt"
FDA_TARGETS="$CORPUS_DIR/fda_2329_targets.jsonl"
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
PY=/root/miniconda3/envs/meteor/bin/python
RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
mkdir -p "$OUT"

# Step 1: Merge Stage-2g round-000064 LoRA into bf16 (if not already merged)
if [ ! -f "$MERGED/config.json" ]; then
  echo "[grand-campaign] Merging Stage-2g round-000064 LoRA -> $MERGED ..."
  "$PY" -u -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained('$BASE', torch_dtype=torch.bfloat16, device_map='cpu', local_files_only=True)
model = PeftModel.from_pretrained(base, '$LORA', local_files_only=True)
merged = model.merge_and_unload()
merged.save_pretrained('$MERGED', safe_serialization=True)
tok = AutoTokenizer.from_pretrained('$BASE', local_files_only=True)
tok.save_pretrained('$MERGED')
print('Merged cleanly to $MERGED')
"
fi

# Step 2: Launch 2 sharded RetroChimera HTTP servers on 4xH20 (GPU 0 & GPU 2)
RC_PIDS=()
for s in 0 1; do
  GPU_ID=$((s * 2))
  PORT=$((8999 + s))
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port "$PORT" --device cuda --top-k 25 > "$OUT/retrochimera_server_${s}.log" 2>&1 &
  RC_PIDS+=($!)
done
trap 'for p in "${RC_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT
for s in 0 1; do
  PORT=$((8999 + s))
  for i in $(seq 1 240); do
    curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
    sleep 2
  done
  echo "[grand-campaign] RetroChimera server #$s READY on port $PORT"
done

# Step 3: Unpack clean vLLM runtime onto /dev/shm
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
for pkg in rdkit rdkit.libs torch_geometric omegaconf antlr4 hydra more_itertools; do
  [ -e "$SITE_METEOR/$pkg" ] && [ ! -e "$SITE_VLLM/$pkg" ] && ln -s "$SITE_METEOR/$pkg" "$SITE_VLLM/$pkg"
done

run_retroe_4gpu() {
  local LABEL="$1"
  local TARGETS="$2"
  local STOCK="$3"
  local MAX_EXP="${4:-48}"
  if [ -f "$OUT/$LABEL/summary.json" ]; then
    echo "[grand-campaign] SKIP $LABEL (summary.json exists)"
    return 0
  fi
  echo "[grand-campaign] START Retro-E-Plan $LABEL (targets=$TARGETS, stock=$STOCK, max_exp=$MAX_EXP)"
  rm -rf "$OUT/$LABEL/sync"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3; do
    mkdir -p "$OUT/.cache_rank_${r}"
    RC_PORT=$((8999 + (r / 2)))
    CUDA_VISIBLE_DEVICES="$r" \
      VLLM_CACHE_ROOT="$OUT/.cache_rank_${r}/vllm" \
      TORCHINDUCTOR_CACHE_DIR="$OUT/.cache_rank_${r}/inductor" \
      TRITON_CACHE_DIR="$OUT/.cache_rank_${r}/triton" \
      "$VLLM_PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MERGED" \
      --label "$LABEL" \
      --targets-path "$TARGETS" \
      --stock-path "$STOCK" \
      --out-dir "$OUT" \
      --jepa-checkpoint "$JEPA_CKPT" \
      --macro-server-url "http://127.0.0.1:${RC_PORT}" \
      --macro-top-k 25 \
      --max-expansions "$MAX_EXP" \
      --k-llm-candidates 2 \
      --llm-expansions 3 \
      --max-cot-per-step 10 \
      --max-tokens 280 \
      --max-routes-out 12 \
      --gpu-mem-util 0.55 \
      --exclude-root-from-stock \
      --rank "$r" --world-size 4 \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  echo "[grand-campaign] DONE Retro-E-Plan $LABEL"
}

run_rc_baseline_8worker() {
  local LABEL="$1"
  local TARGETS="$2"
  local STOCK="$3"
  local MAX_EXP="${4:-48}"
  if [ -f "$OUT/$LABEL/summary.json" ]; then
    echo "[grand-campaign] SKIP $LABEL (summary.json exists)"
    return 0
  fi
  echo "[grand-campaign] START Pure RetroChimera+Retro* Baseline $LABEL"
  rm -rf "$OUT/$LABEL/sync"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    RC_PORT=$((8999 + (r % 2)))
    "$PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MERGED" \
      --label "$LABEL" \
      --targets-path "$TARGETS" \
      --stock-path "$STOCK" \
      --out-dir "$OUT" \
      --macro-server-url "http://127.0.0.1:${RC_PORT}" \
      --macro-top-k 25 \
      --max-expansions "$MAX_EXP" \
      --k-llm-candidates 0 \
      --llm-expansions 0 \
      --max-routes-out 12 \
      --disable-ecritic \
      --exclude-root-from-stock \
      --rank "$r" --world-size 8 \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  echo "[grand-campaign] DONE Pure RetroChimera+Retro* Baseline $LABEL"
}

# ==============================================================================
# PHASE A: Full 2,329 FDA Approved Small-Molecule Drugs (stock \ {target})
# ==============================================================================
run_rc_baseline_8worker fda2329_pure_rc_retrostar "$FDA_TARGETS" "$URSA_STOCK" 48
run_retroe_4gpu fda2329_retroe_stage2g "$FDA_TARGETS" "$URSA_STOCK" 48

# ==============================================================================
# PHASE B: Supply-Chain Top-50 Hub-Deletion Shock Rerouting
# ==============================================================================
HUB_DIR="$OUT/supply_chain_hub_shock"
"$PY" -u scripts/build_hub_shock_targets.py \
  --groups-dir "$OUT/fda2329_retroe_stage2g/groups" \
  --targets-jsonl "$FDA_TARGETS" \
  --stock-path "$URSA_STOCK" \
  --out-dir "$HUB_DIR" \
  --top-k 50

SHOCK_STOCK="$HUB_DIR/stock_minus_top50_hubs.smi"
SHOCK_TARGETS="$HUB_DIR/fda_top50_hub_affected_targets.jsonl"
if [ -s "$SHOCK_TARGETS" ]; then
  run_rc_baseline_8worker fda_hub50_shock_pure_rc "$SHOCK_TARGETS" "$SHOCK_STOCK" 48
  run_retroe_4gpu fda_hub50_shock_retroe_stage2g "$SHOCK_TARGETS" "$SHOCK_STOCK" 48
fi

# ==============================================================================
# PHASE C: Waste-to-Drugs Green Stock Retrosynthesis (all 2,329 FDA Drugs)
# ==============================================================================
if [ -s "$GREEN_STOCK" ]; then
  run_rc_baseline_8worker fda2329_green_waste_pure_rc "$FDA_TARGETS" "$GREEN_STOCK" 48
  run_retroe_4gpu fda2329_green_waste_retroe_stage2g "$FDA_TARGETS" "$GREEN_STOCK" 48
fi

# ==============================================================================
# PHASE D (Auto-Chained): Clinical Phase II/III & Complex Natural Products
# ==============================================================================
CLIN_TARGETS="$CORPUS_DIR/clinical_p2_p3_targets.jsonl"
NP_TARGETS="$CORPUS_DIR/natural_products_targets.jsonl"

if [ -s "$CLIN_TARGETS" ]; then
  run_rc_baseline_8worker clinical_p2p3_pure_rc "$CLIN_TARGETS" "$URSA_STOCK" 40
  run_retroe_4gpu clinical_p2p3_retroe_stage2g "$CLIN_TARGETS" "$URSA_STOCK" 40
fi

if [ -s "$NP_TARGETS" ]; then
  run_rc_baseline_8worker natprod_pure_rc "$NP_TARGETS" "$URSA_STOCK" 40
  run_retroe_4gpu natprod_retroe_stage2g "$NP_TARGETS" "$URSA_STOCK" 40
fi

echo "[grand-campaign] ALL PHASES COMPLETED CLEANLY!"
