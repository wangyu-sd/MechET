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

MERGED=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2g_autoreward_v4_4h20_20261207_01/merged_r64_bf16
JEPA_CKPT=/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/outputs/auto_research/pr18/full_corpus_pretrain_v1/train_full_8a100_v2/latest.pt
RB_DIR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retrobench_litefold_20261216
STOCK="$RB_DIR/stocks/paroutes-archive-leaves.smi"
TEST150="$RB_DIR/retrobench_test150_targets.jsonl"
HELDOUT300="$RB_DIR/retrobench_heldout300_targets.jsonl"
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/retrobench_litefold_20261216_full
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
mkdir -p "$OUT"

# Step 1: Launch 2 sharded RetroChimera HTTP servers on 4xH20 (GPU 0 & GPU 2)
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
  echo "[retrobench-eval] RetroChimera server #$s READY on port $PORT"
done

# Step 2: Unpack clean vLLM runtime onto /dev/shm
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
  local MAX_EXP="${3:-48}"
  if [ -f "$OUT/$LABEL/summary.json" ]; then
    echo "[retrobench-eval] SKIP $LABEL (summary.json exists)"
    return 0
  fi
  echo "[retrobench-eval] START Retro-E $LABEL (targets=$TARGETS, stock=$STOCK)"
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
  echo "[retrobench-eval] DONE Retro-E $LABEL"
}

run_retroe_4gpu "retrobench_test150_retroe_stage2g" "$TEST150" 24
run_retroe_4gpu "retrobench_heldout300_retroe_stage2g" "$HELDOUT300" 24

echo "[retrobench-eval] ALL RETROBENCH EVALUATIONS COMPLETE!"
