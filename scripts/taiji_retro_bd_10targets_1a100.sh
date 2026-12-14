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

MODEL=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2e_ecritic_v2_8h20_20261204_01/merged_r64_bf16
JEPA_CKPT=/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/outputs/auto_research/pr18/full_corpus_pretrain_v1/train_full_8a100_v2/latest.pt
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/retro_bd_benchmark_20261207
TARGETS="$OUT/targets.jsonl"
BUY_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/stocks/buyables_publication.txt
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
mkdir -p "$OUT/retroe_plan_1a100"

RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
CUDA_VISIBLE_DEVICES=0 "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port 8999 --device cuda --top-k 25 > "$OUT/retroe_plan_1a100/retrochimera_server.log" 2>&1 &
RC_PID=$!
trap 'kill $RC_PID 2>/dev/null || true' EXIT
for i in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8999/health >/dev/null 2>&1; then
    echo "[wrapper] RetroChimera READY after $((i*2))s"
    break
  fi
  sleep 2
done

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

mkdir -p "$OUT/.cache_a100"
CUDA_VISIBLE_DEVICES=0 \
  VLLM_CACHE_ROOT="$OUT/.cache_a100/vllm" \
  TORCHINDUCTOR_CACHE_DIR="$OUT/.cache_a100/inductor" \
  TRITON_CACHE_DIR="$OUT/.cache_a100/triton" \
  "$VLLM_PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
  --model-path "$MODEL" \
  --label retroe_plan_1a100 \
  --targets-path "$TARGETS" \
  --stock-path "$BUY_STOCK" \
  --out-dir "$OUT" \
  --jepa-checkpoint "$JEPA_CKPT" \
  --macro-server-url http://127.0.0.1:8999 \
  --macro-top-k 25 \
  --max-expansions 140 \
  --k-llm-candidates 4 \
  --llm-expansions 6 \
  --max-cot-per-step 12 \
  --max-tokens 320 \
  --max-routes-out 32 \
  --gpu-mem-util 0.50 \
  --rank 0 --world-size 1 \
  > "$OUT/retroe_plan_1a100/rank0.log" 2>&1
