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

MODEL=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2d_v2_sft5_8h20_20261202_02/merged_r32_bf16
if [ ! -f "$MODEL/tokenizer_config.json" ]; then
  echo "[wrapper] Merging Stage-2d v2 round-000032 LoRA -> $MODEL on A100 node..."
  /root/miniconda3/envs/meteor/bin/python -u -c '
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v4_8h20_20261129_01/merged_best_bf16"
lora = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2d_v2_sft5_8h20_20261202_02/round-000032"
out = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2d_v2_sft5_8h20_20261202_02/merged_r32_bf16"
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, local_files_only=True)
m = PeftModel.from_pretrained(m, lora)
m = m.merge_and_unload()
m.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
tok.save_pretrained(out)
print("DONE MERGE Stage-2d v2 r32!", flush=True)
'
fi

JEPA_CKPT=/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/outputs/auto_research/pr18/full_corpus_pretrain_v1/train_full_8a100_v2/latest.pt
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203
URSA_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_benchmarks/r1r2_stock_rdkit2026_20261103_01/ursa_bbs_v1.guarded.stock.smi
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
mkdir -p "$OUT"

RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
CUDA_VISIBLE_DEVICES=0 "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port 8999 --device cuda --top-k 25 > "$OUT/retrochimera_server.log" 2>&1 &
RC_PID=$!
trap 'kill $RC_PID 2>/dev/null || true' EXIT
RC_OK=0
for i in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8999/health >/dev/null 2>&1; then
    echo "[wrapper] RetroChimera HTTP server READY on 127.0.0.1:8999 (top_k=20) after $((i*2))s"
    RC_OK=1
    break
  fi
  if ! kill -0 "$RC_PID" 2>/dev/null; then
    echo "[wrapper] ERROR: RetroChimera HTTP server exited prematurely!"
    cat "$OUT/retrochimera_server.log" || true
    exit 1
  fi
  sleep 2
done
if [ "$RC_OK" != "1" ]; then
  echo "[wrapper] ERROR: RetroChimera HTTP server failed to start!"
  cat "$OUT/retrochimera_server.log" || true
  exit 1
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
for pkg in rdkit rdkit.libs torch_geometric omegaconf antlr4 hydra more_itertools; do
  [ -e "$SITE_METEOR/$pkg" ] && [ ! -e "$SITE_VLLM/$pkg" ] && ln -s "$SITE_METEOR/$pkg" "$SITE_VLLM/$pkg"
done

run_8gpu_v5() {
  local LABEL="$1"
  local TARGETS="$2"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    mkdir -p "$OUT/.cache_rank_${r}"
    CUDA_VISIBLE_DEVICES="$r" \
      VLLM_CACHE_ROOT="$OUT/.cache_rank_${r}/vllm" \
      TORCHINDUCTOR_CACHE_DIR="$OUT/.cache_rank_${r}/inductor" \
      TRITON_CACHE_DIR="$OUT/.cache_rank_${r}/triton" \
      "$VLLM_PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MODEL" \
      --label "$LABEL" \
      --targets-path "$TARGETS" \
      --stock-path "$URSA_STOCK" \
      --out-dir "$OUT" \
      --jepa-checkpoint "$JEPA_CKPT" \
      --macro-server-url http://127.0.0.1:8999 \
      --macro-top-k 25 \
      --max-expansions 160 \
      --k-llm-candidates 4 \
      --llm-expansions 6 \
      --max-cot-per-step 12 \
      --max-tokens 320 \
      --max-routes-out 32 \
      --gpu-mem-util 0.55 \
      --rank "$r" --world-size 8 \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
}

run_8gpu_v5 ursa_expert100_v51_neurosymbolic_r32 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl
run_8gpu_v5 ursa_drugs100_v51_neurosymbolic_r32 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl
