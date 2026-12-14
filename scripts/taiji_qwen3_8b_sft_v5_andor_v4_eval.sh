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

SFT5_DIR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v5_mech31k_8h20_20261202_01
if [ -d "$SFT5_DIR/merged_best_bf16" ]; then
  MODEL="$SFT5_DIR/merged_best_bf16"
elif [ -d "$SFT5_DIR/merged_step500_bf16" ]; then
  MODEL="$SFT5_DIR/merged_step500_bf16"
else
  MODEL="$SFT5_DIR/merged_step250_bf16"
fi
echo "[wrapper] Evaluating SFT v5 MODEL=$MODEL"

JEPA_CKPT=/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/outputs/auto_research/pr18/full_corpus_pretrain_v1/train_full_8a100_v2/latest.pt
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_sft_v5_step742_andor_v4_http3gate_20261202
URSA_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_benchmarks/r1r2_stock_rdkit2026_20261103_01/ursa_bbs_v1.guarded.stock.smi
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
mkdir -p "$OUT"

# 1. Start local RetroChimera HTTP scorer in openai4s-retro-overlay-new Python (zero scipy/vLLM ABI clash!)
RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
CUDA_VISIBLE_DEVICES=0 "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port 8999 --device cuda --top-k 10 > "$OUT/retrochimera_server.log" 2>&1 &
RC_PID=$!
trap 'kill $RC_PID 2>/dev/null || true' EXIT
RC_OK=0
for _ in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8999/health >/dev/null 2>&1; then
    echo "[wrapper] RetroChimera HTTP server READY on 127.0.0.1:8999"
    RC_OK=1
    break
  fi
  sleep 2
done
if [ "$RC_OK" != "1" ]; then
  echo "[wrapper] ERROR: RetroChimera HTTP server failed to start! Log:"
  cat "$OUT/retrochimera_server.log" || true
  exit 1
fi

# 2. Prepare vLLM runtime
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

run_8gpu_andor() {
  local LABEL="$1"
  local TARGETS="$2"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="$r" "$VLLM_PY" -u scripts/retroe_v4_triple_gate_andor_search.py \
      --model-path "$MODEL" \
      --label "$LABEL" \
      --targets-path "$TARGETS" \
      --stock-path "$URSA_STOCK" \
      --out-dir "$OUT" \
      --jepa-checkpoint "$JEPA_CKPT" \
      --macro-server-url http://127.0.0.1:8999 \
      --max-expansions 48 \
      --k-candidates 8 \
      --max-cot-per-step 14 \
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

run_8gpu_andor ursa_expert100_sft_v5_step742_andor_v4_3gate /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl
run_8gpu_andor ursa_drugs100_sft_v5_step742_andor_v4_3gate /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl
