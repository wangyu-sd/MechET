#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
# Unix domain socket (sockaddr_un.sun_path <= 107 chars) requires a short IPC path; all caches/outputs remain on Ceph!
mkdir -p /dev/shm/vllm_ipc
export TMPDIR=/dev/shm/vllm_ipc
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

MODEL=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v3_8h20_20261127_01/merged_bf16
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_compact_sft_v3_eval_20261128
URSA_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_benchmarks/r1r2_stock_rdkit2026_20261103_01/ursa_bbs_v1.guarded.stock.smi
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
mkdir -p "$OUT"

# 1. Fast unpack vLLM runtime tarball to local RAM disk (/dev/shm) in ~20s (ZERO Ceph venv cold import!)
VLLM_ROOT=/dev/shm/vllm_rt
if [ ! -d "$VLLM_ROOT/route_vllm_clean_20261110_01" ]; then
  echo "[vLLM] Unpacking $VLLM_TAR to $VLLM_ROOT ..."
  mkdir -p "$VLLM_ROOT"
  tar -xf "$VLLM_TAR" -C "$VLLM_ROOT"
  echo "[vLLM] Unpack complete."
fi
VLLM_DIR="$VLLM_ROOT/route_vllm_clean_20261110_01"
if [ -x "$VLLM_DIR/venv/bin/python" ]; then
  VLLM_PY="$VLLM_DIR/venv/bin/python"
  export PATH="$VLLM_DIR/venv/bin:$PATH"
elif [ -x "$VLLM_DIR/bin/python" ]; then
  VLLM_PY="$VLLM_DIR/bin/python"
  export PATH="$VLLM_DIR/bin:$PATH"
else
  VLLM_PY="/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01/venv/bin/python"
fi
if [ -d "$VLLM_DIR/cuda_compat" ]; then
  export LD_LIBRARY_PATH="$VLLM_DIR/cuda_compat:${LD_LIBRARY_PATH:-}"
fi
# Link matching Python 3.11.13 rdkit from local NVMe meteor env without touching vLLM's torch/transformers!
SITE_VLLM="$VLLM_DIR/venv/lib/python3.11/site-packages"
SITE_METEOR="/root/miniconda3/envs/meteor/lib/python3.11/site-packages"
for pkg in rdkit rdkit.libs; do
  if [ -e "$SITE_METEOR/$pkg" ] && [ ! -e "$SITE_VLLM/$pkg" ]; then
    ln -s "$SITE_METEOR/$pkg" "$SITE_VLLM/$pkg"
  fi
done
echo "[vLLM] Using Python: $VLLM_PY"

# 2. Launch 8 isolated per-GPU vLLM workers (CUDA Graphs + Prefix Cache + Continuous Batching)
run_8gpu_eval() {
  local LABEL="$1"
  local TARGETS="$2"
  mkdir -p "$OUT/$LABEL"
  local PIDS=()
  for r in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="$r" "$VLLM_PY" -u scripts/retroe_v3_compact_harness_8h20.py \
      --backend vllm \
      --model-path "$MODEL" --label "$LABEL" \
      --targets-path "$TARGETS" --stock-path "$URSA_STOCK" --out-dir "$OUT" \
      --rollouts-per-target 32 --rounds 4 --early-stop-min-routes 3 \
      --rank "$r" --world-size 8 \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
}

run_8gpu_eval ursa_drugs100_qwen3_8b_sft_b32 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl
run_8gpu_eval ursa_expert100_qwen3_8b_sft_b32 /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl
