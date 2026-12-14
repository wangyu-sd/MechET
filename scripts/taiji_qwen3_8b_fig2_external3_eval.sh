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
OUT=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_fig2_external3_20261207
N5_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/stocks/n5_publication.txt
BUY_STOCK=/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/stocks/buyables_publication.txt
VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
mkdir -p "$OUT"

# Auto-detect available GPUs (supports 4xH20 or 8xH20 seamlessly, default 4)
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
[ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ] && NUM_GPUS=4
NUM_RC_SERVERS=$(( (NUM_GPUS + 1) / 2 ))
echo "[wrapper] Detected NUM_GPUS=${NUM_GPUS}, launching ${NUM_RC_SERVERS} sharded RetroChimera HTTP servers"

RC_PY=/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/bin/python
RC_PIDS=()
for s in $(seq 0 $((NUM_RC_SERVERS - 1))); do
  GPU_ID=$(( (s * 2) % NUM_GPUS ))
  PORT=$((8999 + s))
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$RC_PY" -u scripts/retrochimera_local_server.py --host 127.0.0.1 --port "$PORT" --device cuda --top-k 25 > "$OUT/retrochimera_server_${s}.log" 2>&1 &
  RC_PIDS+=($!)
done
trap 'for p in "${RC_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT
for s in $(seq 0 $((NUM_RC_SERVERS - 1))); do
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

run_8gpu() {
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
  for r in $(seq 0 $((NUM_GPUS - 1))); do
    mkdir -p "$OUT/.cache_rank_${r}"
    RC_PORT=$((8999 + (r / 2) % NUM_RC_SERVERS))
    CUDA_VISIBLE_DEVICES="$r" \
      VLLM_CACHE_ROOT="$OUT/.cache_rank_${r}/vllm" \
      TORCHINDUCTOR_CACHE_DIR="$OUT/.cache_rank_${r}/inductor" \
      TRITON_CACHE_DIR="$OUT/.cache_rank_${r}/triton" \
      "$VLLM_PY" -u scripts/retroe_v5_neurosymbolic_andor_search.py \
      --model-path "$MODEL" \
      --label "$LABEL" \
      --targets-path "$TARGETS" \
      --stock-path "$STOCK" \
      --out-dir "$OUT" \
      --jepa-checkpoint "$JEPA_CKPT" \
      --macro-server-url "http://127.0.0.1:${RC_PORT}" \
      --macro-top-k 25 \
      --max-expansions "$MAX_EXP" \
      --k-llm-candidates 4 \
      --llm-expansions 6 \
      --max-cot-per-step 12 \
      --max-tokens 320 \
      --max-routes-out 32 \
      --gpu-mem-util 0.55 \
      --rank "$r" --world-size "$NUM_GPUS" \
      >> "$OUT/$LABEL/rank${r}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
}

# 3 External Benchmarks for Fig 2 (6-Benchmark Panorama = 740 total targets!)
run_8gpu paroutes_n5_100_calibrated /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/paroutes_derived_n5_100/targets.jsonl "$N5_STOCK" 160
run_8gpu retrocast_mkt_cnv160_calibrated /aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/retrocast_mkt_cnv160/targets.jsonl "$BUY_STOCK" 160
run_8gpu cbyd240_calibrated /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/cbyd_stratified_240.jsonl "$BUY_STOCK" 140
