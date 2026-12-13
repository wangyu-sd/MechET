#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast:/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_SKIP_P2P_CHECK=1
mkdir -p /dev/shm/vllm_ipc
export TMPDIR=/dev/shm/vllm_ipc
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

# Fast unpack vLLM runtime to /dev/shm (~20s) when --rollout-backend vllm is requested
# NOTE (2026-12-11): Co-locating 4x vLLM v1 EngineCoreProcs inside torchrun alongside 1500+
# RetroChimeraMacroScorer worker FDs deadlocks in VLLM::EngineCore hrtimer_nanosleep.
# Force battle-tested HF batched rollout (--rollout-backend hf --rollout-chunk-size 16)
# which ran Stage-2e/2f/2g 64/64 rounds with 100% stability.
CLEAN_ARGS=()
SKIP_NEXT=0
for arg in "$@"; do
  if [ "$SKIP_NEXT" = "1" ]; then
    SKIP_NEXT=0
    continue
  fi
  if [ "$arg" = "--rollout-backend" ]; then
    CLEAN_ARGS+=(--rollout-backend hf --rollout-chunk-size 16)
    SKIP_NEXT=1
    continue
  fi
  CLEAN_ARGS+=("$arg")
done
if false; then
  VLLM_TAR=/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/route_vllm_clean_20261110_01.tar
  VLLM_ROOT=/dev/shm/vllm_rt
  if [ ! -d "$VLLM_ROOT/route_vllm_clean_20261110_01" ]; then
    echo "[ReFIT-OPSD] Unpacking $VLLM_TAR to $VLLM_ROOT ..."
    mkdir -p "$VLLM_ROOT"
    tar -xf "$VLLM_TAR" -C "$VLLM_ROOT"
  fi
  VLLM_DIR="$VLLM_ROOT/route_vllm_clean_20261110_01"
  export PATH="$VLLM_DIR/venv/bin:$PATH"
  [ -d "$VLLM_DIR/cuda_compat" ] && export LD_LIBRARY_PATH="$VLLM_DIR/cuda_compat:${LD_LIBRARY_PATH:-}"
  SITE_VLLM="$VLLM_DIR/venv/lib/python3.11/site-packages"
  SITE_METEOR="/root/miniconda3/envs/meteor/lib/python3.11/site-packages"
  # Copy peft (2 MB) into /dev/shm and patch transformers 5.x HybridCache removal (Gemma-only)
  if [ ! -d "$SITE_VLLM/peft" ]; then
    cp -r "$SITE_METEOR/peft" "$SITE_VLLM/peft"
    rm -rf "$SITE_VLLM/peft/__pycache__"
    sed -i 's/HybridCache, //g; s/HybridCache/DynamicCache/g' "$SITE_VLLM/peft/peft_model.py"
  fi
  # Append meteor site-packages (+ setuptools/_vendor for more_itertools) strictly at the END of sys.path via .pth fallback
  printf '%s\n%s\n' "$SITE_METEOR" "$SITE_METEOR/setuptools/_vendor" > "$SITE_VLLM/zz_meteor_fallback.pth"
  echo "[ReFIT-OPSD] Pre-flight import check (vllm + peft + rdkit + h5py + RetroChimeraModel) ..."
  "$VLLM_DIR/venv/bin/python" -c "import sys, vllm, peft, rdkit, h5py, scipy, sklearn, threadpoolctl, pytorch_lightning, more_itertools; sys.path.append('/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/lib/python3.11/site-packages'); from retrochimera.inference import RetroChimeraModel; from syntheseus.interface.molecule import Molecule; print('[ReFIT-OPSD] Pre-flight imports 100% OK! vllm=', vllm.__version__)"
  exec "$VLLM_DIR/venv/bin/python" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" scripts/train_qwen3_8b_refitpo_v3.py "$@"
else
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate meteor
  exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" scripts/train_qwen3_8b_refitpo_v3.py "${CLEAN_ARGS[@]}"
fi
