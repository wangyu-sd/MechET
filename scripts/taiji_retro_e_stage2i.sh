#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast:/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast
source /root/miniconda3/etc/profile.d/conda.sh
conda activate meteor
exec torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" scripts/train_retro_e_stage2i.py "$@"
