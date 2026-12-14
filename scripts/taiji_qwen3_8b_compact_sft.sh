#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
source /root/miniconda3/etc/profile.d/conda.sh
conda activate meteor
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast
exec torchrun --standalone --nproc_per_node=8 scripts/train_qwen3_8b_compact_sft.py "$@"
