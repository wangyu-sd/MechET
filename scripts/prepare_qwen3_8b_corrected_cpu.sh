#!/usr/bin/env bash
# Full-data CPU preparation; no CUDA model is loaded and no GPU job is submitted.
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
runtime_repo=${MECHET_QWEN3_CODE_ROOT:?set the frozen source tree}
training_config=${MECHET_QWEN3_CONFIG:?set the immutable JSON config path}
export CUDA_VISIBLE_DEVICES=-1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/aaa/fionafyang/buddy1/whaleywang/OpenEvolveChem/data/hf_cache
export HF_HUB_CACHE="$HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$runtime_repo/src:$runtime_repo${PYTHONPATH:+:$PYTHONPATH}"
python "$runtime_repo/scripts/prepare_qwen3_8b_continuation.py" --output-config "$training_config" --verify-inputs
python -m torch.distributed.run --standalone --nproc_per_node=4 "$runtime_repo/scripts/prepare_tool_sft_arrow.py" --config "$training_config"
python "$runtime_repo/scripts/prepare_qwen3_8b_continuation.py" --output-config "$training_config" --verify-cache
