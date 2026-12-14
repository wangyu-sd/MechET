#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# == 3 ]] || { echo 'usage: taiji_eval_public_bootstrap.sh BASE_CONTRACT MANIFEST OUT_DIR' >&2; exit 2; }
base_contract=$1
manifest=$2
out_dir=$3
mountpoint -q /aaa/fionafyang/buddy1
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
source /root/miniconda3/etc/profile.d/conda.sh
conda activate meteor
route_python=/root/miniconda3/envs/meteor/bin/python
route_code=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
route_runtime=$("$route_python" -S - "$base_contract" <<'PY'
import json,sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())['runtime_root'])
PY
)
export TRITON_CACHE_DIR="$out_dir/runtime_cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$out_dir/runtime_cache/torchinductor"
export CUDA_CACHE_PATH="$out_dir/runtime_cache/cuda"
mkdir -p -- "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH"
route_site=$("$route_python" -S - <<'PY'
import os,sysconfig
from pathlib import Path
root=Path(sysconfig.get_path('purelib')).resolve()
eggs=[str(p.resolve()) for p in sorted(root.glob('*.egg')) if p.resolve().is_relative_to(root)]
print(os.pathsep.join([str(root),*eggs]))
PY
)
export PYTHONPATH="$route_code/scripts/_nvml_runtime:$route_runtime/runtime:$route_runtime/rdkit:$route_code/src:$route_code:$route_site"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_THREADING_LAYER=GNU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=1 TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
cd "$route_code"
exec "$route_python" -S -u -m torch.distributed.run --standalone --nproc_per_node=8 \
  --no-python "$route_python" -S -u -m scripts.eval_public_benchmarks_8h20 \
  --base-contract "$base_contract" \
  --manifest "$manifest" \
  --out-dir "$out_dir"
