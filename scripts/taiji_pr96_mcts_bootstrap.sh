#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# == 3 ]] || { echo 'usage: mcts-bootstrap ARCHIVE SHA CONTRACT' >&2; exit 2; }
archive=$1
archive_sha=$2
contract=$3
source /root/miniconda3/etc/profile.d/conda.sh
conda activate meteor
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
mountpoint -q /aaa/fionafyang/buddy1
work=$(mktemp -d "$TMPDIR/meteor-pr96-mcts.XXXXXX")
mkdir "$work/entry" "$work/runtime" "$work/rdkit"
python -u - "$archive" "$archive_sha" "$contract" <<'PY'
import hashlib,json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[3]).read_text())
files={sys.argv[1]:sys.argv[2],c['runtime_archive']:c['runtime_archive_sha256'],
       c['reference_code_archive']:c['reference_code_archive_sha256'],**c['files_sha256']}
for name,expected in files.items():
    h=hashlib.sha256()
    with Path(name).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    if h.hexdigest()!=expected:raise ValueError('MCTS_FROZEN_INPUT_CHANGED:'+name)
    print(json.dumps({'event':'mcts-bootstrap-verified','path':name}),flush=True)
base=json.loads(Path(c['base_manifest']).read_text())
for name,r in base['files'].items():
    path=Path(base['snapshot'])/name
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    if h.hexdigest()!=r['sha256']:raise ValueError('MCTS_BASE_CHANGED:'+name)
print(json.dumps({'event':'mcts-base-verified','snapshot':base['snapshot']}),flush=True)
PY
runtime=$(python - "$contract" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['runtime_archive'])
PY
)
echo '[meteor-mcts] extracting hash-verified code and native CUDA11.8 runtime on Ceph'
tar -xzf "$archive" -C "$work/entry"
tar -xzf "$runtime" -C "$work/runtime"
python -m pip install --no-deps --no-index --target "$work/rdkit" /aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/wheels/rdkit-2026.3.4-cp311-cp311-manylinux_2_28_x86_64.whl
export PYTHONPATH="$work/runtime:$work/rdkit:$work/entry/src:$work/entry"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u - <<'PY'
import json,torch,transformers,peft,triton,rdkit
from mechet.qwen35_protocol import validate_runtime_versions
validate_runtime_versions(torch_version=torch.__version__,cuda_version=torch.version.cuda,triton_version=triton.__version__)
print(json.dumps({'event':'mcts-runtime-ready','torch':torch.__version__,'transformers':transformers.__version__,
 'triton':triton.__version__,'rdkit':rdkit.__version__,
 'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}),flush=True)
PY
cd "$work/entry"
exec python -u -m scripts.infer_pr96_mcts --contract "$contract"
