#!/usr/bin/env bash
set -Eeuo pipefail
if (( $# != 3 )); then
  echo 'usage: route-bootstrap CODE_ARCHIVE CODE_SHA CONTRACT' >&2
  exit 2
fi
route_archive=$1
route_archive_sha=$2
route_contract=$3
source /root/miniconda3/etc/profile.d/conda.sh
conda activate meteor
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
route_node=$(mktemp -d "$TMPDIR/meteor-pr98-route.XXXXXX")
mkdir "$route_node/code" "$route_node/runtime" "$route_node/rdkit"
python -u - "$route_archive" "$route_archive_sha" "$route_contract" <<'PY'
import hashlib,json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[3]).read_text())
files={sys.argv[1]:sys.argv[2],c['runtime_archive']:c['runtime_archive_sha256'],**c['files_sha256']}
for name,expected in files.items():
    h=hashlib.sha256()
    with Path(name).open('rb') as reader:
        for block in iter(lambda:reader.read(8*1024*1024),b''):h.update(block)
    if h.hexdigest()!=expected:raise ValueError('ROUTE_INPUT_CHANGED:'+name)
    print(json.dumps({'event':'route-input-verified','path':name}),flush=True)
PY
route_runtime=$(python - "$route_contract" <<'PY'
import json,sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())['runtime_archive'])
PY
)
tar -xzf "$route_archive" -C "$route_node/code"
tar -xzf "$route_runtime" -C "$route_node/runtime"
python -m pip install --no-deps --no-index --target "$route_node/rdkit" /aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/wheels/rdkit-2026.3.4-cp311-cp311-manylinux_2_28_x86_64.whl
export PYTHONPATH="$route_node/code/src:$route_node/code:$route_node/runtime:$route_node/rdkit"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MECHET_ROUTE_VERIFIED_CONTRACT_SHA256=$(sha256sum "$route_contract" | cut -d' ' -f1)
cd "$route_node/code"
python -u - "$route_contract" <<'PY'
import json,sys,torch,transformers,peft,triton,rdkit
from pathlib import Path
from mechet.qwen35_protocol import validate_runtime_versions
c=json.loads(Path(sys.argv[1]).read_text())
validate_runtime_versions(torch_version=torch.__version__,cuda_version=torch.version.cuda,triton_version=triton.__version__)
if transformers.__version__!='5.5.0' or peft.__version__!='0.18.1' or rdkit.__version__!='2026.03.4':
    raise ValueError('ROUTE_RUNTIME_VERSION_CHANGED')
names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(names)!=c['world_size'] or not all(c['gpu_name'] in n for n in names):
    raise ValueError('ROUTE_GPU_ALLOCATION_CHANGED')
print(json.dumps({'event':'route-runtime-ready','gpus':names,'transformers':transformers.__version__}),flush=True)
PY
# Full TRAIN data gate; no project actor is loaded until reference evidence is
# published. CPU progress + wrapper heartbeat always stay on default POD pipes.
python -u -m scripts.audit_pr98_route_train --contract "$route_contract"
route_world=$(python - "$route_contract" <<'PY'
import json,sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())['world_size'])
PY
)
exec python -u -m torch.distributed.run --standalone --nproc_per_node="$route_world" \
  -m scripts.train_pr98_route_policy --contract "$route_contract"
