"""Run the installed native Torch hash once, outside the allocated GPU job."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def build(runtime,output):
    output=Path(output).resolve()
    shared=Path('/aaa/fionafyang/buddy1').resolve()
    if not output.is_relative_to(shared):raise ValueError('TORCH_NATIVE_KEY_REQUIRES_CEPH')
    import torch
    from torch._inductor import codecache
    root=Path(torch.__file__).resolve().parent
    if root!=Path(runtime['source_bundle']['site_root'])/'torch':
        raise ValueError('TORCH_NATIVE_KEY_WRONG_ACTIVE_RUNTIME')
    record=root.parent/f'torch-{torch.__version__}.dist-info/RECORD'
    started=time.monotonic()
    key=codecache.torch_key()  # Unmodified native implementation, including extras.
    if not isinstance(key,bytes) or len(key)!=32:raise ValueError('TORCH_NATIVE_KEY_INVALID_NATIVE_RESULT')
    result=dict(schema=1,torch_version=torch.__version__,torch_root=str(root),
        python_version=list(sys.version_info[:3]),key_hex=key.hex(),
        codecache_sha256=hashlib.sha256(Path(codecache.__file__).read_bytes()).hexdigest(),
        torch_record_path=str(record),torch_record_sha256=hashlib.sha256(record.read_bytes()).hexdigest(),
        source_bundle_sha256=runtime['source_bundle']['sha256'],
        generation_method='installed_native_torch_key',seconds=time.monotonic()-started)
    with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    return dict(path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime-config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(build(json.loads(args.runtime_config.read_text()),args.output)),flush=True)
