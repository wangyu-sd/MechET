"""Prepopulate Torch's native immutable-source key cache using its own API."""
import hashlib
import json
from pathlib import Path
import sys


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_native_torch_key(runtime):
    binding=runtime['torch_native_key']
    path=Path(binding['path']).resolve(strict=True)
    if not path.is_relative_to(Path('/aaa/fionafyang/buddy1').resolve()):
        raise ValueError('TORCH_NATIVE_KEY_REQUIRES_CEPH')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('TORCH_NATIVE_KEY_HASH')
    payload=json.loads(raw)
    import torch
    from torch._inductor import codecache
    site=Path(torch.__file__).resolve().parent.parent
    record=Path(payload['torch_record_path']).resolve(strict=True)
    if (payload.get('schema')!=1 or payload.get('torch_version')!=torch.__version__
            or payload.get('torch_root')!=str(Path(torch.__file__).resolve().parent)
            or payload.get('python_version')!=list(sys.version_info[:3])
            or payload.get('source_bundle_sha256')!=runtime['source_bundle']['sha256']
            or not record.is_relative_to(site)
            or record.name!='RECORD'
            or _sha(codecache.__file__)!=payload.get('codecache_sha256')
            or _sha(record)!=payload.get('torch_record_sha256')):
        raise ValueError('TORCH_NATIVE_KEY_RUNTIME_BINDING')
    try:key=bytes.fromhex(payload['key_hex'])
    except (ValueError,TypeError,KeyError) as exc:raise ValueError('TORCH_NATIVE_KEY_INVALID') from exc
    if len(key)!=32:raise ValueError('TORCH_NATIVE_KEY_LENGTH')
    # Native torch_key_cache explicitly supplies set(). Never replace its hash
    # function or any compiler/sampler code. An already populated cache must agree.
    try:codecache.torch_key.set(key)
    except AssertionError:pass
    if codecache.torch_key()!=key:raise ValueError('TORCH_NATIVE_KEY_EXISTING_CACHE_MISMATCH')
    return key
