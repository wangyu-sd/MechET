"""Bind an installed Ceph vLLM environment, including cached Transformers imports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import sys


BOOTSTRAP='''# Runtime-owned startup hook; never modify the shared installation.
import importlib.util,json,os,sys,traceback
if os.environ.get('MECHET_ROUTE_VLLM_CONFIG'):
 try:
  with open(os.environ['MECHET_ROUTE_VLLM_CONFIG']) as reader:cfg=json.load(reader)
  path=cfg['vllm_runtime']['import_helper']
  spec=importlib.util.spec_from_file_location('route_vllm_import_index',path)
  module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
  module.import_transformers_indexed({'transformers_import_index':cfg['vllm_runtime']['transformers_import_index']})
 except BaseException:
  traceback.print_exc();os._exit(70)
'''


def freeze(root):
    root=Path(root).resolve();shared=Path('/aaa/fionafyang/buddy1').resolve()
    if not root.is_relative_to(shared):raise ValueError('VLLM_RUNTIME_REQUIRES_CEPH')
    if (root/'runtime_manifest.json').exists():raise FileExistsError(root/'runtime_manifest.json')
    python=root/'venv/bin/python-ceph';site=root/'venv/lib/python3.11/site-packages'
    if Path(sys.prefix).resolve()!=root/'venv' or Path(sys.executable).resolve()!=python:
        raise ValueError('RUN_WITH_OWNED_VLLM_INTERPRETER')
    code=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('route_runtime_adapter',code/'src/mechet/route_vllm_adapter.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sha=module.sha256
    distributions=list(importlib.metadata.distributions(path=[str(site)]))
    versions={d.metadata['Name'].lower().replace('_','-'):d.version for d in distributions}
    for name,wanted in {'vllm':'0.24.0+cu129','torch':'2.11.0+cu129','transformers':'5.5.4'}.items():
        if versions.get(name)!=wanted:raise ValueError('PINNED_RUNTIME_VERSION:'+name)
    bootstrap=root/'bootstrap';bootstrap.mkdir(exist_ok=True)
    helper=bootstrap/'route_transformers_import.py'
    shutil.copyfile(code/'src/mechet/route_transformers_import.py',helper)
    (bootstrap/'sitecustomize.py').write_text(BOOTSTRAP)
    spec=importlib.util.spec_from_file_location('route_index_builder',helper)
    builder=importlib.util.module_from_spec(spec);sys.modules[spec.name]=builder;spec.loader.exec_module(builder)
    index_path=root/'transformers_import_index.json'
    if index_path.exists():
        payload=json.loads(index_path.read_text())
        index=dict(path=str(index_path),sha256=sha(index_path),**{
            key:payload[key] for key in ('init_path','init_sha256','record_path','record_sha256')})
        builder.validate_import_index({'transformers_import_index':index})
    else:index=builder.build_import_index(site,index_path)
    compat=root/'cuda_compat/usr/local/cuda-12.9/compat'
    files=[python,bootstrap/'sitecustomize.py',helper,Path(index['path'])]
    for dist in distributions:
        if not Path(dist.locate_file('')).resolve().is_relative_to(root):
            raise ValueError('NON_ISOLATED_INSTALLED_DISTRIBUTION')
        files.extend(Path(dist._path)/name for name in ('METADATA','RECORD'))
    files.extend(p.resolve() for p in compat.iterdir() if p.is_file())
    files=sorted(set(files))
    with ThreadPoolExecutor(max_workers=16) as pool:
        checks=dict(zip(map(str,files),pool.map(sha,files)))
    manifest=root/'runtime_manifest.json'
    if manifest.exists():raise FileExistsError(manifest)
    manifest.write_text(json.dumps(dict(python=str(python),cuda_compat=str(compat),
        package_versions=versions,files_sha256=checks,python_version=sys.version,
        immutable_installation_required=True),indent=2)+'\n')
    runtime=dict(python=str(python),cuda_compat=str(compat),manifest=str(manifest),
        cache_root=str(root/'cache'),bootstrap=str(bootstrap),import_helper=str(helper),
        transformers_import_index=index,kv_cache_memory_bytes=32*1024**3,
        max_num_batched_tokens=8192,gpu_memory_utilization=.5,request_timeout_seconds=1800)
    (root/'runtime_config.json').write_text(json.dumps(runtime,indent=2)+'\n')
    print(json.dumps(dict(status='FROZEN',packages=len(versions),bound_files=len(checks),
        config=str(root/'runtime_config.json'),manifest_sha256=sha(manifest))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',required=True,type=Path)
    freeze(parser.parse_args().root)
