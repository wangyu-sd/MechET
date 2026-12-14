"""Freeze optional native Torch cache prepopulation into a new child bootstrap."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(base_config,key_path,output):
    runtime=json.loads(Path(base_config).read_text());key_path=Path(key_path).resolve(strict=True)
    output=Path(output).resolve();shared=Path('/aaa/fionafyang/buddy1').resolve()
    if not output.is_relative_to(shared) or not key_path.is_relative_to(shared):
        raise ValueError('TORCH_NATIVE_KEY_REQUIRES_CEPH')
    payload=json.loads(key_path.read_text())
    if (payload['source_bundle_sha256']!=runtime['source_bundle']['sha256']
            or payload['torch_root']!=str(Path(runtime['source_bundle']['site_root'])/'torch')
            or payload['generation_method']!='installed_native_torch_key'):
        raise ValueError('TORCH_NATIVE_KEY_PREPARE_BINDING')
    output.mkdir(exist_ok=False);boot=output/'bootstrap';boot.mkdir()
    helper=boot/'route_torch_key.py'
    shutil.copyfile(Path(__file__).resolve().parents[1]/'src/mechet/route_torch_key.py',helper)
    original=(Path(runtime['bootstrap'])/'sitecustomize.py').read_text()
    needle='  faulthandler.cancel_dump_traceback_later()'
    if original.count(needle)!=1:raise ValueError('TORCH_NATIVE_KEY_BOOTSTRAP_LAYOUT')
    replacement="""  native_key=load('route_native_torch_key',runtime['torch_native_key_helper'])
  native_key.seed_native_torch_key(runtime)
  print(json.dumps(dict(event='route-native-torch-key-ready',pid=os.getpid(),unix=time.time())),file=sys.stderr,flush=True)
"""+needle
    hook=boot/'sitecustomize.py';hook.write_text(original.replace(needle,replacement))
    manifest=json.loads(Path(runtime['manifest']).read_text())
    site=Path(runtime['source_bundle']['site_root'])
    for path in (helper,hook,key_path,site/'torch/_inductor/codecache.py',Path(payload['torch_record_path'])):
        manifest['files_sha256'][str(path.resolve())]=sha(path)
    bound=output/'runtime_manifest.json';bound.write_text(json.dumps(manifest,indent=2)+'\n')
    runtime.update(manifest=str(bound),bootstrap=str(boot),torch_native_key_helper=str(helper),
        torch_native_key=dict(path=str(key_path),sha256=sha(key_path)))
    config=output/'runtime_config.json';config.write_text(json.dumps(runtime,indent=2)+'\n')
    print(json.dumps(dict(status='BOUND_NOT_GPU_VERIFIED',config=str(config))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base-config','key-path','output'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args();prepare(args.base_config,args.key_path,args.output)
