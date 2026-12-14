"""Create an immutable startup overlay; never alter installed packages or old runs."""
import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


BOOT='''import importlib.util,json,os,sys,time,traceback,faulthandler
if os.environ.get('MECHET_ROUTE_VLLM_CONFIG'):
 try:
  print(json.dumps(dict(event='route-bootstrap-start',pid=os.getpid(),unix=time.time())),file=sys.stderr,flush=True)
  faulthandler.dump_traceback_later(60,repeat=True,file=sys.stderr)
  with open(os.environ['MECHET_ROUTE_VLLM_CONFIG']) as reader:cfg=json.load(reader)
  runtime=cfg['vllm_runtime']
  def load(name,path):
   spec=importlib.util.spec_from_file_location(name,path)
   module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
   return module
  packages=load('route_cached_package_metadata',runtime['metadata_helper'])
  helper=load('route_vllm_import_index',runtime['import_helper'])
  with packages.cached_package_index(runtime['metadata_index']):
   helper.import_transformers_indexed({'transformers_import_index':runtime['transformers_import_index']})
  faulthandler.cancel_dump_traceback_later()
  print(json.dumps(dict(event='route-bootstrap-ready',pid=os.getpid(),unix=time.time())),file=sys.stderr,flush=True)
 except BaseException:
  traceback.print_exc();os._exit(70)
'''


def prepare(base_config,output):
    runtime=json.loads(Path(base_config).read_text());output=Path(output).resolve()
    if not output.is_relative_to(Path('/aaa/fionafyang/buddy1')):raise ValueError('CEPH_REQUIRED')
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);boot=output/'bootstrap';boot.mkdir()
    source=Path(__file__).resolve().parents[1]/'src/mechet/route_package_metadata.py'
    helper=boot/'route_package_metadata.py';shutil.copyfile(source,helper)
    spec=importlib.util.spec_from_file_location('route_package_index_builder',helper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    site=Path(runtime['python']).parent.parent/'lib/python3.11/site-packages'
    print(json.dumps(dict(event='package-metadata-index-build-start',site=str(site))),flush=True)
    binding=module.build_package_index(site,output/'package_metadata_index.json')
    payload=json.loads(Path(binding['path']).read_text())
    # Full native parity, scoped to exactly the actual immutable runtime.
    distributions=list(metadata.distributions(path=[str(site)]))
    with patch.object(metadata,'distributions',lambda:iter(distributions)):
        expected=metadata.packages_distributions()
    if expected!=payload['mapping']:raise ValueError('NATIVE_FULL_PACKAGE_MAPPING_MISMATCH')
    (boot/'sitecustomize.py').write_text(BOOT)
    manifest=json.loads(Path(runtime['manifest']).read_text())
    manifest['files_sha256'].update(payload['inputs_sha256'])
    for path in (helper,boot/'sitecustomize.py',Path(binding['path'])):
        manifest['files_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.update(metadata_mapping_native_parity=True,
                    metadata_distribution_count=binding['distribution_count'])
    target=output/'runtime_manifest.json';target.write_text(json.dumps(manifest,indent=2)+'\n')
    runtime.update(manifest=str(target),bootstrap=str(boot),metadata_helper=str(helper),metadata_index=binding)
    (output/'runtime_config.json').write_text(json.dumps(runtime,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',native_mapping_equal=True,
        distributions=len(distributions),config=str(output/'runtime_config.json'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base-config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    prepare(args.base_config,args.output)
