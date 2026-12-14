"""Bind a source bundle into a new immutable bootstrap overlay on Ceph."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare(base_config,bundle_binding,output):
    runtime=json.loads(Path(base_config).read_text());binding=json.loads(Path(bundle_binding).read_text())
    site=(Path(runtime['python']).parent.parent/'lib/python3.11/site-packages').resolve()
    if binding['site_root']!=str(site) or sha(binding['path'])!=binding['sha256']:
        raise ValueError('SOURCE_BUNDLE_BUILD_BINDING')
    output=Path(output).resolve()
    if not output.is_relative_to(Path('/aaa/fionafyang/buddy1')):raise ValueError('CEPH_REQUIRED')
    output.mkdir(exist_ok=False);boot=output/'bootstrap';boot.mkdir()
    source=Path(__file__).resolve().parents[1]/'src/mechet/route_source_bundle.py'
    helper=boot/'route_source_bundle.py';shutil.copyfile(source,helper)
    metadata_helper=boot/'route_package_metadata.py'
    shutil.copyfile(source.with_name('route_package_metadata.py'),metadata_helper)
    original=(Path(runtime['bootstrap'])/'sitecustomize.py').read_text()
    needle="  packages=load('route_cached_package_metadata',runtime['metadata_helper'])"
    if original.count(needle)!=1:raise ValueError('METADATA_BOOTSTRAP_LAYOUT_CHANGED')
    replacement="""  sys.path[:]=[p for p in sys.path if os.path.abspath(p)!=os.path.abspath(runtime['bootstrap'])]
  source_cache=load('route_immutable_source_bundle',runtime['source_bundle_helper'])
  _source_finder=source_cache.install_bundle(runtime['source_bundle'])
  print(json.dumps(dict(event='route-source-bundle-ready',files=_source_finder.payload['files'],unix=time.time())),file=sys.stderr,flush=True)
"""+needle+"\n  _entry_cache=packages.cached_entry_points(runtime['metadata_index']['site_root']);_entry_cache.__enter__()\n  print(json.dumps(dict(event='route-entry-points-ready',unix=time.time())),file=sys.stderr,flush=True)"
    target=boot/'sitecustomize.py';target.write_text(original.replace(needle,replacement))
    manifest=json.loads(Path(runtime['manifest']).read_text())
    for path in (helper,metadata_helper,target,Path(binding['path'])):
        manifest['files_sha256'][str(path.resolve())]=sha(path)
    if 'directory_inventory' in binding:
        inventory=binding['directory_inventory'];path=Path(inventory['path'])
        if sha(path)!=inventory['sha256']:raise ValueError('DIRECTORY_INVENTORY_BUILD_HASH')
        manifest['files_sha256'][str(path.resolve())]=inventory['sha256']
    manifest.update(exact_installed_source_bundle=True,source_bundle_files=binding['files'])
    bound=output/'runtime_manifest.json';bound.write_text(json.dumps(manifest,indent=2)+'\n')
    runtime.update(manifest=str(bound),bootstrap=str(boot),source_bundle_helper=str(helper),source_bundle=binding,
                   metadata_helper=str(metadata_helper),execution_profile='eager_triton_v1')
    config=output/'runtime_config.json';config.write_text(json.dumps(runtime,indent=2)+'\n')
    print(json.dumps(dict(status='BOUND',source_files=binding['files'],config=str(config))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base-config','bundle-binding','output'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args();prepare(args.base_config,args.bundle_binding,args.output)
