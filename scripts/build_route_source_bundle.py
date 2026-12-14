"""Build an immutable, exact-byte source archive on Ceph; no model imports."""
import argparse
import importlib.util
import json
from pathlib import Path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--site',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    helper=Path(__file__).resolve().parents[1]/'src/mechet/route_source_bundle.py'
    spec=importlib.util.spec_from_file_location('source_bundle_builder',helper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    print(json.dumps(dict(event='source-bundle-build-start',site=str(args.site))),flush=True)
    result=module.build_bundle(args.site,args.output)
    args.output.with_suffix('.binding.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',**result)),flush=True)
