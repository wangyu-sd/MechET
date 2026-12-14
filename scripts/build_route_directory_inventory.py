"""Freeze directory names and audit every source lookup against the old loader."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def methods(path):
    result={}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node,ast.ClassDef):
            for child in node.body:
                if isinstance(child,ast.FunctionDef):
                    result[node.name+'.'+child.name]=ast.dump(child,include_attributes=False)
    return result


def build(binding_path,old_helper,output):
    started=time.monotonic();output=Path(output).resolve()
    if not output.is_relative_to(Path('/aaa/fionafyang/buddy1').resolve()):
        raise ValueError('DIRECTORY_INVENTORY_REQUIRES_CEPH')
    output.mkdir(exist_ok=False)
    new_helper=Path(__file__).resolve().parents[1]/'src/mechet/route_source_bundle.py'
    old=load('previous_bundle_predicate',old_helper);new=load('inventory_bundle_predicate',new_helper)
    before,after=methods(old_helper),methods(new_helper)
    checked=['_Source.get_data','_Source.get_code','_Source.exec_module',
        'BundleFinder.find_spec','BundleFinder._source_unambiguous','BundleFinder.index_loaded_modules']
    if any(before[name]!=after[name] for name in checked):raise ValueError('IMPORT_COMPUTE_OR_PRECEDENCE_CHANGED')
    binding=json.loads(Path(binding_path).read_text())
    inventory=new.build_directory_inventory(binding,output/'directory_inventory.json')
    updated=dict(binding,directory_inventory=inventory)
    (output/'source.binding.json').write_text(json.dumps(updated,indent=2)+'\n')
    raw=Path(binding['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('SOURCE_ARCHIVE_CHANGED')
    original=old.BundleFinder(raw,binding);indexed=new.BundleFinder(raw,updated)
    try:
        groups={}
        for name,row in original.payload['modules'].items():
            if row['kind']=='source':groups.setdefault(os.path.dirname(row['path']),[]).append((name,row))
        def compare(item):
            _,rows=item;mismatches=[]
            for name,row in rows:
                if original._source_unambiguous(row)!=indexed._source_unambiguous(row):mismatches.append(name)
            return len(rows),mismatches
        with ThreadPoolExecutor(max_workers=16) as pool:rows=list(pool.map(compare,groups.items()))
        mismatches=[name for _,names in rows for name in names]
        if mismatches:raise ValueError('IMPORT_LOOKUP_NOT_EQUIVALENT:'+str(mismatches[:10]))
        audit=dict(status='COMPLETE_NATIVE_IMPORT_LOOKUP_EQUIVALENCE_PASS',
            scope='immutable_site_directory_IO_only_not_GPU_numerical_or_chemistry_result',
            source_archive_sha256=binding['sha256'],site_root=binding['site_root'],
            inventory=inventory,source_rows_compared=sum(n for n,_ in rows),
            complete_directory_name_sets_compared=len(groups),lookup_mismatches=0,
            unchanged_method_asts=checked,previous_helper=str(old_helper),previous_helper_sha256=sha(old_helper),
            new_helper=str(new_helper),new_helper_sha256=sha(new_helper),
            immutable_installed_tree_required=True,elapsed_seconds=time.monotonic()-started)
        (output/'equivalence_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        print(json.dumps(audit),flush=True)
    finally:original.close();indexed.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle-binding','old-helper','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();build(args.bundle_binding,args.old_helper,args.output)
