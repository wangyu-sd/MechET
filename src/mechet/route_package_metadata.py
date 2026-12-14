"""Exact immutable-runtime cache for Python's package/distribution discovery."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import threading
import functools

_LOCK=threading.RLock()


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_package_index(site,output,*,workers=16):
    site=Path(site).resolve(strict=True);output=Path(output).resolve()
    distributions=list(metadata.distributions(path=[str(site)]))
    def collect(dist):
        folder=Path(dist._path).resolve()
        if folder.parent!=site:raise ValueError('PACKAGE_METADATA_PATH_ESCAPE')
        inputs={str(folder/name):_sha(folder/name) for name in ('METADATA','RECORD','top_level.txt')
                if (folder/name).is_file()}
        # These are the SAME native helpers used by packages_distributions().
        packages=list(metadata._top_level_declared(dist) or metadata._top_level_inferred(dist))
        name=dist.metadata['Name']
        if not isinstance(name,str) or not name:raise ValueError('PACKAGE_DISTRIBUTION_NAME_MISSING')
        if any(_sha(path)!=digest for path,digest in inputs.items()):
            raise ValueError('PACKAGE_METADATA_CHANGED_DURING_BUILD')
        return packages,name,inputs
    with ThreadPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(collect,distributions))
    mapping={};inputs={}
    for packages,name,files in rows:
        for package in packages:mapping.setdefault(package,[]).append(name)
        inputs.update(files)
    payload=dict(schema=1,site_root=str(site),python_version=list(sys.version_info[:3]),
        distribution_count=len(distributions),mapping=mapping,inputs_sha256=inputs)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as writer:
        json.dump(payload,writer,sort_keys=True);writer.write('\n');writer.flush();os.fsync(writer.fileno())
    return dict(path=str(output),sha256=_sha(output),site_root=str(site),
                distribution_count=len(distributions))


@contextmanager
def cached_package_index(binding):
    """Only within this immutable site; restore the native API even on failure."""
    path=Path(binding['path']);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('PACKAGE_INDEX_HASH_MISMATCH')
    payload=json.loads(raw)
    if (payload.get('schema')!=1 or payload.get('python_version')!=list(sys.version_info[:3])
            or payload.get('site_root')!=binding['site_root']
            or payload.get('distribution_count')!=binding['distribution_count']):
        raise ValueError('PACKAGE_INDEX_BINDING_MISMATCH')
    active={str(Path(p).resolve()) for p in sys.path
            if Path(p).name in ('site-packages','dist-packages')
            or os.path.abspath(p)==payload['site_root']}
    if active!={payload['site_root']}:raise ValueError('PACKAGE_INDEX_ACTIVE_RUNTIME_MISMATCH')
    mapping=payload['mapping']
    if not isinstance(mapping,dict) or any(not isinstance(k,str) or not isinstance(v,list)
            or any(not isinstance(n,str) or not n for n in v) for k,v in mapping.items()):
        raise ValueError('PACKAGE_INDEX_MAPPING_INVALID')
    with _LOCK:
        original=metadata.packages_distributions
        metadata.packages_distributions=lambda:{key:list(names) for key,names in mapping.items()}
        try:yield
        finally:metadata.packages_distributions=original


@contextmanager
def cached_entry_points(site,*,workers=16):
    """Memoize native entry-point objects for this immutable Python3.11 runtime.

    Distribution reads overlap, but ordering/deduplication and result types use
    the same native properties/classes as importlib.metadata.entry_points().
    Changes to search paths or distribution finders trigger a fresh collection.
    """
    site=str(Path(site).resolve())
    active={str(Path(p).resolve()) for p in sys.path if isinstance(p,str) and
            (Path(p).name in ('site-packages','dist-packages') or os.path.abspath(p)==site)}
    if active!={site}:raise ValueError('ENTRY_POINTS_ACTIVE_SITE_MISMATCH')
    if sys.version_info[:2]!=(3,11):raise ValueError('ENTRY_POINTS_REQUIRE_PYTHON311')
    if not 1<=workers<=16:raise ValueError('ENTRY_POINTS_WORKER_LIMIT')
    def signature():
        return (tuple(sys.path),tuple(id(f) for f in sys.meta_path if hasattr(f,'find_distributions')))
    def collect():
        distributions=list(metadata.distributions())
        # Native metadata.entry_points deduplicates before reading properties;
        # a shadowed distribution may even have malformed entry-point metadata.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            names=list(pool.map(lambda dist:dist._normalized_name,distributions))
            seen=set();selected=[]
            for name,dist in zip(names,distributions):
                if name not in seen:seen.add(name);selected.append(dist)
            rows=list(pool.map(lambda dist:tuple(dist.entry_points),selected))
        return tuple(point for entries in rows for point in entries)
    state=[signature(),collect()];lock=threading.RLock();original=metadata.entry_points
    @functools.wraps(original)
    def cached(**params):
        with lock:
            current=signature()
            if current!=state[0]:state[:]=[current,collect()]
            points=state[1]
        # A fresh native container prevents one caller mutating another's view.
        return metadata.SelectableGroups.load(points).select(**params)
    with _LOCK:metadata.entry_points=cached
    try:yield
    finally:
        with _LOCK:metadata.entry_points=original
