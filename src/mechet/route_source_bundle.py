"""Exact installed Python bytes via standard importlib loaders and one Ceph ZIP."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import importlib.abc
import importlib.machinery as machinery
import importlib.util
import inspect
import io
import json
import linecache
import os
from pathlib import Path, PurePosixPath
import sys
import types
import zipfile


def _module(relative):
    parts=relative.split('/')
    if '__pycache__' in parts:return None
    leaf=parts[-1];kind=None
    for suffix in machinery.EXTENSION_SUFFIXES:
        if leaf.endswith(suffix):leaf=leaf[:-len(suffix)];kind='extension';break
    if kind is None:
        if leaf.endswith('.py'):leaf=leaf[:-3];kind='source'
        elif leaf.endswith('.pyc'):leaf=leaf[:-4];kind='bytecode'
        else:return None
    package=leaf=='__init__'
    names=parts[:-1] if package else parts[:-1]+[leaf]
    if not names or not all(p.isidentifier() for p in names):return None
    return '.'.join(names),kind,package


def build_bundle(site,output,*,workers=16):
    site=Path(site).resolve(strict=True);output=Path(output).resolve()
    shared=Path('/aaa/fionafyang/buddy1').resolve()
    if not site.is_relative_to(shared) or not output.is_relative_to(shared):
        raise ValueError('SOURCE_BUNDLE_REQUIRES_CEPH')
    if not 1<=workers<=16:raise ValueError('SOURCE_BUNDLE_WORKER_LIMIT')
    modules={};namespace=set();source_bytes=0;files=0
    def scan(path):
        children=[];rows=[]
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_symlink():continue
                if entry.is_dir(follow_symlinks=False):
                    if entry.name.isidentifier() and entry.name!='__pycache__':
                        children.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    relative=os.path.relpath(entry.path,site)
                    parsed=_module(relative)
                    if parsed is not None:
                        data=Path(entry.path).read_bytes() if parsed[1]!='extension' else None
                        rows.append((relative,parsed,data))
        return children,rows
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        todo=deque([str(site)])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending=set()
            while todo or pending:
                while todo and len(pending)<workers*2:pending.add(pool.submit(scan,todo.popleft()))
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.remove(future);children,rows=future.result();todo.extend(children)
                    namespace.update(os.path.relpath(p,site).replace('/','.') for p in children)
                    for relative,(name,kind,package),data in rows:
                        if data is not None:
                            archive.writestr('files/'+relative,data);source_bytes+=len(data);files+=1
                        priority=(not package,{'extension':0,'source':1,'bytecode':2}[kind])
                        prior=modules.get(name)
                        if prior is None or priority<tuple(prior['priority']):
                            modules[name]=dict(path=relative,kind=kind,package=package,priority=priority)
        payload=dict(schema=1,site_root=str(site),python_version=list(sys.version_info[:3]),
                     modules=modules,namespaces=sorted(namespace),files=files,source_bytes=source_bytes)
        archive.writestr('index.json',json.dumps(payload,sort_keys=True))
    with output.open('xb') as writer:
        writer.write(buffer.getbuffer());writer.flush();os.fsync(writer.fileno())
    buffer.close()
    return dict(path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                site_root=str(site),files=files,source_bytes=source_bytes)


class _Source(machinery.SourceFileLoader):
    def __init__(self,name,path,finder):super().__init__(name,path);self.finder=finder
    def get_data(self,path):
        relative=os.path.relpath(path,self.finder.site)
        key='files/'+relative
        if key in self.finder.members:return self.finder.archive.read(key)
        return super().get_data(path)
    def get_code(self,fullname):
        raw=self.get_data(self.path)
        code=self.source_to_code(raw,self.path)
        lines=io.StringIO(importlib.util.decode_source(raw)).readlines()
        if lines and not lines[-1].endswith('\n'):lines[-1]+='\n'
        # Standard linecache representation for immutable loader-owned source.
        # mtime=None prevents checkcache from restatting the shared filesystem.
        linecache.cache[self.path]=(len(raw),None,lines,self.path)
        return code
    def exec_module(self,module):
        self.finder.index_loaded_modules()
        return super().exec_module(module)


class BundleFinder(importlib.abc.MetaPathFinder):
    def __init__(self,raw,binding):
        self.buffer=io.BytesIO(raw);self.archive=zipfile.ZipFile(self.buffer)
        self.members=set(self.archive.namelist());self.payload=json.loads(self.archive.read('index.json'))
        self.site=binding['site_root']
        p=self.payload
        if (p.get('schema')!=1 or p.get('site_root')!=self.site
                or p.get('python_version')!=list(sys.version_info[:3])):
            raise ValueError('SOURCE_BUNDLE_BINDING')
        for name,row in p['modules'].items():
            path=PurePosixPath(row['path'])
            if (not all(n.isidentifier() for n in name.split('.')) or path.is_absolute()
                    or '..' in path.parts or row['kind'] not in ('source','extension','bytecode')
                    or _module(str(path))!=(name,row['kind'],row['package'])):
                raise ValueError('SOURCE_BUNDLE_INVALID_MODULE_PATH')
            if row['kind']!='extension' and 'files/'+str(path) not in self.members:
                raise ValueError('SOURCE_BUNDLE_MISSING_MEMBER')
        self.namespaces=set(p['namespaces'])
        self.origins={os.path.join(self.site,row['path']) for row in p['modules'].values()
                      if row['kind'] in ('source','extension')}
        self.directories={}
        stdlib=os.path.dirname(os.__file__)
        self.standard_prefixes={os.path.abspath(stdlib),os.path.join(stdlib,'lib-dynload'),
            os.path.join(os.path.dirname(stdlib),f'python{sys.version_info.major}{sys.version_info.minor}.zip')}
        inventory=binding.get('directory_inventory')
        if inventory is not None:
            path=Path(inventory['path']).resolve(strict=True)
            if not path.is_relative_to(Path('/aaa/fionafyang/buddy1').resolve()):
                raise ValueError('DIRECTORY_INVENTORY_REQUIRES_CEPH')
            raw_inventory=path.read_bytes()
            if hashlib.sha256(raw_inventory).hexdigest()!=inventory['sha256']:
                raise ValueError('DIRECTORY_INVENTORY_HASH')
            data=json.loads(raw_inventory)
            if (data.get('schema')!=1 or data.get('site_root')!=self.site
                    or inventory.get('site_root')!=self.site
                    or data.get('python_version')!=list(sys.version_info[:3])
                    or data.get('archive_sha256')!=binding['sha256']
                    or inventory.get('archive_sha256')!=binding['sha256']):
                raise ValueError('DIRECTORY_INVENTORY_BINDING')
            entries=data.get('directory_entries')
            parents={os.path.dirname(row['path']) for row in p['modules'].values()
                     if row['kind']=='source'}
            if not isinstance(entries,dict) or set(entries)!=parents:
                raise ValueError('DIRECTORY_INVENTORY_COVERAGE')
            for relative,names in entries.items():
                parent=PurePosixPath(relative)
                if (parent.is_absolute() or '..' in parent.parts or not isinstance(names,list)
                        or any(not isinstance(n,str) or n in ('','.','..') or '/' in n or '\\' in n or '\0' in n
                               for n in names) or len(names)!=len(set(names))):
                    raise ValueError('DIRECTORY_INVENTORY_INVALID_NAMES')
                self.directories[self.site if not relative else os.path.join(self.site,relative)]=set(names)
            if any(os.path.basename(row['path']) not in entries[os.path.dirname(row['path'])]
                   for row in p['modules'].values() if row['kind']=='source'):
                raise ValueError('DIRECTORY_INVENTORY_SOURCE_MISSING')
    def index_loaded_modules(self):
        # CPython3.11 inspect builds these same maps, but realpaths every new
        # module. Frozen indexed origins have no symlink traversal (builder and
        # canonical site binding), so their realpath is already known exactly.
        # Include native modules loaded since the preceding source import.
        if sys.version_info[:2]!=(3,11):return
        for name,module in tuple(sys.modules.items()):
            if not isinstance(module,types.ModuleType):continue
            path=module.__dict__.get('__file__')
            if not isinstance(path,str) or path not in self.origins:continue
            if inspect._filesbymodname.get(name)==path:continue
            inspect._filesbymodname[name]=path
            inspect.modulesbyfile[path]=module.__dict__.get('__name__',name)
    def _source_unambiguous(self,row):
        origin=os.path.join(self.site,row['path']);parent=os.path.dirname(origin)
        if parent not in self.directories:
            try:
                with os.scandir(parent) as entries:
                    self.directories[parent]={e.name for e in entries}
            except OSError:return False
        entries=self.directories[parent];leaf=os.path.basename(origin)
        # The archive was built only from regular files in this immutable site.
        # Directory names suffice for conflict checks; statting every sibling
        # would recreate the metadata storm this loader is meant to avoid.
        if leaf not in entries:return False
        stem='__init__' if row['package'] else leaf.rsplit('.',1)[0]
        if any(stem+s in entries and stem+s!=leaf for s in
               machinery.EXTENSION_SUFFIXES+machinery.SOURCE_SUFFIXES+machinery.BYTECODE_SUFFIXES):
            return False
        # A package/namespace directory or symlink can precede a same-name .py.
        if not row['package'] and stem in entries:return False
        return True
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in sys.stdlib_module_names:return None
        if path is not None:
            expected=os.path.join(self.site,*fullname.split('.')[:-1])
            paths=[os.path.abspath(p) for p in path if isinstance(p,str)]
            if not paths or paths[0]!=expected:return None
        else:
            paths=[os.path.abspath(p) for p in sys.path if isinstance(p,str)]
            if self.site not in paths:return None
            if any(p not in self.standard_prefixes for p in paths[:paths.index(self.site)]):return None
        row=self.payload['modules'].get(fullname)
        if row is None:return None
        if row['kind']!='source' or not self._source_unambiguous(row):
            # Let native lookup preserve extension suffix, symlink and package
            # precedence in ambiguous layouts rather than guessing from scandir.
            return None
        origin=os.path.join(self.site,row['path'])
        loader=_Source(fullname,origin,self)
        locations=[os.path.dirname(origin)] if row['package'] else None
        return importlib.util.spec_from_file_location(fullname,origin,loader=loader,
                                                     submodule_search_locations=locations)
    def close(self):
        if self in sys.meta_path:sys.meta_path.remove(self)
        self.archive.close();self.buffer.close()


def install_bundle(binding):
    site=Path(binding['site_root']).resolve(strict=True)
    expected={str(site)}
    additional=binding.get('additional_active_sites',[])
    if not isinstance(additional,list):raise ValueError('SOURCE_BUNDLE_ADDITIONAL_ACTIVE_SITES')
    for root in additional:
        if not isinstance(root,str) or any(c in root for c in '*?[]'):
            raise ValueError('SOURCE_BUNDLE_ADDITIONAL_ACTIVE_SITES')
        path=Path(root)
        try:
            canonical=path.resolve(strict=True)
        except (OSError,ValueError,RuntimeError) as error:
            raise ValueError('SOURCE_BUNDLE_ADDITIONAL_ACTIVE_SITES') from error
        if (not path.is_absolute() or root!=str(canonical) or not canonical.is_dir()
                or canonical.name not in ('site-packages','dist-packages')
                or root in expected):
            raise ValueError('SOURCE_BUNDLE_ADDITIONAL_ACTIVE_SITES')
        expected.add(root)
    active={str(Path(p).resolve()) for p in sys.path if isinstance(p,str) and
            (Path(p).name in ('site-packages','dist-packages') or os.path.abspath(p)==str(site))}
    if active!=expected:raise ValueError('SOURCE_BUNDLE_ACTIVE_SITE_MISMATCH')
    raw=Path(binding['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('SOURCE_BUNDLE_HASH_MISMATCH')
    finder=BundleFinder(raw,binding)
    index=next((i for i,f in enumerate(sys.meta_path) if f is machinery.PathFinder),len(sys.meta_path))
    sys.meta_path.insert(index,finder)
    return finder


def build_directory_inventory(binding,output,*,workers=16):
    """Snapshot complete native scandir name sets for this immutable archive."""
    output=Path(output).resolve()
    if not output.is_relative_to(Path('/aaa/fionafyang/buddy1').resolve()):
        raise ValueError('DIRECTORY_INVENTORY_REQUIRES_CEPH')
    if not 1<=workers<=16:raise ValueError('DIRECTORY_INVENTORY_WORKER_LIMIT')
    raw=Path(binding['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('SOURCE_BUNDLE_HASH_MISMATCH')
    finder=BundleFinder(raw,{k:v for k,v in binding.items() if k!='directory_inventory'})
    try:
        parents=sorted({os.path.dirname(row['path']) for row in finder.payload['modules'].values()
                        if row['kind']=='source'})
        def scan(relative):
            with os.scandir(os.path.join(finder.site,relative)) as entries:
                return relative,sorted(entry.name for entry in entries)
        with ThreadPoolExecutor(max_workers=workers) as pool:entries=dict(pool.map(scan,parents))
        payload=dict(schema=1,site_root=finder.site,python_version=list(sys.version_info[:3]),
                     archive_sha256=binding['sha256'],directory_entries=entries)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as writer:
            json.dump(payload,writer,sort_keys=True);writer.write('\n');writer.flush();os.fsync(writer.fileno())
        return dict(path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    site_root=finder.site,archive_sha256=binding['sha256'],directory_count=len(entries))
    finally:finder.close()
