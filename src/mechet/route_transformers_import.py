"""Cache the pinned Transformers registry and source locations without tree walks.

Preparation verifies RECORD and snapshots Python sources once. Workers validate
the bound index and provenance headers, then reuse native-parser results and
stock SourceFileLoaders. In-process file finders avoid impossible ABI probes and
repeated root-directory stats. Native extension precedence is preserved. Shared
installed files remain unchanged and must stay immutable for the condition.
Only standard-library dependencies are needed, including when copied standalone.
"""
from __future__ import annotations

import base64
import ast
import __future__
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import csv
import hashlib
import importlib
import importlib.util
import importlib.machinery
import io
import json
import functools
import os
from pathlib import Path, PurePosixPath
import threading
import sys


_IMPORT_LOCK = threading.RLock()
_PATTERN = 'image_processing_*.py'
_SCHEMA = 1


def _structure_records(data, all_sources=False):
    records = {}
    for row in csv.reader(io.StringIO(data.decode('utf-8'))):
        if not row or not row[0].startswith('transformers/'):
            continue
        name = _relative(row[0]).as_posix().removeprefix('transformers/')
        if (all_sources and name.endswith('.py') and '__pycache__' not in PurePosixPath(name).parts
                or name in ('__init__.py', 'utils/import_utils.py') or (
                name.startswith('models/') and name.endswith('.py')
                and '__pycache__' not in PurePosixPath(name).parts)):
            if len(row) != 3 or name in records:
                raise ValueError('Invalid or duplicate structure RECORD path')
            records[name] = (row[1], row[2])
    return records


def _check_source(name, data, record):
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
    if record != ('sha256=' + encoded, str(len(data))):
        raise ValueError('Transformers RECORD source hash/size mismatch: ' + name)
    return _digest(data)


def _encode_structure(value):
    if isinstance(value, dict):
        return ['dict', [[_encode_structure(k), _encode_structure(v)] for k, v in value.items()]]
    if isinstance(value, (set, frozenset)):
        return ['frozenset' if isinstance(value, frozenset) else 'set', sorted(value)]
    if isinstance(value, str):
        return ['str', value]
    raise ValueError('Unsupported native import structure value')


def _decode_structure(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError('Invalid cached model structure')
    kind, data = value
    if kind == 'str' and isinstance(data, str):
        return data
    if kind in ('set', 'frozenset') and isinstance(data, list) and all(isinstance(x, str) for x in data):
        return frozenset(data) if kind == 'frozenset' else set(data)
    if kind == 'dict' and isinstance(data, list):
        result = {}
        for key, item in data:
            key = _decode_structure(key)
            if not isinstance(key, (str, frozenset)) or key in result:
                raise ValueError('Invalid cached model structure key')
            result[key] = _decode_structure(item)
        return result
    raise ValueError('Invalid cached model structure')


def _native_parser(data, filename, opener=None):
    """Execute only the installed pure parser, without importing Transformers.

    An unbounded build-time cache permits parallel subtree construction without
    the upstream LRU128 evicting earlier architectures before the root lookup.
    The parser bodies and backend rules are the installed, RECORD-verified code.
    """
    names = {'fetch__all__', 'create_import_structure_from_path',
             'spread_import_structure', 'define_import_structure'}
    nodes = [n for n in ast.parse(data, filename=filename).body
             if isinstance(n, ast.FunctionDef) and n.name in names
             or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                 and t.id == 'BASE_FILE_REQUIREMENTS' for t in n.targets)]
    if len(nodes) != 5:
        raise ValueError('Pinned Transformers structure parser required')
    namespace = dict(os=os, lru_cache=functools.cache)
    if opener is not None:
        namespace['open'] = opener
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def _build_model_structure(package, record_bytes):
    records = _structure_records(record_bytes, all_sources=True)
    contents = {}
    directory_entries = {}

    def scan(directory):
        children, sources, names = [], {}, []
        with os.scandir(directory) as entries:
            for entry in entries:
                names.append(entry.name)
                if entry.name == '__pycache__':
                    continue
                if entry.is_symlink():
                    raise ValueError('Model inventory symlink path escape: ' + entry.path)
                if entry.is_dir():
                    children.append(entry.path)
                elif entry.name.endswith('.py'):
                    sources[entry.path] = Path(entry.path).read_bytes()
        return directory, children, sources, names

    models = str(package / 'models')
    # Directory discovery and source reads are bounded and happen only at build.
    with ThreadPoolExecutor(max_workers=16) as pool:
        pending = {pool.submit(scan, str(package))}
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                directory, children, sources, names = future.result()
                contents.update(sources)
                relative = '' if directory == str(package) else str(Path(directory).relative_to(package))
                directory_entries[relative] = names
                pending.update(pool.submit(scan, child) for child in children)
    observed = {str(Path(name).relative_to(package)) for name in contents}
    expected = set(records)
    if observed != expected:
        raise ValueError('Transformers model structure inventory/RECORD mismatch')
    for name in ('__init__.py', 'utils/import_utils.py'):
        contents[str(package / name)] = (package / name).read_bytes()
    hashes = {str(Path(name).relative_to(package)):
              _check_source(str(Path(name).relative_to(package)), data,
                            records[str(Path(name).relative_to(package))])
              for name, data in contents.items()}

    def source_open(name, mode='r', encoding=None):
        # The native parser reads verified sources from this build's RAM only.
        if mode != 'r' or encoding not in (None, 'utf-8'):
            raise ValueError('Unsupported structure parser source read')
        return io.StringIO(contents[os.fspath(name)].decode('utf-8'))

    utils = str(package / 'utils/import_utils.py')
    native = _native_parser(contents[utils], utils, source_open)
    create = native['create_import_structure_from_path']
    with os.scandir(models) as entries:
        children = [entry.path for entry in entries if entry.name != '__pycache__' and entry.is_dir()]
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(create, children))
    tree = create(models)
    return dict(tree=_encode_structure(tree), source_sha256=hashes,
                source_index_version=1, directory_entries=directory_entries), hashes


def _validate_model_structure(payload, record_bytes):
    cache = payload.get('model_structure')
    if cache is None:
        return
    version = cache.get('source_index_version')
    if version not in (None, 1):
        raise ValueError('Unsupported source import index version')
    records = _structure_records(record_bytes, all_sources=version == 1)
    hashes = cache['source_sha256']
    if set(hashes) != set(records):
        raise ValueError('Cached model structure inventory/RECORD mismatch')
    for name, digest in hashes.items():
        encoded = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip('=')
        if records[name][0] != 'sha256=' + encoded:
            raise ValueError('Cached model structure RECORD hash mismatch')
    package = Path(payload['package_root'])
    for name in ('utils/import_utils.py', 'models/__init__.py'):
        if _digest((package / name).read_bytes()) != hashes[name]:
            raise ValueError('Cached model structure source hash mismatch: ' + name)
    _decode_structure(cache['tree'])
    if version == 1:
        for directory, entries in cache['directory_entries'].items():
            if directory:
                _relative(directory)
            if not isinstance(entries, list):
                raise ValueError('Invalid source directory inventory')
            for name in entries:
                if len(_relative(name).parts) != 1:
                    raise ValueError('Invalid source directory entry')


_FILE_LOADERS = ((importlib.machinery.ExtensionFileLoader, importlib.machinery.EXTENSION_SUFFIXES),
                 (importlib.machinery.SourceFileLoader, importlib.machinery.SOURCE_SUFFIXES),
                 (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES))
_FILE_SUFFIXES = tuple(suffix for _, suffixes in _FILE_LOADERS for suffix in suffixes)


def _stock_file_finder(finder):
    loaders = [(suffix, loader) for loader, suffixes in _FILE_LOADERS for suffix in suffixes]
    return finder is None or (type(finder) is importlib.machinery.FileFinder
                              and finder._loaders == loaders)


class _StaticNegativeFinder(importlib.machinery.FileFinder):
    """Stock positive resolution; known misses need no filesystem request."""
    def __init__(self, path, entries):
        super().__init__(path, *_FILE_LOADERS)
        self._entry_names = set(entries)

    def find_spec(self, fullname, target=None):
        if self._entry_names is None:
            try:
                self._entry_names = set(os.listdir(self.path))
            except OSError:
                self._entry_names = set()
        name = fullname.rpartition('.')[2]
        if name not in self._entry_names and not any(name + suffix in self._entry_names for suffix in _FILE_SUFFIXES):
            return None
        return super().find_spec(fullname, target)

    def invalidate_caches(self):
        self._entry_names = None
        super().invalidate_caches()


class _IndexedSourceFinder(_StaticNegativeFinder):
    def __init__(self, path, entries, sources, binding):
        super().__init__(path, entries)
        self._sources = sources
        self._mechet_source_binding = binding

    def find_spec(self, fullname, target=None):
        entry = self._sources.get(fullname)
        if entry is not None:
            filename, is_package = entry
            loader = importlib.machinery.SourceFileLoader(fullname, filename)
            locations = [os.path.dirname(filename)] if is_package else None
            return importlib.util.spec_from_file_location(fullname, filename, loader=loader,
                                                         submodule_search_locations=locations)
        return super().find_spec(fullname, target)


def _install_source_finders(payload, cfg):
    cache = payload.get('model_structure', {})
    if cache.get('source_index_version') != 1:
        return
    package = Path(payload['package_root'])
    entries = cache['directory_entries']
    groups = {}
    for name in cache['source_sha256']:
        path = PurePosixPath(name)
        is_package = path.name == '__init__.py'
        source_dir = path.parent.as_posix()
        source_dir = '' if source_dir == '.' else source_dir
        names = entries.get(source_dir, [])
        stem = path.name[:-3]
        if any(stem + suffix in names for suffix in importlib.machinery.EXTENSION_SUFFIXES):
            continue  # Keep the interpreter's preference for native extensions.
        parts = path.parts[:-1] if is_package else (*path.parts[:-1], stem)
        fullname = '.'.join(('transformers', *parts))
        directory = source_dir.rpartition('/')[0] if is_package and source_dir else source_dir
        if is_package:
            lookup_path = package.parent if not source_dir else package / directory
        else:
            # A same-name package (including a native package) precedes a module.
            child = '/'.join((*path.parts[:-1], stem))
            if any('__init__' + suffix in entries.get(child, []) for suffix in _FILE_SUFFIXES):
                continue
            lookup_path = package / source_dir
        groups.setdefault(str(lookup_path), {})[fullname] = (str(package / name), is_package)
    binding = (payload['record_sha256'], _digest(json.dumps(cache, sort_keys=True).encode()))
    for directory, sources in groups.items():
        current = sys.path_importer_cache.get(directory)
        if getattr(current, '_mechet_source_binding', None) == binding:
            continue
        if not _stock_file_finder(current):
            continue  # Keep custom FileFinder subclasses and loader configurations.
        if directory == str(package.parent):
            names = os.listdir(directory)
        else:
            relative = Path(directory).relative_to(package).as_posix()
            names = entries['' if relative == '.' else relative]
        sys.path_importer_cache[directory] = _IndexedSourceFinder(directory, names, sources, binding)
    # Limit miss caching to caller-owned immutable import roots, never other projects.
    roots = [str(package.parent), str(package.parent.parent / 'rdkit'),
             str(Path(cfg['transformers_import_index']['path']).parent)]
    if cfg.get('code_root'):
        roots += [cfg['code_root'], str(Path(cfg['code_root']) / 'src')]
    active = {os.path.abspath(p or os.curdir) for p in sys.path}
    for root in roots:
        if root not in active:
            continue
        current = sys.path_importer_cache.get(root)
        if isinstance(current, _StaticNegativeFinder):
            continue
        if not _stock_file_finder(current):
            continue
        try:
            names = os.listdir(root)
        except OSError:
            continue  # Stock PathFinder also skips missing/inaccessible optional roots.
        sys.path_importer_cache[root] = _StaticNegativeFinder(root, names)


def _install_structure_lookup(module, payload):
    expected = str(Path(payload['package_root']) / 'utils/import_utils.py')
    if str(Path(module.__file__).resolve()) != expected:
        raise ValueError('Transformers import_utils origin mismatch')
    cache = payload['model_structure']
    binding = (payload['package_root'], payload['record_sha256'],
               _digest(json.dumps(cache, sort_keys=True).encode()))
    previous = getattr(module.create_import_structure_from_path, '_mechet_structure_binding', None)
    if previous is not None:
        if previous != binding:
            raise ValueError('Conflicting cached model structure binding')
        return
    trees = {}
    def walk(path, node):
        if not isinstance(node, dict):
            raise ValueError('Invalid cached model structure directory')
        trees[path] = node
        for key, value in node.items():
            if isinstance(key, str):
                _relative(key)
                if '/' in key:
                    raise ValueError('Invalid cached model directory path')
                walk(path + '/' + key, value)
    models = str(Path(payload['package_root']) / 'models')
    walk(models, _decode_structure(cache['tree']))
    original = module.create_import_structure_from_path
    files = {str(Path(payload['package_root']) / name) for name in cache['source_sha256']}
    @functools.wraps(original)
    def lookup(path):
        normalized = os.path.abspath(os.path.normpath(os.fspath(path)))
        if normalized != models and not normalized.startswith(models + '/'):
            return original(path)
        directory = os.path.dirname(normalized) if normalized in files else normalized
        if directory not in trees:
            raise ValueError('Uncached model inventory path: ' + normalized)
        return copy.deepcopy(trees[directory])
    lookup._mechet_structure_binding = binding
    module.create_import_structure_from_path = lookup
    original_direct = module.direct_transformers_import
    @functools.wraps(original_direct)
    def direct(path, file='__init__.py'):
        if os.path.abspath(os.fspath(path)) != payload['package_root'] or file != '__init__.py':
            return original_direct(path, file)
        # processing_utils re-executes root init during PEFT imports. Preserve
        # that behavior while binding its second alias scan to the same index.
        with _IMPORT_LOCK:
            original_rglob = Path.rglob
            def aliases(path, pattern, *args, **kwargs):
                if str(path) == models and pattern == _PATTERN and not args and not kwargs:
                    return iter(Path(payload['package_root']) / p for p in payload['image_processing_paths'])
                return original_rglob(path, pattern, *args, **kwargs)
            try:
                Path.rglob = aliases
                return original_direct(path, file)
            finally:
                Path.rglob = original_rglob
    module.direct_transformers_import = direct


class _StructureFinder:
    """Patch the exact helper as it loads, before root __init__ starts discovery."""
    def __init__(self, payload):
        self.payload = payload

    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'transformers.utils.import_utils':
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        expected = str(Path(self.payload['package_root']) / 'utils/import_utils.py')
        if spec is None or spec.origin != expected:
            raise ValueError('Transformers import_utils loader origin mismatch')
        original = spec.loader
        payload = self.payload
        class Loader:
            def create_module(self, selected):
                return original.create_module(selected)
            def exec_module(self, module):
                original.exec_module(module)
                _install_structure_lookup(module, payload)
        spec.loader = Loader()
        return spec


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relative(value: str) -> PurePosixPath:
    if (not isinstance(value, str) or not value or '\\' in value or '\x00' in value
            or any(part in ('', '.', '..') for part in value.split('/'))):
        raise ValueError(f'Unsafe import-index relative path: {value!r}')
    path = PurePosixPath(value)
    if path.is_absolute() or ':' in value:
        raise ValueError(f'Unsafe import-index relative path: {value!r}')
    return path


def _canonical(value: str) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f'Import-index path must be absolute: {value!r}')
    path = Path(value)
    if str(path.resolve()) != value:
        raise ValueError(f'Import-index path must be canonical: {value!r}')
    return path


def _record_sources(data: bytes) -> dict[str, tuple[str, str]]:
    """Select only package sources; wheel script entries may legitimately use ../."""
    result = {}
    for row in csv.reader(io.StringIO(data.decode('utf-8'))):
        if not row:
            continue
        name = row[0]
        if not name.startswith('transformers/'):
            continue
        relative = _relative(name)
        if len(row) != 3:
            raise ValueError('Invalid Transformers RECORD row')
        parts = relative.parts
        if (len(parts) >= 3 and parts[1] == 'models'
                and PurePosixPath(parts[-1]).match(_PATTERN)) or name == 'transformers/__init__.py':
            local = PurePosixPath(*parts[1:]).as_posix()
            if local in result:
                raise ValueError(f'Duplicate import-index inventory path: {local}')
            result[local] = (row[1], row[2])
    if '__init__.py' not in result:
        raise ValueError('Transformers RECORD lacks __init__.py')
    return result


def _source_path(package: Path, relative: str) -> Path:
    candidate = package.joinpath(*_relative(relative).parts)
    if not candidate.resolve().is_relative_to(package):
        raise ValueError(f'Import-index source path escapes package: {relative}')
    return candidate


def _verified_source(package: Path, source: tuple[str, tuple[str, str]]) -> tuple[str, str]:
    relative, (record_hash, size) = source
    data = _source_path(package, relative).read_bytes()
    algorithm, separator, encoded = record_hash.partition('=')
    if not separator or algorithm != 'sha256':
        raise ValueError(f'Missing or unsupported RECORD hash for {relative}')
    actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode('ascii').rstrip('=')
    if actual != encoded or size != str(len(data)):
        raise ValueError(f'Transformers RECORD source hash/size mismatch: {relative}')
    return relative, _digest(data)


def build_import_index(runtime_root, output_path) -> dict:
    """Build once on caller-owned storage; accept a runtime dir or its parent.

    Returns the six path/hash fields to place under cfg['transformers_import_index'].
    The package is never modified. The output must be outside its installation.
    """
    root = Path(runtime_root).resolve(strict=True)
    site = root if (root / 'transformers/__init__.py').is_file() else root / 'runtime'
    package = (site / 'transformers').resolve(strict=True)
    if package.parent != site.resolve() or package.name != 'transformers':
        raise ValueError('Unsafe Transformers package root path')
    init = package / '__init__.py'
    records = sorted(site.glob('transformers-*.dist-info/RECORD'))
    if len(records) != 1:
        raise ValueError('Expected exactly one Transformers dist-info RECORD')
    record = records[0].resolve(strict=True)
    if record.parent.parent != package.parent:
        raise ValueError('Transformers RECORD path escapes installation')
    record_bytes = record.read_bytes()
    sources = _record_sources(record_bytes)
    paths = sorted(name for name in sources if name != '__init__.py')
    structure = None
    if 'utils/import_utils.py' in _structure_records(record_bytes):
        structure, source_hashes = _build_model_structure(package, record_bytes)
        discovered = sorted(name for name in source_hashes
                            if name.startswith('models/') and PurePosixPath(name).match(_PATTERN))
    else:
        # Legacy conditions/test installations retain their original schema.
        discovered = sorted(path.relative_to(package).as_posix()
                            for path in (package / 'models').rglob(_PATTERN))
        with ThreadPoolExecutor(max_workers=8) as pool:
            source_hashes = dict(pool.map(lambda item: _verified_source(package, item), sources.items()))
    if discovered != paths:
        raise ValueError('Transformers RECORD/rglob alias inventory mismatch')
    # Reads are bounded and only occur once while preparing the immutable runtime.
    init_hash = source_hashes['__init__.py']
    if _digest(init.read_bytes()) != init_hash or record.read_bytes() != record_bytes:
        raise ValueError('Transformers init/RECORD hash changed while building index')
    payload = {
        'schema_version': _SCHEMA,
        'package_root': str(package),
        'init_path': str(init),
        'init_sha256': init_hash,
        'record_path': str(record),
        'record_sha256': _digest(record_bytes),
        'image_processing_paths': paths,
        'source_sha256': source_hashes,
    }
    if structure is not None:
        payload['model_structure'] = structure
    output = Path(output_path).resolve()
    if output.is_relative_to(package.parent):
        raise ValueError('Import-index output path must be outside installed runtime')
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, indent=2) + '\n').encode('utf-8')
    # Exclusive creation prevents silently replacing another session's artifact.
    with output.open('xb') as handle:
        handle.write(encoded)
    return {
        'path': str(output), 'sha256': _digest(encoded),
        'init_path': str(init), 'init_sha256': init_hash,
        'record_path': str(record), 'record_sha256': _digest(record_bytes),
    }


def validate_import_index(cfg) -> dict | None:
    """Validate the index, RECORD and the installed parser/init provenance files.

    No directory scans or per-model source reads occur here. Missing configuration
    preserves the legacy import; an explicitly supplied invalid index fails closed.
    """
    if 'transformers_import_index' not in cfg:
        return None
    metadata = cfg['transformers_import_index']
    if not isinstance(metadata, dict):
        raise ValueError('Invalid Transformers import-index metadata')
    required = ('path', 'sha256', 'init_path', 'init_sha256', 'record_path', 'record_sha256')
    if any(not isinstance(metadata.get(key), str) or not metadata[key] for key in required):
        raise ValueError('Incomplete Transformers import-index metadata')
    index = _canonical(metadata['path'])
    encoded = index.read_bytes()
    if _digest(encoded) != metadata['sha256']:
        raise ValueError('Transformers import-index hash mismatch')
    payload = json.loads(encoded)
    if not isinstance(payload, dict) or payload.get('schema_version') != _SCHEMA:
        raise ValueError('Unsupported Transformers import-index schema')
    package = _canonical(payload.get('package_root'))
    if package.name != 'transformers':
        raise ValueError('Invalid Transformers package root path')
    for prefix in ('init', 'record'):
        for suffix in ('path', 'sha256'):
            field = f'{prefix}_{suffix}'
            if payload.get(field) != metadata[field]:
                raise ValueError(f'Transformers import-index bound {field} mismatch')
    init = _canonical(payload['init_path'])
    record = _canonical(payload['record_path'])
    if init != package / '__init__.py':
        raise ValueError('Transformers init origin/path mismatch')
    if (record.name != 'RECORD' or record.parent.parent != package.parent
            or not record.parent.name.startswith('transformers-')
            or not record.parent.name.endswith('.dist-info')):
        raise ValueError('Transformers RECORD origin/path mismatch')
    if _digest(init.read_bytes()) != payload['init_sha256']:
        raise ValueError('Transformers init hash mismatch')
    record_bytes = record.read_bytes()
    if _digest(record_bytes) != payload['record_sha256']:
        raise ValueError('Transformers RECORD hash mismatch')
    paths = payload.get('image_processing_paths')
    if not isinstance(paths, list):
        raise ValueError('Invalid Transformers alias inventory')
    for relative in paths:
        path = _relative(relative)
        if len(path.parts) < 2 or path.parts[0] != 'models' or not path.match(_PATTERN):
            raise ValueError('Invalid Transformers alias inventory path')
    sources = _record_sources(record_bytes)
    expected = sorted(name for name in sources if name != '__init__.py')
    if paths != expected:
        raise ValueError('Transformers import-index/RECORD alias inventory mismatch')
    _validate_model_structure(payload, record_bytes)
    return payload


def import_transformers_indexed(cfg):
    """Import the exact bound origin through the frozen registry/source index.

    Temporary alias and helper-loader hooks always restore. Bound registry/file
    finders remain in-process for later subpackages and direct root re-imports.
    """
    with _IMPORT_LOCK:
        payload = validate_import_index(cfg)
        if payload is None:
            return importlib.import_module('transformers')
        spec = importlib.util.find_spec('transformers')
        if spec is None or spec.origin is None or str(Path(spec.origin).resolve()) != payload['init_path']:
            raise ValueError('Transformers import origin does not match bound import index')
        _install_source_finders(payload, cfg)
        package = Path(payload['package_root'])
        models = package / 'models'
        paths = tuple(package.joinpath(*PurePosixPath(relative).parts)
                      for relative in payload['image_processing_paths'])
        original = Path.rglob
        finder = None
        if 'model_structure' in payload:
            existing = sys.modules.get('transformers.utils.import_utils')
            if existing is not None:
                _install_structure_lookup(existing, payload)
            finder = _StructureFinder(payload)

        def indexed_rglob(path, pattern, *args, **kwargs):
            if path == models and pattern == _PATTERN and not args and not kwargs:
                return iter(paths)
            return original(path, pattern, *args, **kwargs)

        try:
            Path.rglob = indexed_rglob
            if finder is not None:
                sys.meta_path.insert(0, finder)
            module = importlib.import_module('transformers')
        finally:
            Path.rglob = original
            if finder is not None and finder in sys.meta_path:
                sys.meta_path.remove(finder)
        if str(Path(module.__file__).resolve()) != payload['init_path']:
            raise ValueError('Imported Transformers origin does not match bound import index')
        return module
