"""Hash-bound FLA launch presets; no changes to the shared installed runtime."""
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys


PROFILE='l2norm_bt64_w4_v1'
AUTOTUNE_POLICY='forbid_runtime_search_w4s2_v2'
CONFIG_DIR='configs/runtime/route_fla_l2norm'
CONFIG_FILES=tuple(CONFIG_DIR+'/'+name+'.json' for name in
                   ('l2norm_fwd_kernel','l2norm_bwd_kernel'))
POLICY_FORWARD_CONFIG=CONFIG_DIR+'/layer_norm_gated_fwd_kernel.json'
POLICY_BACKWARD_CONFIG=CONFIG_DIR+'/layer_norm_gated_bwd_kernel.json'
POLICY_KERNEL_CONFIGS={
    'layer_norm_gated_fwd_kernel':POLICY_FORWARD_CONFIG,
    'layer_norm_gated_bwd_kernel':POLICY_BACKWARD_CONFIG,
}
LAUNCH_CONFIG=dict(kwargs={'BT':64},num_warps=4,num_stages=2)
_POLICY_AUTOTUNER_TYPE=None


def _safe_fallback_config(configs):
    if not configs:
        raise ValueError('FLA_AUTOTUNER_HAS_NO_LAUNCH_CONFIGS')
    def score(value):
        warps=int(getattr(value,'num_warps',4) or 4)
        stages=int(getattr(value,'num_stages',2) or 2)
        return (warps!=4,abs(warps-4),stages!=2,abs(stages-2))
    return min(configs,key=score)


def install_fla_no_search_fallback(module):
    """Use a deterministic reviewed candidate whenever no cache file matches."""
    cls=module.CachedAutotuner
    if getattr(cls,'_mechet_runtime_autotune_search_forbidden',False):
        return cls
    original=cls.maybe_load_cached_config
    def maybe_load_cached_config(self,key):
        original(self,key)
        if key.autotune_key not in self.cache:
            self.cache[key.autotune_key]=_safe_fallback_config(self.configs)
    cls.maybe_load_cached_config=maybe_load_cached_config
    cls._mechet_runtime_autotune_search_forbidden=True
    return cls


def isolate_rank_compiler_cache(rank):
    """Give every torchrun rank its own durable compiler metadata tree."""
    if type(rank) is not int or rank < 0:
        raise ValueError('INVALID_COMPILER_CACHE_RANK')
    paths={}
    for name in ('TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH'):
        if name not in os.environ:
            raise ValueError('COMPILER_CACHE_PATH_REQUIRED:'+name)
        path=Path(os.environ[name]).resolve()/f'rank{rank:02d}'
        path.mkdir(parents=True,exist_ok=True)
        os.environ[name]=str(path);paths[name]=str(path)
    return paths


def kernel_config_bindings(code_root):
    root=Path(code_root)
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in CONFIG_FILES}


def profile_environment(cfg,code_root):
    profile=cfg.get('fla_kernel_profile')
    if profile is None:
        if cfg.get('runtime_config_files_sha256'):
            raise ValueError('RUNTIME_CONFIG_WITHOUT_PROFILE')
        return {}
    if profile!=PROFILE:
        raise ValueError('UNKNOWN_RUNTIME_PROFILE:'+str(profile))
    bindings=cfg.get('runtime_config_files_sha256',{})
    if set(bindings)!=set(CONFIG_FILES):
        raise ValueError('RUNTIME_CONFIG_INVENTORY_MISMATCH')
    root=Path(code_root).resolve()
    for name in CONFIG_FILES:
        try:
            raw=(root/name).read_bytes()
        except OSError as exc:
            raise ValueError('RUNTIME_CONFIG_HASH_MISMATCH:'+name) from exc
        if hashlib.sha256(raw).hexdigest()!=bindings[name]:
            raise ValueError('RUNTIME_CONFIG_HASH_MISMATCH:'+name)
        if json.loads(raw).get('default_config')!=LAUNCH_CONFIG:
            raise ValueError('UNREVIEWED_L2NORM_LAUNCH_CONFIGURATION:'+name)
    if cfg.get('policy_backward_warmup'):
        if cfg.get('policy_runtime_autotune')!=AUTOTUNE_POLICY:
            raise ValueError('POLICY_RUNTIME_AUTOTUNE_SEARCH_NOT_FORBIDDEN')
        bindings=cfg.get('policy_kernel_config_sha256',{})
        if set(bindings)!=set(POLICY_KERNEL_CONFIGS.values()):
            raise ValueError('POLICY_KERNEL_CONFIG_INVENTORY_MISMATCH')
        for kernel,name in POLICY_KERNEL_CONFIGS.items():
            raw=(root/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=bindings[name]:
                raise ValueError('POLICY_KERNEL_CONFIG_HASH_MISMATCH:'+name)
            value=json.loads(raw)
            if (value.get('kernel_name')!=kernel or value.get('default_config')!=LAUNCH_CONFIG):
                raise ValueError('UNREVIEWED_POLICY_KERNEL_LAUNCH_CONFIGURATION:'+name)
    elif (cfg.get('policy_kernel_config_sha256') is not None
          or cfg.get('policy_runtime_autotune') is not None):
        raise ValueError('POLICY_KERNEL_CONFIG_WITHOUT_WARMUP')
    return dict(FLA_CACHE_MODE='default',FLA_CONFIG_DIR=str(root/CONFIG_DIR))


def configure_profile(cfg,code_root):
    environment=profile_environment(cfg,code_root)
    cache=sys.modules.get('fla.ops.utils.cache')
    if environment and cache is not None:
        mode=getattr(getattr(cache,'FLA_CACHE_MODE',None),'value',None)
        if mode!=environment['FLA_CACHE_MODE'] or os.environ.get('FLA_CONFIG_DIR')!=environment['FLA_CONFIG_DIR']:
            raise ValueError('RUNTIME_PROFILE_AFTER_FLA_IMPORT')
    os.environ.update(environment)
    if cfg.get('acceleration',{}).get('version')=='pr111_full_acceleration_v2':
        from .route_fla_import import import_core_fla
        import_core_fla()
    if cfg.get('policy_backward_warmup'):
        if 'fla.modules.fused_norm_gate' in sys.modules:
            raise ValueError('POLICY_BACKWARD_AUTOTUNER_CONFIGURED_AFTER_KERNEL_IMPORT')
        # Importing ``fla.ops.utils.cache`` normally executes fla.ops/__init__,
        # which imports the gated-norm kernel before its configure function can
        # patch triton.autotune.  Load that upstream, self-contained module by
        # file before the parent package, then use its supported configurator.
        import fla
        path=Path(fla.__file__).resolve().parent/'ops/utils/cache.py'
        name='_mechet_fla_autotune_cache'
        module=sys.modules.get(name)
        if module is None:
            spec=importlib.util.spec_from_file_location(name,path)
            if spec is None or spec.loader is None:raise ValueError('FLA_CACHE_MODULE_LOAD_FAILED')
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module
            spec.loader.exec_module(module)
        module.configure_fla_cache_autotune()
        install_fla_no_search_fallback(module)
        global _POLICY_AUTOTUNER_TYPE
        _POLICY_AUTOTUNER_TYPE=module.CachedAutotuner
    return environment


def unwrap_autotuner(value,autotuner_type):
    seen=set()
    while not isinstance(value,autotuner_type) and hasattr(value,'fn'):
        if id(value) in seen:raise ValueError('CYCLIC_TRITON_DECORATOR_CHAIN')
        seen.add(id(value));value=value.fn
    return value


def verify_policy_backward_autotuner(cfg,*,require_cache=False):
    """Prove both real gated-norm kernels consume the pinned launch config."""
    if not cfg.get('policy_backward_warmup'):
        return None
    from fla.modules.fused_norm_gate import (layer_norm_gated_bwd_kernel,
        layer_norm_gated_fwd_kernel)
    # Some FLA sources use @fla_cache_autotune directly instead of the
    # triton.autotune symbol patched by configure_fla_cache_autotune().  The
    # package import above has now created that live cache module and all of
    # its decorated instances; patching its class here updates those existing
    # instances before the first policy forward.
    live_cache=install_fla_no_search_fallback(importlib.import_module('fla.ops.utils.cache'))
    if _POLICY_AUTOTUNER_TYPE is None:
        raise ValueError('POLICY_BACKWARD_AUTOTUNER_NOT_CONFIGURED')
    if not getattr(_POLICY_AUTOTUNER_TYPE,'_mechet_runtime_autotune_search_forbidden',False):
        raise ValueError('POLICY_RUNTIME_AUTOTUNE_SEARCH_NOT_FORBIDDEN')
    if not getattr(live_cache,'_mechet_runtime_autotune_search_forbidden',False):
        raise ValueError('LIVE_FLA_RUNTIME_AUTOTUNE_SEARCH_NOT_FORBIDDEN')
    kernels={
        'layer_norm_gated_fwd_kernel':layer_norm_gated_fwd_kernel,
        'layer_norm_gated_bwd_kernel':layer_norm_gated_bwd_kernel,
    }
    receipts={}
    for name,kernel in kernels.items():
        # Triton's @heuristics is the outer decorator in fused_norm_gate.py;
        # the configured CachedAutotuner is its wrapped .fn.
        autotuner=unwrap_autotuner(kernel,_POLICY_AUTOTUNER_TYPE)
        if not isinstance(autotuner,_POLICY_AUTOTUNER_TYPE):
            raise ValueError('POLICY_KERNEL_NOT_USING_FLA_CACHE:'+name)
        if require_cache:
            if not autotuner.cache:
                raise ValueError('POLICY_WARMUP_DID_NOT_POPULATE_KERNEL_CACHE:'+name)
            for value in autotuner.cache.values():
                if (value.kwargs!={'BT':64} or value.num_warps!=4 or value.num_stages!=2):
                    raise ValueError('POLICY_KERNEL_CACHE_CONFIG_CHANGED:'+name)
        receipts[name]=len(autotuner.cache)
    # Keep the old scalar fields for receipt readers while recording both
    # kernels explicitly for the new admission contract.
    return dict(kernel='layer_norm_gated_bwd_kernel',
                cached_specializations=receipts['layer_norm_gated_bwd_kernel'],
                policy_kernel_cached_specializations=receipts,
                runtime_autotune_search_forbidden=True,
                runtime_autotune_fallback=AUTOTUNE_POLICY)


def unit_receipt_path(cfg):
    return Path(cfg['output_dir'])/'runtime_validation/l2norm_gpu_unit.json'


def require_kernel_unit(cfg,contract_sha256):
    if cfg.get('fla_kernel_profile') is None:
        return None
    continuation=cfg.get('checkpoint_continuation') or (cfg.get('planning_multistep_v2') or {}).get('reuse_kernel_unit')
    if continuation:
        # The continuation uses the identical pinned kernel profile and source
        # checker.  Reuse the already published H20 admission receipt instead
        # of spending startup time on another GPU unit run.
        path=Path(continuation['source_output'])/'runtime_validation/l2norm_gpu_unit.json'
        expected_contract=continuation['source_contract_sha256']
    else:
        path=unit_receipt_path(cfg)
        expected_contract=contract_sha256
    try:
        report=json.loads(path.read_text())
    except (OSError,json.JSONDecodeError) as exc:
        raise ValueError('STARTUP_KERNEL_UNIT_REQUIRED') from exc
    if (report.get('status')!='PASS' or report.get('profile')!=cfg['fla_kernel_profile']
            or report.get('runtime_configs')!=cfg['runtime_config_files_sha256']
            or report.get('contract_sha256')!=expected_contract
            or cfg.get('gpu_name','H20') not in report.get('gpu','')
            or report.get('source_script_sha256')!=cfg['code_files_sha256']['scripts/verify_route_fla_kernel_profile.py']
            or report.get('autotune_search_forbidden') is not True or len(report.get('cases',[]))!=8):
        raise ValueError('STARTUP_KERNEL_UNIT_BINDING_MISMATCH')
    return report
