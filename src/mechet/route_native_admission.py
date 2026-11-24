"""Bind full native rollout admission to real hardware and the stopped actor."""
from pathlib import Path
import json

from .external_route_data import file_sha

NATIVE_FILES={'src/mechet/route_gpu_backend.py','src/mechet/route_vllm_backend.py',
    'src/mechet/route_vllm_protocol.py','src/mechet/route_vllm_cache.py',
    'src/mechet/route_vllm_metrics.py','src/mechet/route_vllm_environment.py',
    'src/mechet/route_reference_cache.py','src/mechet/route_request_accounting.py',
    'scripts/serve_route_vllm.py','scripts/validate_pr111_native_runtime.py'}
REQUIRED_CHECKS={'native_probability','prompt_ids','complete_actions','native_cache_hit',
    'global_async_receipts','actual_native_refill_before_long_neighbor','actor_switch_cache_invalidation'}
TRAIN_WITH_DRIFT_TELEMETRY = 'train_with_drift_telemetry'


def validate_compute(report,code):
    from .route_acceleration_continuation import COMPUTE_FILES
    hashes=report.get('validated_compute_files_sha256',{})
    if not (COMPUTE_FILES|NATIVE_FILES)<=hashes.keys():raise ValueError('NATIVE_COMPUTE_COVERAGE_INCOMPLETE')
    for name,digest in hashes.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or file_sha(code/name)!=digest:
            raise ValueError('NATIVE_ADMITTED_COMPUTE_CHANGED:'+name)


def validate_local_admission(path,code):
    report=json.loads(Path(path).read_text())
    if (report.get('status')!='PASS' or report.get('hardware_profile')!='t4_fp16'
            or not REQUIRED_CHECKS<=report.get('legal_checks',{}).keys()
            or any(v!='PASS' for v in report['legal_checks'].values())):
        raise ValueError('REAL_T4_NATIVE_LEGALITY_REQUIRED')
    validate_compute(report,code)
    # T4 speed is recorded, never substituted for actual H20 gain/admission.
    return report


def require_native_admission(cfg,contract_sha,*,code=None):
    if cfg.get('acceleration',{}).get('version')!='pr111_full_acceleration_v2':return
    expected=cfg.get('native_admission',{})
    if expected.get('required') is not True:raise ValueError('NATIVE_HARDWARE_ADMISSION_REQUIRED')
    continuation=cfg.get('checkpoint_continuation')
    if continuation:
        source_path=Path(continuation['source_contract'])
        if file_sha(source_path)!=continuation['source_contract_sha256']:
            raise ValueError('NATIVE_CONTINUATION_SOURCE_CONTRACT_CHANGED')
        source=json.loads(source_path.read_bytes())
        # Re-run the source contract's already-published admission checks.  GPU
        # scheduling capacity may grow; engine/software/numeric bindings may not.
        require_native_admission(source,continuation['source_contract_sha256'])
        def immutable_runtime(settings):
            return {key:value for key,value in settings.items()
                    if key not in ('cache_root','shared_triton_cache_root','max_num_batched_tokens')}
        match=('parent_sha256','policy_precision','gpu_name','inference_backend','world_size')
        if (any(cfg[k]!=source[k] for k in match)
                or cfg.get('native_admission')!=source.get('native_admission')
                or immutable_runtime(cfg['vllm_runtime'])!=immutable_runtime(source['vllm_runtime'])
                or cfg['vllm_runtime']['max_num_batched_tokens']<source['vllm_runtime']['max_num_batched_tokens']):
            raise ValueError('NATIVE_CONTINUATION_IMPLEMENTATION_CHANGED')
        return
    if expected.get('mode')=='fresh_stage2_native_baseline':
        from .route_joint_schedule import ACTOR_SHA
        spec=cfg['step_budget']
        source=Path(spec['baseline_contract'])
        parent=json.loads(source.read_bytes())
        def native_runtime_contract(settings):
            if spec.get('arm')!='Adaptive-Finish':
                return settings
            # Writable, per-run cache storage is not a version of vLLM. Exact
            # implementations, numeric profile and immutable manifests still
            # bind to the real four-H20 native baseline.
            ignored = {'cache_root','shared_triton_cache_root'}
            if cfg.get('planning_multistep_v2'):
                ignored.add('max_num_batched_tokens')
            return {key:value for key,value in settings.items()
                    if key not in ignored}
        match=('parent_sha256','policy_precision','gpu_name','inference_backend')
        if not cfg.get('role_partition'):
            match+=('world_size',)
        if (file_sha(source)!=spec['baseline_sha256'] or cfg['parent_sha256']!=ACTOR_SHA
                or any(cfg[k]!=parent[k] for k in match)
                or native_runtime_contract(cfg['vllm_runtime'])!=native_runtime_contract(parent['vllm_runtime'])):
            raise ValueError('FRESH_NATIVE_BASELINE_CONDITION_CHANGED')
        folder=Path(parent['output_dir'])
        for rank in range(parent['world_size']):
            receipt=json.loads((folder/f'actor_ready_rank{rank}.json').read_bytes())
            if (receipt['actor']!=ACTOR_SHA or receipt['contract']!=spec['baseline_sha256']
                    or receipt['rank']!=rank or 'H20' not in receipt['device']):
                raise ValueError('FRESH_NATIVE_ACTOR_READINESS_MISMATCH')
        return
    if expected.get('mode') == TRAIN_WITH_DRIFT_TELEMETRY:
        source = cfg.get('acceleration_continuation', {})
        bindings = {
            'actor_sha256': source.get('source_payload_sha256', {}).get('adapter_model.safetensors'),
            'source_contract_sha256': source.get('source_contract_sha256'),
            'source_complete_sha256': source.get('source_complete_sha256'),
        }
        if (cfg.get('inference_backend') != 'vllm' or expected.get('previous_probability_failure')
                or any(not value or expected.get(key) != value for key, value in bindings.items())):
            raise ValueError('NATIVE_TRAIN_FIRST_SOURCE_BINDING')
        return
    pointer=Path(cfg['output_dir'])/'runtime_validation/native_admission.json'
    if not pointer.is_file():raise ValueError('NATIVE_HARDWARE_ADMISSION_REQUIRED')
    record=json.loads(pointer.read_text());path=Path(record['report'])
    if file_sha(path)!=record['sha256']:raise ValueError('NATIVE_HARDWARE_RECEIPT_CHANGED')
    report=json.loads(path.read_text());first=report.get('source_bindings',{}).get('first',{})
    if (expected.get('previous_probability_failure') and
            report.get('legal_checks',{}).get('previous_failed_case_replay')!='PASS'):
        raise ValueError('PREVIOUS_FAILED_CASE_REPLAY_REQUIRED')
    if (report.get('status')!='PASS' or 'H20' not in report.get('hardware','')
            or report.get('hardware_profile')!='h20_bf16'
            or report.get('precision')!=cfg['policy_precision']
            or report.get('candidate_contract_sha256')!=contract_sha
            or first.get('adapter_sha256')!=expected.get('actor_sha256')
            or first.get('contract_sha256')!=expected.get('source_contract_sha256')
            or first.get('complete_sha256')!=expected.get('source_complete_sha256')
            or not REQUIRED_CHECKS<=report.get('legal_checks',{}).keys()
            or any(v!='PASS' for v in report['legal_checks'].values())):
        raise ValueError('NATIVE_HARDWARE_ADMISSION_BINDING_INVALID')
    validate_compute(report,code or Path(__file__).resolve().parents[2])
    return report
