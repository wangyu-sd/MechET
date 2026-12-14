"""Freeze the full PR116 Adaptive-Finish streaming continuation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tarfile

from mechet.external_route_data import file_sha
from mechet.route_runtime_efficiency import (AUTOTUNE_POLICY,CONFIG_FILES,
    POLICY_BACKWARD_CONFIG,POLICY_FORWARD_CONFIG,POLICY_KERNEL_CONFIGS)
from mechet.route_training_contract import atomic_json
from scripts.prepare_external_route_rl import source_files,verify_contract
from scripts.train_pr98_route_policy import verify_checkpoint


SHARED=Path('/aaa/fionafyang/buddy1').resolve()


def shared(path):
    value=Path(path).resolve()
    if not value.is_relative_to(SHARED):
        raise ValueError('SHARED_STORAGE_REQUIRED:'+str(value))
    return value


def prepare(source_contract,source_task_config,checkpoint,submission,deployment,output,task_flag):
    code_root=Path(__file__).resolve().parents[1]
    source_contract=shared(source_contract)
    source_task_config=shared(source_task_config)
    checkpoint=shared(checkpoint)
    submission,deployment,output=map(shared,(submission,deployment,output))
    if submission.exists() or deployment.exists() or output.exists():
        raise FileExistsError('continuation destination already exists')

    source_sha=file_sha(source_contract)
    original=json.loads(source_contract.read_text())
    state=verify_checkpoint(checkpoint,source_sha)
    if checkpoint.parent!=Path(original['output_dir']).resolve()/'checkpoints':
        raise ValueError('SOURCE_CHECKPOINT_OUTSIDE_BOUND_OUTPUT')
    round_index=state['next_round']
    if checkpoint.name!=f'round-{round_index:06d}' or state['optimizer_step']!=round_index:
        raise ValueError('SOURCE_CHECKPOINT_ROUND_OR_STEP_CHANGED')

    names=source_files(code_root)+list(CONFIG_FILES)+list(POLICY_KERNEL_CONFIGS.values())+[
        'scripts/taiji_external_route_bootstrap.sh',
        'scripts/taiji_run_with_heartbeat.sh',
        'configs/runtime/shared_host_storage.env']
    submission.mkdir(parents=True)
    deployment.mkdir(parents=True)
    for parent in sorted({(deployment/name).parent for name in names},key=lambda p:len(p.parts)):
        parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda name:shutil.copyfile(code_root/name,deployment/name),names))
    frozen={name:file_sha(deployment/name) for name in names}

    archive=submission/'entry.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in names:
            tar.add(deployment/name,arcname=name,recursive=False)

    cfg=dict(original)
    old_code=Path(original['code_root']).resolve()
    old_archive=Path(original['entry_archive']).resolve()
    files={name:digest for name,digest in original['files_sha256'].items()
           if not Path(name).resolve().is_relative_to(old_code) and Path(name).resolve()!=old_archive}
    cfg.update(
        output_dir=str(output),code_root=str(deployment),entry_archive=str(archive),
        entry_archive_sha256=file_sha(archive),executor_workers_per_rank=48,
        loss_batch_size=64,learner_pipeline_rounds=4,actor_start_stagger_seconds=0,
        actor_start_serialized=True,
        policy_backward_warmup=True,policy_backward_warmup_tokens=16,
        policy_runtime_autotune=AUTOTUNE_POLICY,
        policy_kernel_config_sha256={name:frozen[name] for name in
            (POLICY_FORWARD_CONFIG,POLICY_BACKWARD_CONFIG)},
        authorization=('2026-11-23 user requests direct full continuation with eight H20s saturated; '
                       'no smoke, pilot, subset, or repeated kernel unit run'))
    cfg['vllm_runtime']=dict(cfg['vllm_runtime'],max_num_batched_tokens=32768)
    cfg['acceleration']=dict(cfg['acceleration'],dispatch_max_prefill_tokens=32768)
    cfg['checkpoint_continuation']=dict(
        source_contract=str(source_contract),source_contract_sha256=source_sha,
        source_output=original['output_dir'],checkpoint=str(checkpoint),
        checkpoint_round=round_index,optimizer_step=state['optimizer_step'],
        actor_sha256=file_sha(checkpoint/'adapter_model.safetensors'))
    cfg['code_files_sha256']={name:frozen[name] for name in source_files(deployment)}
    cfg['runtime_config_files_sha256']={name:frozen[name] for name in CONFIG_FILES}
    files.update({str(deployment/name):digest for name,digest in frozen.items()})
    files[str(archive)]=cfg['entry_archive_sha256']
    files[str(source_contract)]=source_sha
    files[str(checkpoint/'complete.json')]=file_sha(checkpoint/'complete.json')
    for name,digest in state['payload_sha256'].items():
        files[str(checkpoint/name)]=digest
    kernel=Path(original['output_dir'])/'runtime_validation/l2norm_gpu_unit.json'
    files[str(kernel)]=file_sha(kernel)
    for name in ('crn_direction_calibration.json','crn_direction_calibration_raw.json'):
        calibration=Path(original['output_dir'])/'runtime_validation'/name
        files[str(calibration)]=file_sha(calibration)
    cfg['files_sha256']=files

    contract=submission/'contract.json'
    atomic_json(contract,cfg)
    verify_contract(contract)
    if source_files(deployment)!=sorted(cfg['code_files_sha256']):
        raise ValueError('DEPLOYED_SOURCE_INVENTORY_CHANGED')

    payload=json.loads(source_task_config.read_text())
    old_deployment=original['code_root']
    command=payload['start_cmd'].replace(old_deployment,str(deployment)).replace(str(source_contract),str(contract))
    old_flag=payload.get('task_flag','')
    if old_flag:
        command=command.replace(old_flag,task_flag)
    payload.update(task_flag=task_flag,
        readable_name='meteor MechET PR116 Adaptive-Finish streaming continuation (8xH20)',
        output_base_model='MechET-PR116-Adaptive-Finish-Streaming-Qwen35-08B',
        task_description=(f'Full authenticated continuation from optimizer step {round_index}; '
            'unchanged 128-target update units and rewards, four-unit overlapped collection window, '
            'B64 length-packed learner, 384 target workers, native vLLM prefill capacity 32768; '
            'six actor runtimes cold-started by durable engine-ready handoff; '
            'no smoke, pilot, subset, or repeated kernel unit run.'),start_cmd=command)
    atomic_json(submission/'task_config.private.json',payload)
    gate=dict(status='PASS',task_flag=task_flag,source_contract_sha256=source_sha,
        source_checkpoint=str(checkpoint),source_round=round_index,
        contract_sha256=file_sha(contract),archive_sha256=cfg['entry_archive_sha256'],
        products_per_optimizer_update=cfg['products_per_round'],pipeline_rounds=cfg['learner_pipeline_rounds'],
        window_targets=cfg['products_per_round']*cfg['learner_pipeline_rounds'],
        loss_batch_size=cfg['loss_batch_size'],workers_per_rank=cfg['executor_workers_per_rank'],
        actor_start_stagger_seconds=cfg['actor_start_stagger_seconds'],
        actor_start_serialized=cfg['actor_start_serialized'],
        output=str(output),source_files=len(cfg['code_files_sha256']))
    atomic_json(submission/'static_verification.json',gate)
    print(json.dumps(gate,sort_keys=True),flush=True)
    return gate


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source-contract','source-task-config','checkpoint','submission','deployment','output','task-flag'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    prepare(args.source_contract,args.source_task_config,args.checkpoint,args.submission,
            args.deployment,args.output,args.task_flag)
