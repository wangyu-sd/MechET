"""Freeze the approved complete Dr.GRPO condition; submission is a separate step."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor

from mechet.external_route_data import file_sha
from mechet.route_training_contract import atomic_json
from scripts.prepare_external_route_rl import ROOT,prepare_contract,verify_contract,source_files
from mechet.external_route_actor import FLOWER_STAGE2_PIN,verify_stage2_actor
from mechet.route_runtime_efficiency import CONFIG_FILES

ACTOR_SHA=FLOWER_STAGE2_PIN.adapter_sha256
ACTOR_PARENT=FLOWER_STAGE2_PIN.checkpoint
RUNTIME_SHA='cf0276843d01faf90fd2c13529c578d464673ab4d756e8d6a289ca295c26d911'
SOURCE_SHA='bae4c87e2944acd78afd5be02ffd34f41a175c046ec97f9c41daaeb19ea5b6e2'
STOCK_SHA='b1c42cc4613d5e365c73300ba53a1f7a8dc7ce3f471f423b6685511d9cab9b35'
VALID_PUBLIC_SHA='1b54717a160e037bdf44b1dc6da6b42d98b12fe6a9b18fd8004299e062faabfd'


def task_payload(cfg,deployment,contract,suffix):
    template=ROOT/'outputs/submissions/flower513_novelty_backoff_20261104_05/r1r2_full460/task_config.json'
    payload=json.loads(template.read_text())
    flag='meteor_mechet_stage2_external_route_drgrpo_4h20_zjk_'+suffix
    payload.update(task_flag=flag,host_num=1,host_gpu_num=4,GPUName='H20',
        readable_name='meteor MechET external multistep target-only Dr.GRPO (4xH20)',
        output_base_model='MechET-StageII89442-External-Multistep-DrGRPO-Qwen35-08B',
        task_description=f'User-approved direct Stage-II multistep post-training: complete cleaned external TRAIN {cfg["train_targets"]} targets, one epoch seed17; fixed full VALID {cfg["validation_targets"]} after25/50/75/100percent exposures; initial frozen baseline timing {cfg.get("initial_baseline",{}).get("timing","before_training")}. Corrected FlowER History89442 adapter2c98a9bf and fixed same-parent KL, no EARHO stage. Independent G4 native inverse-electron full AND routes, target-only public observations, hidden split-specific trusted-ancestor reference rewards; centered DrGRPO fixedC1024 all-action-token gradients, no std scaling, no critic/teacher CE/MCTS winner replay. No aggregate trajectory token/action/depth/time cap. Protected/resource censoring drops whole G group but roots stay in reporting denominators. Existing inference preserved. Ordinary 4H20, B64,16executor slots/rank, durable native receipts, proven private Ceph/default stdout heartbeat.',
        start_cmd='bash -lc '+shlex.quote('TAIJI_HEARTBEAT_LABEL='+flag+
            ' TAIJI_HEARTBEAT_SECONDS=45 TAIJI_MIRROR_PID1_STDOUT=1 exec bash '+
            shlex.quote(str(deployment/'scripts/taiji_run_with_heartbeat.sh'))+' bash '+
            shlex.quote(str(deployment/'scripts/taiji_external_route_bootstrap.sh'))+' '+shlex.quote(str(contract))))
    return payload


def prepare(dataset,submission,deployment,output,suffix,baseline_parent_contract=None,vllm_runtime=None):
    actor_lineage=verify_stage2_actor(ACTOR_PARENT)
    manifest=json.loads((Path(dataset)/'manifest.json').read_text())
    if (manifest.get('source_records')!=156723 or manifest.get('source_sha256')!=SOURCE_SHA
            or manifest.get('stock_source_sha256')!=STOCK_SHA
            or manifest.get('fixed_validation',{}).get('public_sha256')!=VALID_PUBLIC_SHA):
        raise ValueError('APPROVED_COMPLETE_SOURCE_STOCK_OR_VALIDATION_CHANGED')
    submission,deployment,output=map(lambda p:Path(p).resolve(),(submission,deployment,output))
    for p in (submission,deployment,output):
        if not str(p).startswith('/aaa/fionafyang/buddy1/'):
            raise ValueError('SHARED_STORAGE_REQUIRED:'+str(p))
        if p.exists():raise FileExistsError(p)
    submission.mkdir(parents=True);deployment.mkdir(parents=True)
    code_root=Path(__file__).resolve().parents[1]
    names=source_files(code_root)+list(CONFIG_FILES)+['scripts/taiji_external_route_bootstrap.sh',
        'scripts/taiji_run_with_heartbeat.sh','configs/runtime/shared_host_storage.env']
    for parent in sorted({(deployment/n).parent for n in names},key=lambda p:len(p.parts)):
        parent.mkdir(parents=True,exist_ok=True)
    # Independent files, immutable staging and complete hash checks afterward.
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda n:shutil.copyfile(code_root/n,deployment/n),names))
    frozen={name:file_sha(deployment/name) for name in names}
    runtime=ROOT/'artifacts/pr96_runtime_tf550_causalconv170_Tr320_py311_20261023_01.tar.gz'
    if file_sha(runtime)!=RUNTIME_SHA:raise ValueError('WRONG_PINNED_RUNTIME')
    cfg=prepare_contract(dataset,
        ACTOR_PARENT,
        ROOT/'artifacts/pr96_qwen35_base_manifest_20261022.json',output,submission/'contract.json',
        vllm_runtime=vllm_runtime)
    if cfg['parent_sha256']!=ACTOR_SHA or cfg['validation_targets']!=2986:
        raise ValueError('APPROVED_ACTOR_OR_FIXED_VALIDATION_CHANGED')
    cfg['actor_lineage']={k:v for k,v in actor_lineage.items() if k!='files_sha256'}
    cfg['starting_actor_condition']='corrected_flower_stage2_history'
    cfg['files_sha256'].update(actor_lineage['files_sha256'])
    if cfg['code_files_sha256']!={name:frozen[name] for name in source_files(code_root)}:
        raise ValueError('CODE_CHANGED_DURING_FREEZE')
    archive=deployment.parent/'entry.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in names:tar.add(deployment/name,arcname=name,recursive=False)
    runtime_root=ROOT/'outputs/shared_host_storage/tmp/meteor-pr96-mcts.83nJdu'
    wheel=ROOT/'artifacts/wheels/rdkit-2026.3.4-cp311-cp311-manylinux_2_28_x86_64.whl'
    cfg.update(entry_archive=str(archive),entry_archive_sha256=file_sha(archive),
        code_root=str(deployment),runtime_root=str(runtime_root),runtime_archive=str(runtime),
        runtime_archive_sha256=RUNTIME_SHA,
        authorization='2026-11-05 user approves PR102 and requests complete primary post-training')
    cfg['files_sha256'].update({str(archive):cfg['entry_archive_sha256'],str(runtime):RUNTIME_SHA,
        str(wheel):file_sha(wheel)})
    from mechet.route_transformers_import import build_import_index
    index=build_import_index(runtime_root,deployment.parent/'transformers_import_index.json')
    cfg['transformers_import_index']=index
    for path_key,sha_key in (('path','sha256'),('init_path','init_sha256'),('record_path','record_sha256')):
        cfg['files_sha256'][index[path_key]]=index[sha_key]
    evidence=ROOT/'outputs/analysis/external_route_rl_20261105'
    audit=evidence/'v2_independent_audit.json'
    audited=json.loads(audit.read_text())
    if (audited.get('status')!='PASS' or audited.get('manifest_sha256')!=cfg['dataset_manifest_sha256']
            or not audited.get('all_reference_witnesses_reconstructed')
            or not audited.get('all_source_provenance_verified')):
        raise ValueError('COMPLETE_INDEPENDENT_DATA_AUDIT_REQUIRED')
    kernel=evidence/'pinned_dr_kernel_validation.json'
    checked=json.loads(kernel.read_text())
    kernel_source=evidence/'pinned_trl_grpo_trainer.py'
    if (checked.get('status')!='PASS' or checked.get('commit')!=cfg['trl_reference_commit']
            or checked.get('source_sha256')!=file_sha(kernel_source)):
        raise ValueError('PINNED_CANONICAL_LOSS_KERNEL_CHECK_REQUIRED')
    for p in (audit,kernel,kernel_source):cfg['files_sha256'][str(p)]=file_sha(p)
    # The shared runtime stays read-only; versions and CUDA architecture are checked
    # by every learner. Bind its existing installed distribution records as well.
    for folder in ('runtime','rdkit'):
        for record in sorted((runtime_root/folder).glob('*.dist-info/RECORD')):
            cfg['files_sha256'][str(record)]=file_sha(record)
    for name,expected in frozen.items():
        cfg['files_sha256'][str(deployment/name)]=expected
    if baseline_parent_contract is not None:
        from mechet.external_route_schedule import configure_deferred_baseline
        configure_deferred_baseline(cfg,baseline_parent_contract,code_root)
        cfg['authorization']='2026-11-05 user accepts TRAIN-first; frozen initial baseline deferred and original receipts preserved'
    else:
        from mechet.external_route_schedule import configure_fresh_deferred_baseline
        configure_fresh_deferred_baseline(cfg)
        cfg['authorization']='2026-11-06 user requires corrected Stage-II directly to complete multistep training, repair then submit'
    atomic_json(submission/'contract.json',cfg)
    verify_contract(submission/'contract.json')
    # Recheck the deployed copy, not only the development worktree.
    if source_files(deployment)!=sorted(cfg['code_files_sha256']):
        raise ValueError('DEPLOYED_SOURCE_INVENTORY_CHANGED')
    payload=task_payload(cfg,deployment,submission/'contract.json',suffix)
    atomic_json(submission/'task_config.json',payload)
    gate=dict(status='PASS',task_flag=payload['task_flag'],algorithm=cfg['algorithm'],
        train_targets=cfg['train_targets'],validation_targets=cfg['validation_targets'],
        parent_sha256=cfg['parent_sha256'],contract_sha256=file_sha(submission/'contract.json'),
        archive_sha256=cfg['entry_archive_sha256'],source_files=len(cfg['code_files_sha256']),
        verified_inputs=len(cfg['files_sha256']),output=str(output))
    atomic_json(submission/'static_verification.json',gate)
    print(json.dumps(gate),flush=True)
    return cfg,payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','submission','deployment','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--suffix',required=True)
    p.add_argument('--baseline-parent-contract',type=Path)
    p.add_argument('--vllm-runtime-json',type=Path)
    args=p.parse_args();prepare(args.dataset,args.submission,args.deployment,args.output,args.suffix,
        args.baseline_parent_contract,json.loads(args.vllm_runtime_json.read_text()) if args.vllm_runtime_json else None)
