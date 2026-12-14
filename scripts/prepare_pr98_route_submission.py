"""Freeze a separate PR98 route-RL contract, never mutate old EARHO artifacts."""
import argparse
import json
from pathlib import Path
import shlex

from mechet.route_training_contract import atomic_json,validate_training_contract
from scripts.audit_pr98_route_train import sha
from scripts.prepare_pr96_earho_submission import task_payload as old_payload


def task_payload(cfg,*,deployment,archive,contract,suffix):
    payload=old_payload(cfg,deployment=deployment,archive=archive,contract=contract,suffix=suffix)
    gpu=cfg['gpu_name']; cards=cfg['world_size']; track=cfg['track']
    payload.update(task_flag=f'meteor_mechet_pr98_{track}_route_rl_{cards}{gpu.lower()}_{suffix}',
        readable_name=f'meteor MechET PR98 {track} cross-reaction route RL + GT ({cards}x{gpu})',
        task_description='PR98 full eligible accepted TRAIN coverage; independent fresh K2 complete cross-reaction AND routes, all generated action token gradients, single-pass RLOO/clipped actor, fixed original StageII reference KL and separately counted verified full-trajectory TRAIN CE. Frozen URSA stock. FINISH ends one reaction, all nonstock structural precursor occurrences recurse. No learned critic/GT policy injection/MCTS winner reuse/local-successor reward/template reward. Full CPU reference replay gate before loading actor. Persistent original I/O and recovery/default POD stdout. No smoke/pilot, no claim of measured improvement.',
        output_base_model=f'MechET-PR98-{track}-RouteRL-GT-Qwen35-08B',
        start_cmd='bash -lc '+shlex.quote('TAIJI_HEARTBEAT_LABEL=meteor-mechet-pr98-route-rl '
            'TAIJI_HEARTBEAT_SECONDS=45 TAIJI_MIRROR_PID1_STDOUT=1 exec bash '
            f'{deployment}/scripts/taiji_run_with_heartbeat.sh bash '
            f'{deployment}/scripts/taiji_pr98_route_bootstrap.sh '
            f'{shlex.quote(str(archive))} {cfg["entry_archive_sha256"]} {shlex.quote(str(contract))}'))
    return payload


def prepare(previous_contract,archive,deployment,output,suffix,gpu='H20'):
    old=json.loads(Path(previous_contract).read_text())
    # Bind to the actual previously authorized Stage-II source, not an old
    # diagnostic/endpoint proxy. Verify every inherited immutable input again.
    for path,expected in old['files_sha256'].items():
        if sha(path)!=expected:
            raise ValueError('PARENT_SOURCE_CHANGED:'+path)
        print(json.dumps(dict(event='route-freeze-input',path=path)),flush=True)
    root=Path('/aaa/fionafyang/buddy1/whaleywang/MechET')
    stock=root/'data/route_benchmarks/frozen_r1_r2_20261013/stocks/ursa_bbs_v1.txt'
    targets=root/'data/route_benchmarks/frozen_r1_r2_20261013/all_targets.jsonl'
    if sha(stock)!='d2b40f5eaffc6d21d1db347f2f2685c0fb06c89fa76ba9c293beb84c624e73d2':
        raise ValueError('FROZEN_URSA_STOCK_CHANGED')
    if sha(targets)!='5e2778c6fa828f25d18d2c461ab17021b4ac1519a45bf8388f7f9eb1571ed3c5':
        raise ValueError('FROZEN_EVAL_TARGETS_CHANGED')
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    files=dict(old['files_sha256'])
    files.update({str(stock):sha(stock),str(targets):sha(targets)})
    base=json.loads(Path(old['base_manifest']).read_text())
    for name,record in base['files'].items():
        path=Path(base['snapshot'])/name
        if sha(path)!=record['sha256']:
            raise ValueError('FROZEN_BASE_CHANGED:'+name)
        files[str(path)]=record['sha256']
    cfg={key:old[key] for key in ('track','train_file','history_file','parent','parent_sha256','parent_config',
        'base_manifest','train_reactions','validation_reactions','original_trace_view_train',
        'reference_quarantined_train','full_endpoint_train','indexes','parent_acceptance_evidence',
        'reference_code_archive','reference_code_archive_sha256','runtime_archive','runtime_archive_sha256')}
    cfg.update(algorithm='pr98_route_rl_v1',output_dir=str(root/'outputs/agent'/f'pr98_flower_route_rl_gt_{suffix}'),
        audit_dir=str(root/'artifacts'/f'pr98_flower_route_train_{suffix}'),
        stock_file=str(stock),stock_name='URSA',protected_targets=str(targets),
        base_path=base['snapshot'],world_size=4,gpu_name=gpu,candidates=2,optimization_passes=1,
        products_per_round=128,episode_token_budget=8192,max_action_tokens=2048,max_context=32768,
        generation_batch_size=16,loss_batch_size=2,executor_workers_per_rank=8,audit_workers=32,
        cpu_threads_per_rank=4,learning_rate=5e-6,clip_epsilon=.2,kl_beta=.02,gt_weight=.1,
        loss_token_normalizer=1024.,max_grad_norm=.5,seed=17,behavior_logprob_tolerance=.25,
        stock_reward=1.,template_reward_weight=0.,reference_successor_reward=0.,
        test_used=False,learned_critic=False,entry_archive=str(archive),entry_archive_sha256=sha(archive),
        files_sha256=files,
        audit_files_sha256={path:files[path] for path in (old['train_file'],old['history_file'],
            old['indexes']['train_file'],old['indexes']['history_file'],str(stock),str(targets))},
        source_order='verified_multireaction_witness_first_then_hash_shuffle_each_eligible_source_row_once',
        gradient_estimand='route_token_sum_fixed_normalizer_global_mean_non_censored_K2_groups',
        censoring='exclude_whole_group_report_selection_bias_and_lower_bound',
        budget_semantics='generated_tokens_all_reactions_no_chemical_depth_or_import_count_cap',
        gt_semantics='all_decisions_from_each_verified_eligible_TRAIN_reference_separate_token_mean_CE',
        public_observation_contract='native_explicit_H_preserving_v1',
        authorization='2026-10-27 user stops old FlowER local EARHO and requests multi-reaction RL with GT supervision')
    validate_training_contract(cfg)
    atomic_json(output/'contract.json',cfg)
    payload=task_payload(cfg,deployment=deployment,archive=archive,contract=output/'contract.json',suffix=suffix)
    atomic_json(output/'task_config.json',payload)
    print(json.dumps(dict(contract=str(output/'contract.json'),config=str(output/'task_config.json'),
                          task_flag=payload['task_flag'])),flush=True)
    return cfg,payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('previous-contract','archive','deployment','output'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--suffix',required=True)
    p.add_argument('--gpu',choices=('H20','A100'),default='H20')
    a=p.parse_args(); prepare(a.previous_contract,a.archive,a.deployment,a.output,a.suffix,a.gpu)
