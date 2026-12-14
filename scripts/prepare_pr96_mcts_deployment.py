"""Create immutable, credential-free full-cohort task contracts on Ceph."""
import argparse
import json
from pathlib import Path
from mechet.pr96_eval_runtime import sha

SHARED = Path('/aaa/fionafyang/buddy1/whaleywang/MechET')


def write_json(path, value):
    with path.open('x') as sink:
        sink.write(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', required=True)
    p.add_argument('--code-sha', required=True)
    p.add_argument('--tag', default='20261026_01')
    p.add_argument('--single-gpu', choices=['H20', 'A100'], default='H20')
    args = p.parse_args()
    adapter = SHARED / 'outputs/agent/pr96_mech31k_earho_train10137_20261025_02/checkpoints/round-00080'
    actor_sha = 'c513cca927538402ff76e0c927c41fdb740c441815d0a45ccd46ff6e5565d618'
    if sha(adapter / 'adapter_model.safetensors') != actor_sha:
        raise ValueError('WRONG_STAGEIII_ACTOR')
    complete = json.loads((adapter / 'complete.json').read_text())
    if complete.get('next_round') != 80 or complete.get('optimizer_step') != 160:
        raise ValueError('INCOMPLETE_STAGEIII_ACTOR')
    base_manifest = SHARED / 'artifacts/pr96_qwen35_base_manifest_20261022.json'
    base = json.loads(base_manifest.read_text())
    original = json.loads((SHARED / 'outputs/submissions/pr96_mech31k_earho_train10137_20261025_02/task_config.json').read_text())
    earho = json.loads((SHARED / 'outputs/submissions/pr96_mech31k_earho_train10137_20261025_02/contract.json').read_text())
    frozen = SHARED / 'data/route_benchmarks/frozen_r1_r2_20261013'
    assets = json.loads((frozen / 'manifest.json').read_text())
    single_route = ('H20', 'AI4LSLab_KEMO_ZJK_H20', '', '') if args.single_gpu == 'H20' else ('A100', 'AI4LSLab_KEMO_QY_A100', 'qy', 'public')
    for mode, label, count, gpu, business, location, quota in [
        ('single', 'mech31k_test3120', 3120, *single_route),
        ('route', 'r1r2_full460', 460, 'A100', 'AI4LSLab_KEMO_QY_A100', 'qy', 'public')]:
        receipt = SHARED / 'outputs/submissions' / f'pr96_stage3_{label}_mcts_{args.tag}'
        receipt.mkdir(parents=True, exist_ok=False)
        if mode == 'single':
            public = SHARED / 'data/pr96_mcts_test3120_mainonly_20261026_01/public.jsonl'
            rows = [json.loads(l) for l in public.open()]
            stocks = {}
        else:
            source = frozen / 'all_targets.jsonl'
            if sha(source) != '5e2778c6fa828f25d18d2c461ab17021b4ac1519a45bf8388f7f9eb1571ed3c5':
                raise ValueError('R1R2_SOURCE_CHANGED')
            rows = [{'id': r['id'], 'product': r['product_unmapped'], 'stock': r['stock'], 'cohort': r['cohort']}
                    for line in source.open() if (r := json.loads(line))]
            public = receipt / 'public_rows.jsonl'
            with public.open('x') as sink:
                for row in rows:
                    sink.write(json.dumps(row) + '\n')
            stocks = assets['stocks']
        if len(rows) != count or len({r['id'] for r in rows}) != count:
            raise ValueError('WRONG_FULL_POPULATION')
        files = {str(public): sha(public), str(base_manifest): sha(base_manifest),
                 str(adapter/'adapter_model.safetensors'): actor_sha,
                 str(adapter/'adapter_config.json'): sha(adapter/'adapter_config.json'),
                 str(adapter/'complete.json'): sha(adapter/'complete.json')}
        for stock in stocks.values():
            path = stock['canonical_path']
            if sha(path) != stock['canonical_sha256']:
                raise ValueError('FROZEN_STOCK_CHANGED')
            files[path] = stock['canonical_sha256']
        contract = {k: earho[k] for k in ['reference_code_archive', 'reference_code_archive_sha256',
                                         'runtime_archive', 'runtime_archive_sha256']}
        contract.update(schema='pr96_stage3_full_mcts_v1', mode=mode, denominator=count,
            expected_ids=[r['id'] for r in rows], public_rows=str(public), stocks=stocks,
            adapter=str(adapter), actor_sha256=actor_sha, base_manifest=str(base_manifest),
            base_manifest_sha256=sha(base_manifest), base_path=base['snapshot'],
            world_size=4, gpu_name=gpu, cpu_workers=16, prompt_batch=4, sequence_batch=64,
            max_context=16384, code_sha=args.code_sha, files_sha256=files,
            shared_cache=str(SHARED/'outputs/eval/pr96_stage3_shared_policy_cache_v1'),
            output=str(SHARED/'outputs/eval'/f'pr96_stage3_{label}_mcts_{args.tag}'),
            stopping='renewable_windows_no_total_attempt_or_chemical_depth_cap',
            gt_used_for_generation_reward_or_stopping=False,
            ranking_topk_is_primary_metric=False)
        contract_path = receipt / 'contract.json'
        write_json(contract_path, contract)
        flag = f'meteor_mechet_pr96_stage3_{label}_mcts_4{gpu.lower()}_{args.tag}'
        task = {**original, 'business_flag': business, 'task_flag': flag,
                'readable_name': f'meteor MechET StageIII {label} electron MCTS (4x{gpu})',
                'GPUName': gpu, 'host_num': 1, 'host_gpu_num': 4, 'location': location, 'quota_type': quota,
                'task_description': 'Full-cohort frozen StageIII Qwen3.5-0.8B electronic PUCT. Public product-only roots; no GT/search reward leak. Native state/history and all raw generations, accepted/rejected edges, WAL backups and progress continuously saved. Not ranked TopK. Renewable windows, no fixed total attempt/depth/import cap. Separate ordinary server, Tencenttaiji6, own proven privateCeph init, default live stdout45s.',
                'start_cmd': "bash -lc 'TAIJI_HEARTBEAT_LABEL="+flag+" TAIJI_HEARTBEAT_SECONDS=45 TAIJI_MIRROR_PID1_STDOUT=1 exec bash "+str(SHARED/'artifacts/pr96_stage3_mcts_deploy_20261026_01/scripts/taiji_run_with_heartbeat.sh')+' bash '+str(SHARED/'artifacts/pr96_stage3_mcts_deploy_20261026_01/scripts/taiji_pr96_mcts_bootstrap.sh')+' '+args.archive+' '+sha(args.archive)+' '+str(contract_path)+"'"}
        write_json(receipt / 'task_config.json', task)
        print(json.dumps({'task': flag, 'contract': str(contract_path), 'denominator': count,
                          'gpu': gpu, 'server_count': 1}), flush=True)


if __name__ == '__main__':
    main()
