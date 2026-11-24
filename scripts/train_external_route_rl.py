"""Independent full-route Dr.GRPO with hidden reference rewards and full VALID selection."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import time

from mechet.external_route_data import file_sha, iter_records, signature
from mechet.route_training_contract import atomic_json
from mechet.route_phase_profile import phase
from mechet.route_failure_policy import reward_kwargs
from scripts.train_pr98_route_policy import (worker_lease,publish_checkpoint,
    discover_checkpoint,verify_checkpoint,emit)


def validate_public_tasks(rows):
    seen = set()
    for row in rows:
        if set(row) != {'task_id','target'}:
            raise ValueError('PRIVATE_FIELDS_IN_PUBLIC_TASK')
        if row['task_id'] in seen or not isinstance(row['target'],str) or not row['target']:
            raise ValueError('INVALID_OR_DUPLICATE_PUBLIC_TASK')
        seen.add(row['task_id'])


def training_order(rows,seed):
    validate_public_tasks(rows)
    return [r['task_id'] for r in sorted(rows,key=lambda r:signature([seed,r['task_id']]))]


def make_episodes(rows,stock,protected,cfg,version):
    from mechet.external_route_rl import TargetOnlyRouteEpisode
    validate_public_tasks(rows)
    episode_cfg = dict(behavior_version=version,max_action_tokens=cfg['max_action_tokens'],
        protected_identities=protected,concurrent_executors=cfg.get('physical_executor_concurrency',
            cfg['world_size']*cfg['executor_workers_per_rank']))
    if cfg.get('role_partition'):
        episode_cfg['role_cow_enabled']=True
    for key in ('public_observation_contract','max_consecutive_recoveries',
                'stock_material_contract','route_failure_policy'):
        if key in cfg:
            episode_cfg[key]=cfg[key]
    if 'route_memory' in cfg:
        episode_cfg['route_memory'] = cfg['route_memory']
    episode_type = TargetOnlyRouteEpisode
    if 'refit' in cfg or 'stepwise' in cfg:
        from mechet.route_refit import RefitRouteEpisode
        episode_type=RefitRouteEpisode
    namespace = version
    if '_validation_rng_namespace' in cfg:
        from mechet.external_route_validation import RefitValidationRouteEpisode, ValidationRouteEpisode
        episode_type = RefitValidationRouteEpisode if {'refit','stepwise'}.intersection(cfg) else ValidationRouteEpisode
        namespace = cfg['_validation_rng_namespace']
    if 'route_memory' in cfg:
        from mechet.route_memory_integration import MemoryTargetOnlyRouteEpisode, MemoryValidationRouteEpisode
        episode_type = (MemoryValidationRouteEpisode if '_validation_rng_namespace' in cfg
                        else MemoryTargetOnlyRouteEpisode)
    return [episode_type(episode_cfg,row['target'],stock,
                namespace+'/'+row['task_id']+'/'+str(k),cfg['seed'])
            for row in rows for k in range(1 if 'stepwise' in cfg else cfg['candidates'])]


def score_groups(rows,reports,candidates,oracle):
    if len(reports) != len(rows)*candidates:
        raise ValueError('INCOMPLETE_K_EPISODE_COLLECTION')
    groups=[]
    for i,row in enumerate(rows):
        group=[]
        for report in reports[i*candidates:(i+1)*candidates]:
            result=oracle.score(row['task_id'],report)
            if 'refit' in report:
                from copy import deepcopy
                report=deepcopy(report)
                for suffix in report['refit']['suffix_reports']:
                    from mechet.route_acceleration import SKIPPED,skipped_reward
                    scored=(skipped_reward(suffix) if suffix.get('status')==SKIPPED else oracle.score(row['task_id'],suffix))
                    suffix.update(task_id=row['task_id'],reward=scored['reward'],reward_evidence=scored)
            group.append(dict(report,task_id=row['task_id'],reward=result['reward'],reward_evidence=result))
        groups.append(group)
    return groups


def sampled_behavior_entropy(groups):
    """Monte Carlo action-token surprisal, including censored sampled tokens.

    This is a sampled-action token entropy estimator, not an exact entropy
    calculation over each full vocabulary distribution.
    """
    count=0;surprisal=0.
    for group in groups:
        for report in group:
            candidates = (candidate for slate in report['stepwise']['slates']
                          for candidate in slate['candidates']) if 'stepwise' in report else report['records']
            for record in candidates:
                values=record.get('behavior_logprobs',[])
                count+=len(values);surprisal-=sum(map(float,values))
    return dict(behavior_token_surprisal_sum=surprisal,behavior_token_surprisal_count=count,
                policy_entropy_estimate=surprisal/count if count else None,
                policy_entropy_scope='sampled_action_token_entropy_estimator_all_rollouts_including_censored')


def backend_collection_metrics(raw_path):
    """Count durable backend request attempts and actual returned generations.

    A requested receipt precedes generate(), so an interrupted attempt does not
    assert that generation completed. Context guards produce neither event.
    Existing raw journal bytes are counted on replay; reused results are not new
    model calls and no number is inferred from output-token volume.
    """
    metrics=dict(backend_generation_batches=0,backend_request_attempts=0,
                 backend_completed_batches=0,backend_completed_requests=0)
    path=Path(raw_path)
    if path.exists():
        with path.open() as reader:
            for line in reader:
                event=json.loads(line)
                if event['event']=='gpu-requested':
                    metrics['backend_generation_batches']+=1
                    metrics['backend_request_attempts']+=len(event['requests'])
                elif event['event']=='gpu-returned':
                    metrics['backend_completed_batches']+=1
                    metrics['backend_completed_requests']+=len(event['requests'])
                elif event['event']=='gpu-batch-timing':
                    for source,target in (('generation_seconds','measured_generation_seconds'),
                                          ('request_journal_seconds','request_journal_seconds'),
                                          ('return_journal_seconds','return_journal_seconds')):
                        metrics[target]=metrics.get(target,0.)+event[source]
                elif event['event']=='vllm-submitted':
                    metrics.pop('backend_generation_batches',None)
                    metrics.pop('backend_completed_batches',None)
                    metrics['backend_physical_batch_count_scope']='native_engine_internal_not_inferred_from_requests'
                    metrics['backend_request_attempts']+=1
                elif event['event']=='vllm-completed':
                    metrics['backend_completed_requests']+=1
    return metrics


def collect_round(rows,stock,protected,actor,tokenizer,cfg,directory,version):
    from mechet.route_policy_sampling import (collect_route_groups,
        read_owned_journal,recover_behavior_receipts)
    from mechet.external_route_io import ReceiptBatch,BatchedNativeRouteSampler
    from scripts.pr96_earho_contract import token_logps_batch
    import torch
    directory.mkdir(parents=True,exist_ok=True)
    binding=dict(behavior_version=version,contract_sha256=cfg['_sha'],task_ids=[r['task_id'] for r in rows])
    if '_validation_rng_namespace' in cfg:
        binding['validation_rng_namespace'] = cfg['_validation_rng_namespace']
    path=directory/'binding.json'
    if path.exists():
        if json.loads(path.read_text()) != binding:
            raise ValueError('PENDING_COLLECTION_BINDING_CHANGED')
    else:
        atomic_json(path,binding)
    episodes=make_episodes(rows,stock,protected,cfg,version)
    from mechet.route_acceleration import attach_execution_cache
    attach_execution_cache(episodes,cfg)
    if 'stepwise' in cfg:
        from mechet.route_action_feedback import tools_for_request
        from mechet.route_global_sampler import RemoteSampler
        from mechet.route_policy_protocol import route_tool_prefix
        from mechet.route_stepwise import search
        if len(episodes) != 1 or cfg.get('_policy_broker') is None:
            raise ValueError('K4 requires one native broker-owned target')
        def prompt_ids(request):
            prompt=route_tool_prefix(tokenizer,request.messages,tools_for_request(request),cfg)
            return tokenizer(prompt,add_special_tokens=False)['input_ids']
        with RemoteSampler(cfg['_policy_broker'],version+'/'+rows[0]['task_id'],cfg,
                           prompt_ids=prompt_ids) as sampler:
            if cfg.get('adaptive_population'):
                from mechet.route_adaptive import search as adaptive_search
                from mechet.route_adaptive_finish import TrainIndex
                validation = '_validation_rng_namespace' in cfg
                lane,limit = (('full',0) if validation else
                              cfg['_adaptive_lanes'][rows[0]['task_id']])
                index = None if validation else TrainIndex(cfg['train_finish_index'],episodes[0].root,
                                                            cfg.get('_train_index_ram'))
                try:
                    report=adaptive_search(episodes[0],sampler,cfg['_online_teacher'],
                        cfg['_adaptive_calibration'],cfg['stepwise'],lane,limit,index,
                        directory/'adaptive_online_scores.jsonl',score_wal=cfg.get('_score_wal'),
                        restored=cfg.get('_recovered_scores'))
                finally:
                    if index is not None:index.close()
            else:
                report=search(episodes[0],sampler,cfg['_online_teacher'],cfg['stepwise'],
                              directory/'k4_teacher_scores.jsonl')
        return [report]
    refit=None
    if 'refit' in cfg:
        from mechet.route_refit_runtime import RefitCollection
        refit=RefitCollection(episodes,cfg['refit'],
            duplicate_policy=cfg.get('acceleration',{}).get('duplicate_suffix_policy'),
            lane_config=cfg.get('acceleration',{}).get('refit_lanes'))
        episodes=refit.initial
    indexed={ep.uid:ep for ep in episodes};seen=set();journal=directory/'executed_calls.jsonl'
    for receipt in read_owned_journal(journal):
        uid=receipt['request_id'].rsplit('/r',1)[0]
        if receipt['request_id'] in seen:
            raise ValueError('DUPLICATE_EXECUTED_BEHAVIOR_RECEIPT')
        if refit:
            owner=refit.owner(receipt['request_id']);owner.accept(receipt);refit.completed(owner)
        else:indexed[uid].accept(receipt)
        seen.add(receipt['request_id'])
    if refit:episodes=refit.all
    execution_writer=ReceiptBatch(journal,cfg=cfg)
    remote=cfg.get('_policy_broker') is not None
    native=cfg.get('inference_backend','hf')=='vllm'
    if remote:
        from mechet.route_global_sampler import RemoteSampler
        from mechet.route_async_collection import collect_async_route_groups
        from mechet.route_policy_protocol import route_tool_prefix
        from mechet.route_action_feedback import tools_for_request
        def prompt_ids(request):
            prompt=route_tool_prefix(tokenizer,request.messages,tools_for_request(request),cfg)
            return tokenizer(prompt,add_special_tokens=False)['input_ids']
        sampler=RemoteSampler(cfg['_policy_broker'],version+'/'+rows[0]['task_id'],cfg,prompt_ids=prompt_ids)
        sampler.raw_path=directory/'raw_generation.jsonl'
    elif native:
        from mechet.route_vllm_backend import (VllmRouteSampler,recover_native_receipts,
                                               bind_rollout_adapter)
        from mechet.route_async_collection import collect_async_route_groups
        bind_rollout_adapter(cfg,version)
        sampler=VllmRouteSampler(cfg['_vllm_process'],tokenizer,cfg,directory/'raw_generation.jsonl')
    else:
        sampler=BatchedNativeRouteSampler(actor,tokenizer,cfg,directory/'raw_generation.jsonl',execution_writer)
    def recompute(prompt,response):
        actor.eval()
        with torch.no_grad():
            from mechet.route_precision import precision_mode
            precision_kwargs=({'precision':precision_mode(cfg)} if 'policy_precision' in cfg else {})
            return token_logps_batch(actor,[(prompt,response)],tokenizer.pad_token_id,
                                    **precision_kwargs)[0].tolist()
    recovered=({} if remote else recover_native_receipts(sampler.raw_path,version) if native
               else recover_behavior_receipts(sampler.raw_path,version,recompute))
    def record(receipt):
        if receipt['request_id'] in seen:
            raise ValueError('DUPLICATE_NEW_BEHAVIOR_RECEIPT')
        execution_writer.append(receipt);seen.add(receipt['request_id'])
    next_snapshot=0.
    def snapshot(_episode=None,*,force=False):
        nonlocal next_snapshot
        now=time.monotonic()
        if force or now>=next_snapshot:
            next_snapshot=now+30.
            counts={}
            if refit:
                from mechet.route_refit_runtime import unique_collection_counts
                counts=unique_collection_counts(episodes)
            atomic_json(directory/'collection_progress.json',dict(
                behavior_version=version,contract_sha256=cfg['_sha'],updated_unix=time.time(),
                targets=len(rows),sampled_route_episodes=len(episodes),
                completed_route_episodes=sum(ep.status is not None for ep in episodes),
                active_route_episodes=sum(ep.status is None for ep in episodes),
                model_decision_requests=counts.get('model_decision_requests',sum(len(ep.records) for ep in episodes)),
                completed_reaction_programs=counts.get('completed_reaction_programs',sum(len(ep.reactions) for ep in episodes)),
                native_stock_solved=sum(ep.status=='stock_solved' for ep in episodes),
                scheduler_metrics=dict(getattr(sampler,'scheduler_metrics',{})),
                censored_route_episodes=sum(ep.status in ('resource_censored','protected_censored') for ep in episodes),
                max_decisions_inflight=max((len(ep.records) for ep in episodes if ep.status is None),default=0),
                **({'refit_lane_counts':refit.lane_metrics()} if refit and refit.v2 else {})))
    snapshot(force=True)
    try:
        collector=collect_async_route_groups if native or remote else collect_route_groups
        reports=collector(episodes,sampler,workers=cfg['executor_workers_per_rank'],
                          journal=record,recovered=recovered,snapshot=snapshot,
                          **({'on_completed_action':refit.completed} if refit else {}),
                          **({'before_dispatch':execution_writer.flush} if (native or remote) and refit else {}))
        packed=refit.pack(reports) if refit else reports
        if remote and cfg.get('acceleration',{}).get('version')=='pr111_full_acceleration_v2':
            from mechet.route_request_accounting import request_labels
            cfg['_policy_broker'].register_request_labels(version+'/'+rows[0]['task_id'],request_labels(packed))
        return packed
    finally:
        if remote:sampler.close()
        elif native:
            sampler.close()
            cfg['_vllm_process'].rpc('drain',{}).result(timeout=cfg['_vllm_process'].timeout)
        execution_writer.flush()
        snapshot(force=True)
        metrics=backend_collection_metrics(sampler.raw_path)
        attempts=sum(len(ep.records) for ep in episodes)
        if refit:
            from mechet.route_refit_runtime import unique_collection_counts
            counts=unique_collection_counts(episodes);attempts=counts['model_decision_requests']
            metrics.update(counts,refit_additional_rollouts=len(refit.all)-len(refit.initial))
            if refit.v2:metrics['refit_lane_counts']=refit.lane_metrics()
            if cfg.get('acceleration'):
                metrics.update(duplicate_pruned_no_continuation=refit.duplicate_pruned,
                    deterministic_execution_cache=cfg['_execution_cache'].metrics())
        metrics.update(native_decision_request_attempts=attempts,
                       scheduler_metrics=dict(getattr(sampler,'scheduler_metrics',{})),
                       decision_request_metric_scope='native_policy_requests_including_physical_censor_attempts',
                       backend_metric_scope='cumulative_original_durable_gpu_receipts_including_recovered_work')
        atomic_json(directory/'collection_metrics.json',metrics)
        cfg['_last_collection_metrics']=metrics


def full_validation(rows,stock,protected,actor,tokenizer,cfg,root,checkpoint_round,actor_sha,fractions,
                    *, search=None):
    """Complete fixed VALID, then select by the declared root-level criterion.

    Each rank collects independently. The only collectives are at checkpoint
    entry and after local collection, so unequal shard/batch counts are safe.
    """
    import numpy as np
    import torch
    import torch.distributed as dist
    from mechet.external_route_rl import HiddenRouteReward
    from mechet.external_route_validation import (validation_outcomes,
        summarize_validation,selection_key)
    rank,world=dist.get_rank(),dist.get_world_size()
    protocol=cfg['validation_protocol']
    if len(rows)!=cfg['validation_targets']:
        raise ValueError('FULL_VALIDATION_DENOMINATOR_CHANGED')
    validate_public_tasks(rows)
    checkpoint_name=f'checkpoint-{checkpoint_round:06d}'
    directory=root/'validation'/checkpoint_name
    binding=dict(contract_sha256=cfg['_sha'],actor_sha256=actor_sha,
        checkpoint_round=checkpoint_round,protocol_sha256=signature(protocol),
        task_ids_sha256=signature([r['task_id'] for r in rows]),
        denominator=len(rows),fractions=fractions)
    checkpoint_path=cfg['parent'] if checkpoint_round==0 else str(root/'checkpoints'/f'round-{checkpoint_round:06d}')
    max_forks=0
    if search is not None:
        from mechet.route_refit_runtime import DEFAULTS
        cohort, mode=search
        nodes, max_forks={'small': (4, 2), 'full': (8, 16)}[mode]
        if cohort not in ('intermediate', 'joint', 'distilled') or cfg.get('route_memory'):
            raise ValueError('UNSUPPORTED_REFIT_VALIDATION_CONDITION')
        directory=root/'validation'/'refit'/cohort/mode/checkpoint_name
        refit_budget=dict(DEFAULTS,max_nodes_per_tree=nodes,max_forks_per_tree=max_forks)
        binding['refit_budget']=refit_budget
        binding['refit_lanes']=dict(credit_forks_per_tree=max_forks,exploration_forks_per_tree=0)
        binding['checkpoint_path']=checkpoint_path
    select=search is None and ('step_budget' not in cfg or len(rows)==512)
    summary_path=directory/'summary.json'
    cached=[None,None]
    if rank==0:
        try:
            directory.mkdir(parents=True,exist_ok=True)
            if summary_path.exists():
                saved=json.loads(summary_path.read_text())
                if saved['binding']!=binding or not saved['complete']:
                    raise ValueError('VALIDATION_COMPLETION_BINDING_CHANGED')
                if select:
                    update_validation_best(root,cfg['_sha'],saved,selection_key)
                cached[0]=saved
        except Exception as exc:
            cached[1]=type(exc).__name__+':'+str(exc)
    dist.broadcast_object_list(cached,src=0)
    if cached[1]:
        raise RuntimeError('COLLECTIVE_VALIDATION_CACHE_FAILED:'+cached[1])
    if cached[0] is not None:
        return cached[0]
    # Evaluation never advances the learner's RNG streams, including on errors.
    rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
             python=random.getstate(),numpy=np.random.get_state())
    was_training=actor.training
    local_outcomes=[];error='';observed_seconds=0.;local_backend={}
    emit(root,rank,'external-route-full-validation-start',checkpoint_round=checkpoint_round,
         actor_sha256=actor_sha,validation_targets=len(rows),candidates=protocol['candidates'],
         fractions=fractions,optimizer_updates_during_validation=0)
    try:
        actor.eval()
        eval_cfg=dict(cfg,seed=protocol['seed'],candidates=protocol['candidates'],
            _validation_rng_namespace=protocol['id']+':'+signature(protocol))
        if search is None:
            eval_cfg.pop('refit',None)
            eval_cfg.pop('stepwise',None)
        else:
            eval_cfg['refit']=refit_budget
            eval_cfg['acceleration']=dict(cfg['acceleration'],refit_lanes=binding['refit_lanes'])
        own=rows[rank::world]
        chunk_size=max(1,cfg['products_per_round']//world)
        version=f'validation{checkpoint_round:06d}:{actor_sha}'
        rank_dir=directory/f'rank{rank:02d}'
        with HiddenRouteReward(Path(cfg['dataset'])/'references.sqlite',stock,
                               split='validation',partial_weight=cfg['partial_reward_weight'],
                               **reward_kwargs(cfg)) as oracle:
            for batch_index,start in enumerate(range(0,len(own),chunk_size)):
                batch_rows=own[start:start+chunk_size]
                batch_dir=rank_dir/f'batch-{batch_index:05d}'
                completion=batch_dir/'outcomes.json'
                batch_binding=dict(binding,task_ids=[r['task_id'] for r in batch_rows],rank=rank)
                if completion.exists():
                    saved=json.loads(completion.read_text())
                    if saved['binding']!=batch_binding:
                        raise ValueError('VALIDATION_BATCH_BINDING_CHANGED')
                    outcomes=saved['outcomes'];seconds=saved['seconds']
                    backend=saved['backend_metrics']
                    if [v['task_id'] for v in outcomes]!=batch_binding['task_ids']:
                        raise ValueError('VALIDATION_BATCH_ROOT_ALIGNMENT')
                else:
                    began=time.monotonic()
                    eval_cfg.pop('_last_collection_metrics',None)
                    with torch.no_grad():
                        # Hidden VALID labels are absent from every collection argument.
                        reports=collect_round(batch_rows,stock,protected,actor,tokenizer,
                                              eval_cfg,batch_dir,version)
                    backend=eval_cfg.get('_last_collection_metrics')
                    if backend is None:
                        backend=backend_collection_metrics(batch_dir/'raw_generation.jsonl')
                    groups=score_groups(batch_rows,reports,protocol['candidates'],oracle)
                    atomic_json(batch_dir/'rewarded_episodes.json',groups)
                    outcomes=validation_outcomes(batch_rows,groups,protocol['candidates'],max_forks=max_forks)
                    seconds=time.monotonic()-began
                    atomic_json(completion,dict(binding=batch_binding,outcomes=outcomes,seconds=seconds,backend_metrics=backend))
                local_outcomes.extend(outcomes);observed_seconds+=seconds
                for key,value in backend.items():
                    if key.startswith('backend_') and isinstance(value,(int,float)):
                        local_backend[key]=local_backend.get(key,0)+value
                atomic_json(rank_dir/'progress.json',dict(binding=binding,
                    expected_local_roots=len(own),completed_local_roots=len(local_outcomes),
                    sampled_route_episodes=sum(v['sampled_route_episodes'] for v in local_outcomes),
                    model_decision_requests=sum(v['model_decision_requests'] for v in local_outcomes),
                    completed_reaction_programs=sum(v['completed_reaction_programs'] for v in local_outcomes),
                    verified_closed_roots=sum(v['verified_closed'] for v in local_outcomes),
                    censored_roots=sum(v['censored'] for v in local_outcomes)))
                emit(root,rank,'external-route-validation-batch-complete',checkpoint_round=checkpoint_round,
                     completed_local_roots=len(local_outcomes),expected_local_roots=len(own),
                     model_decision_requests=sum(v['model_decision_requests'] for v in local_outcomes))
    except Exception as exc:
        from mechet.external_route_runtime import record_phase_failure
        record_phase_failure(cfg,root,rank,exc,'full_validation')
        error=type(exc).__name__+':'+str(exc)
    finally:
        torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda'])
        random.setstate(rng['python']);np.random.set_state(rng['numpy'])
        actor.train(was_training)
    parts=[None]*world
    dist.all_gather_object(parts,dict(error=error,outcomes=local_outcomes,seconds=observed_seconds,backend_metrics=local_backend))
    errors=[v['error'] for v in parts]
    if any(errors):
        raise RuntimeError('COLLECTIVE_FULL_VALIDATION_FAILED:'+json.dumps(errors))
    result=[None,None]
    if rank==0:
        try:
            outcomes=[v for part in parts for v in part['outcomes']]
            summary=summarize_validation([r['task_id'] for r in rows],outcomes,protocol['candidates'])
            if not summary['complete']:
                raise ValueError('FULL_VALIDATION_COVERAGE_INCOMPLETE')
            if search is not None:
                summary['verified_closed_at_4_with_refit_lower_bound']=summary.pop('verified_closed_at_4_lower_bound')
                summary['search_budget']=mode
                summary['native_stock_closed_rate']=summary['native_stock_closed_roots']/len(rows)
                routes=summary['sampled_route_episodes']+summary['refit_suffix_episodes']
                summary['decision_requests_per_route_attempt']=summary['model_decision_requests']/routes
            for part in parts:
                for key,value in part['backend_metrics'].items():
                    summary[key]=summary.get(key,0)+value
            summary.update(binding=binding,checkpoint_round=checkpoint_round,actor_sha256=actor_sha,
                decision_request_metric_scope='native_policy_requests_including_physical_censor_attempts',
                backend_metric_scope='cumulative_original_durable_gpu_receipts_including_recovered_work',
                checkpoint_path=checkpoint_path,
                protocol=protocol,validation_reference_split='validation',
                optimizer_updates_during_validation=0,
                worker_gpu_hours_observed=sum(v['seconds'] for v in parts)/3600.,
                wall_seconds_observed=max(v['seconds'] for v in parts),
                timing_scope='completed_batch_worker_wall; interrupted_unpublished_batch_time_not_included')
            atomic_json(directory/'root_outcomes.json',sorted(outcomes,key=lambda v:v['task_id']))
            atomic_json(summary_path,summary)
            if select:
                update_validation_best(root,cfg['_sha'],summary,selection_key)
            result[0]=summary
        except Exception as exc:
            result[1]=type(exc).__name__+':'+str(exc)
    dist.broadcast_object_list(result,src=0)
    if result[1]:
        raise RuntimeError('COLLECTIVE_VALIDATION_PUBLICATION_FAILED:'+result[1])
    emit(root,rank,'external-route-full-validation-complete',checkpoint_round=checkpoint_round,
         actor_sha256=actor_sha,verified_closed_roots=result[0]['verified_closed_roots'],
         validation_denominator=len(rows),censored_roots=result[0]['censored_roots'],
         model_decision_requests=result[0]['model_decision_requests'])
    flush_phase_profile(cfg,root,rank,'validation',checkpoint_round)
    return result[0]


def update_validation_best(root, contract_sha, summary, selection_key):
    path=root/'validation'/'best_checkpoint.json'
    best=json.loads(path.read_text()) if path.exists() else None
    if best is not None and best['binding']['contract_sha256']!=contract_sha:
        raise ValueError('BEST_CHECKPOINT_CONTRACT_MISMATCH')
    if best is None or selection_key(summary)<selection_key(best):
        atomic_json(path,summary)


def compare_distillation(rows, stock, protected, actor, reference, tokenizer, cfg, root,
                         final_round, final_sha, boundaries):
    """Pair the selected Joint actor and the new distilled actor on the frozen VALID roots."""
    if len(rows) != 512:
        raise ValueError('DISTILLATION_COMPARISON_REQUIRES_FULL_VALIDATION')
    parent_path = cfg['parent']
    final_path = str(root/'checkpoints'/f'round-{final_round:06d}')
    groups = {}
    for label, model, step, digest, path in (
            ('joint', reference, 0, cfg['parent_sha256'], parent_path),
            ('distilled', actor, final_round, final_sha, final_path)):
        eval_cfg = dict(cfg, _rollout_adapter_path=path)
        groups[label] = {
            mode: full_validation(rows, stock, protected, model, tokenizer, eval_cfg, root,
                                  step, digest, boundaries[step], search=search)
            for mode, search in (('policy_only', None), ('small', (label, 'small')),
                                 ('full', (label, 'full')))
        }
    return groups


def collective_checkpoint_publish(root,version,state,writer):
    import torch.distributed as dist
    result=[None,None]
    if dist.get_rank()==0:
        try:
            saved=publish_checkpoint(root,version,state,writer)
            result[0]=file_sha(saved/'adapter_model.safetensors')
        except Exception as exc:
            result[1]=type(exc).__name__+':'+str(exc)
    dist.broadcast_object_list(result,src=0)
    if result[1]:
        raise RuntimeError('COLLECTIVE_CHECKPOINT_PUBLICATION_FAILED:'+result[1])
    return result[0]


def complete_deferred_baseline(rows,stock,protected,reference,tokenizer,cfg,root):
    """Resume original observations, using only the frozen starting reference."""
    from contextlib import ExitStack
    import torch.distributed as dist
    from mechet.external_route_schedule import (validate_deferred_baseline,
        evaluate_frozen_baseline,baseline_for_selection)
    from mechet.external_route_validation import selection_key
    code_root=Path(__file__).resolve().parents[1]
    rank,world=dist.get_rank(),dist.get_world_size()
    with ExitStack() as leases:
        error=''
        try:
            parent=validate_deferred_baseline(cfg,code_root)
            if Path(parent['output_dir']).resolve()!=Path(root).resolve():
                leases.enter_context(worker_lease(Path(parent['output_dir']),rank))
            atomic_json(root/f'baseline_continuation.rank{rank:02d}.json',dict(
                controller_contract_sha256=cfg['_sha'],parent_contract_sha256=parent['_sha'],
                parent_output=parent['output_dir'],reference_actor_sha256=cfg['parent_sha256'],
                controller_source=str(code_root),sampling_compatibility=cfg['initial_baseline']))
        except Exception as exc:error=type(exc).__name__+':'+str(exc)
        errors=[None]*world;dist.all_gather_object(errors,error)
        if any(errors):raise RuntimeError('COLLECTIVE_BASELINE_LEASE_FAILED:'+json.dumps(errors))
        summary=evaluate_frozen_baseline(cfg,code_root,rows,stock,protected,reference,tokenizer,full_validation)
    result=[None]
    if rank==0:
        try:
            selected=baseline_for_selection(cfg,summary)
            directory=root/'validation'/'checkpoint-000000';directory.mkdir(parents=True,exist_ok=True)
            atomic_json(directory/'summary.json',selected)
            path=root/'validation'/'best_checkpoint.json'
            best=json.loads(path.read_text()) if path.exists() else None
            if best is not None and best['binding']['contract_sha256']!=cfg['_sha']:
                raise ValueError('BEST_CHECKPOINT_CONTRACT_MISMATCH')
            if best is None or selection_key(selected)<selection_key(best):atomic_json(path,selected)
        except Exception as exc:result[0]=type(exc).__name__+':'+str(exc)
    dist.broadcast_object_list(result,src=0)
    if result[0]:raise RuntimeError('COLLECTIVE_BASELINE_SELECTION_FAILED:'+result[0])
    emit(root,rank,'external-route-deferred-baseline-complete',actor_sha256=cfg['parent_sha256'])


def create_phase_profile(cfg,rank,contract_sha256):
    enabled=cfg.get('phase_profiling',False)
    if type(enabled) is not bool:raise ValueError('PHASE_PROFILING_BOOL_REQUIRED')
    if not enabled:return None
    from mechet.route_phase_profile import RoutePhaseProfile
    return RoutePhaseProfile(rank,contract_sha256)


def flush_phase_profile(cfg,root,rank,kind,round_index):
    profiler=cfg.get('_phase_profile')
    if profiler is None:return None
    path=Path(root)/'runtime_profiles'/f'rank{rank:02d}'/f'{kind}-{round_index:06d}-{time.time_ns()}.json'
    try:
        return profiler.flush(path,window={'kind':kind,'round':round_index})
    except Exception as exc:
        # Optional telemetry must not replace an actor/executor/checkpoint error.
        print(json.dumps(dict(event='external-route-profile-flush-failed',rank=rank,
                              exception_type=type(exc).__name__)),flush=True)
        return None


def round_profile_kind(schedule_index,start_index):
    return 'cold' if schedule_index==start_index else 'round'


def streaming_update_summary(updates):
    if not updates or any(not row.get('optimizer_updated') for row in updates):
        raise ValueError('INCOMPLETE_STREAMING_OPTIMIZER_WINDOW')
    result=dict(updates[-1])
    result['optimizer_updates']=len(updates)
    result['window_update_metrics']=updates
    additive=('k1_process_slates','global_policy_groups','policy_groups','sampled_action_records',
              'policy_tokens','effective_local_slates','route_credit_slates',
              'historical_comparison_slates','pg_loss','reference_kl',
              'joint_route_pg_loss','historical_pg_loss')
    for key in additive:
        result[key]=sum(row.get(key,0) for row in updates)
    result['max_behavior_logprob_drift']=max(row.get('max_behavior_logprob_drift',0.) for row in updates)
    return result


def actor_startup_slot(root,cfg,roles,rank):
    """Serialize full vLLM engine startup, not just Python process launch.

    A fixed launch delay is insufficient on Ceph: each vLLM parent can spend
    several minutes importing before all EngineCore children start together.
    The successor therefore waits for a durable marker written only after the
    predecessor has answered the vLLM ready RPC.
    """
    serialized=cfg.get('actor_start_serialized',False)
    if type(serialized) is not bool:
        raise ValueError('INVALID_ACTOR_START_SERIALIZED')
    stagger=cfg.get('actor_start_stagger_seconds',0)
    if type(stagger) not in (int,float) or not 0<=stagger<=120:
        raise ValueError('INVALID_ACTOR_START_STAGGER')
    actor_index=roles['actors'].index(rank)
    if not serialized:
        if stagger:time.sleep(stagger*actor_index)
        return None
    nonce=cfg.get('_startup_nonce')
    if not isinstance(nonce,str) or not nonce:
        raise ValueError('ACTOR_STARTUP_NONCE_MISSING')
    directory=Path(root)/'runtime'/'vllm-startup'/nonce
    marker=directory/f'rank{rank:02d}.json'
    if actor_index:
        predecessor=roles['actors'][actor_index-1]
        previous=directory/f'rank{predecessor:02d}.json'
        startup_timeout=float(cfg['vllm_runtime'].get('startup_timeout_seconds',
                              cfg['vllm_runtime']['request_timeout_seconds']))
        deadline=time.monotonic()+startup_timeout*(actor_index+1)
        while not previous.exists():
            if time.monotonic()>=deadline:
                raise TimeoutError('PREDECESSOR_VLLM_STARTUP_TIMEOUT:'+str(predecessor))
            time.sleep(.5)
        value=json.loads(previous.read_text())
        expected=dict(startup_nonce=nonce,contract_sha256=cfg['_sha'],rank=predecessor,ready=True)
        if any(value.get(key)!=item for key,item in expected.items()):
            raise ValueError('PREDECESSOR_VLLM_STARTUP_MARKER_INVALID')
    return marker


def train(contract_path):
    # Select NumPy's compatible threading layer before importing MKL/Torch.
    os.environ['MKL_THREADING_LAYER']='GNU'
    # torchrun ranks share the output mount but must not contend on Triton or
    # CUDA compiler metadata.  This happens before importing FLA/Triton.
    from mechet.route_runtime_efficiency import isolate_rank_compiler_cache
    compiler_cache=isolate_rank_compiler_cache(int(os.environ.get('LOCAL_RANK','0')))
    # Activate the profile before Transformers imports FLA's decorators, and
    # require the isolated startup check before loading four model replicas.
    from mechet.route_runtime_efficiency import configure_profile,require_kernel_unit
    raw_cfg=json.loads(Path(contract_path).read_text())
    profiler=create_phase_profile(raw_cfg,int(os.environ.get('RANK','0')),file_sha(contract_path))
    if profiler is not None:raw_cfg['_phase_profile']=profiler
    raw_cfg['_rank_compiler_cache']=compiler_cache
    configure_profile(raw_cfg,Path(__file__).resolve().parents[1])
    require_kernel_unit(raw_cfg,file_sha(contract_path))
    with phase(raw_cfg,'startup.imports'):
        import numpy as np
        import torch
        import torch.distributed as dist
        from mechet.route_transformers_import import import_transformers_indexed
        transformers=import_transformers_indexed(raw_cfg)
        import peft
        import triton
        import rdkit
        from peft import PeftModel
        from transformers import AutoTokenizer
        from mechet.qwen35_protocol import load_language_model,OFFICIAL_REVISION,validate_runtime_versions
        from mechet.external_route_rl import HiddenRouteReward,optimize_routes
        from scripts.prepare_external_route_rl import verify_contract
    roles=raw_cfg.get('role_partition')
    rank,world,local=int(os.environ['RANK']),int(os.environ['WORLD_SIZE']),int(os.environ['LOCAL_RANK'])
    if roles:
        expected_gpu=raw_cfg.get('gpu_name','H20')
        if world!=raw_cfg['world_size'] or torch.cuda.device_count()!=world or expected_gpu not in torch.cuda.get_device_name(local):
            raise ValueError('ROLE_PHYSICAL_GPU_ALLOCATION_CHANGED')
        torch.cuda.set_device(local)
        dist.init_process_group('nccl',timeout=timedelta(seconds=raw_cfg['collective_timeout_seconds']))
        verified=[None,None]
        if rank==roles['learner']:
            try:verified[0]=verify_contract(contract_path)
            except Exception as exc:verified[1]=repr(exc)
        dist.broadcast_object_list(verified,src=roles['learner'])
        if verified[1]:raise RuntimeError('ROLE_CONTRACT_VERIFICATION_FAILED:'+verified[1])
        cfg=verified[0]
        startup_nonce=[str(time.time_ns())+'-'+str(os.getpid()) if rank==roles['learner'] else None]
        dist.broadcast_object_list(startup_nonce,src=roles['learner'])
        cfg['_startup_nonce']=startup_nonce[0]
    else:
        cfg=verify_contract(contract_path)
    cfg['_sha']=file_sha(contract_path)
    learns=not roles or rank==roles['learner']
    generates=not roles or rank in roles['actors']
    from mechet.route_native_admission import require_native_admission
    require_native_admission(cfg,cfg['_sha'])
    adaptive = bool(cfg.get('adaptive_population'))
    if adaptive:
        from scripts.calibrate_adaptive_pr18 import read_calibration
        cfg['_adaptive_calibration']=read_calibration(cfg)
    distill = cfg.get('distill_source')
    if distill:
        from mechet.route_joint_distillation import bind_distillation_source
        if cfg['step_budget']['arm'] != 'J-distill' or bind_distillation_source(distill['source_contract']) != distill:
            raise ValueError('PR116 distillation source changed')
        cfg['parent'] = distill['actor_directory']
        cfg['parent_sha256'] = distill['actor_sha256']
    if profiler is not None:cfg['_phase_profile']=profiler
    cfg['_rank_compiler_cache']=compiler_cache
    from mechet.route_precision import configure_precision
    cfg['_effective_policy_precision']=configure_precision(cfg)
    transformers.utils.logging.disable_progress_bar()
    validate_runtime_versions(torch_version=torch.__version__,cuda_version=torch.version.cuda,triton_version=triton.__version__)
    if transformers.__version__!='5.5.0' or peft.__version__!='0.18.1' or rdkit.__version__!='2026.03.4':
        raise ValueError('PINNED_EXTERNAL_ROUTE_RUNTIME_REQUIRED')
    if world != cfg['world_size'] or local >= torch.cuda.device_count():
        raise ValueError('DISTRIBUTED_GPU_WORLD_MISMATCH')
    if cfg['gpu_name'] not in torch.cuda.get_device_name(local):
        raise ValueError('FROZEN_GPU_ALLOCATION_CHANGED')
    from mechet.route_runtime_efficiency import verify_policy_backward_autotuner
    verify_policy_backward_autotuner(cfg)
    torch.cuda.set_device(local);torch.set_num_threads(cfg['cpu_threads_per_rank'])
    if not roles:
        dist.init_process_group('nccl',timeout=timedelta(seconds=cfg['collective_timeout_seconds']))
    root=Path(cfg['output_dir']);root.mkdir(parents=True,exist_ok=True)
    if roles:
        from mechet.route_role_pipeline import cpu_profile,load_train_index
        cpu=cpu_profile(world,cfg['executor_workers_per_rank'])
        cfg['executor_workers_per_rank']=cpu['workers_per_rank']
        cfg['_train_index_ram']=load_train_index(cfg['train_finish_index'])
        cfg['single_role_learner']=True
        atomic_json(root/f'placement-rank{rank:02d}.json',dict(
            rank=rank,host=1,roles=roles,cpu=cpu,physical_gpu=torch.cuda.get_device_name(local),
            vram_bytes=torch.cuda.get_device_properties(local).total_memory,
            optimizer_targets=cfg['products_per_round'],scorer_batch_width=cfg['score_max_candidates']))
    dataset=Path(cfg['dataset'])
    rows=list(iter_records(dataset/'training.jsonl'));validate_public_tasks(rows)
    if len(rows) != cfg['train_targets']:
        raise ValueError('FULL_TRAINING_DENOMINATOR_CHANGED')
    stock=set((dataset/'stock.txt').read_text().splitlines())
    protected=json.loads((dataset/'training_protected_identities.json').read_text())
    validation_protected=json.loads((dataset/'validation_protected_identities.json').read_text())
    byid={r['task_id']:r for r in rows}
    if adaptive:
        from mechet.route_adaptive_schedule import population
        ids,validation_rows,cfg['_adaptive_lanes']=population(cfg,byid)
    elif 'step_budget' in cfg:
        from mechet.route_joint_schedule import population, VALIDATION_COUNTS
        ids,validation_rows=population(cfg,byid)
    else:
        ids=training_order(rows,cfg['seed'])
        validation_rows=list(iter_records(dataset/'validation.jsonl'))
    validate_public_tasks(validation_rows)
    if len(validation_rows)!=cfg['validation_targets']:
        raise ValueError('FULL_VALIDATION_DENOMINATOR_CHANGED')
    schedule=[(epoch,ids[i:i+cfg['products_per_round']]) for epoch in range(cfg['epochs'])
              for i in range(0,len(ids),cfg['products_per_round'])]
    plan_v2=cfg.get('planning_multistep_v2')
    if plan_v2 and plan_v2.get('max_optimizer_steps'):
        schedule=schedule[:int(plan_v2['max_optimizer_steps'])]
    order_sha=signature(schedule)
    from mechet.external_route_validation import validation_boundaries
    from mechet.external_route_schedule import deferred,validation_due,required_prior_validations
    boundaries=validation_boundaries(schedule,cfg['validation_protocol']['fractions'])
    if plan_v2 and plan_v2.get('validation_steps'):
        vsteps=sorted({int(s) for s in plan_v2['validation_steps'] if 0<=int(s)<=len(schedule)})
        boundaries={step:[step/max(len(schedule),1)] for step in vsteps}
    elif adaptive:
        boundaries={step:[step/len(schedule)] for step in (0,64,256,len(schedule))}
    elif 'step_budget' in cfg:
        boundaries={step:[step/64.] for step in VALIDATION_COUNTS
                    if 'stepwise' not in cfg or step in (0,64)}
    def validation_count(step):
        return VALIDATION_COUNTS[step] if 'step_budget' in cfg and not adaptive else len(validation_rows)
    def evaluate(step,actor_sha):
        count=validation_count(step)
        args=(validation_rows[:count],stock,validation_protected,actor,tokenizer,
              dict(cfg,validation_targets=count),root,step,actor_sha,boundaries[step])
        if roles:
            from mechet.route_stepwise_validation import validate_stepwise
            result=validate_stepwise(validation_rows,stock,validation_protected,actor,tokenizer,cfg,root,step,actor_sha)
            if not plan_v2:
                adapter=cfg['_rollout_adapter_path']
                cfg['_rollout_adapter_path']=cfg['parent']
                try:
                    validate_stepwise(validation_rows,stock,validation_protected,reference,tokenizer,cfg,
                                      root,0,cfg['parent_sha256'])
                finally:
                    cfg['_rollout_adapter_path']=adapter
            return result
        result=full_validation(*args)
        if step==16 and cfg.get('step_budget',{}).get('arm') in ('JR','J'):
            full_validation(*args,search=('intermediate','small'))
        if adaptive and step:
            from mechet.route_stepwise_validation import validate_stepwise
            validate_stepwise(validation_rows,stock,validation_protected,actor,tokenizer,cfg,root,step,actor_sha)
            adapter=cfg['_rollout_adapter_path']
            cfg['_rollout_adapter_path']=cfg['parent']
            try:
                validate_stepwise(validation_rows,stock,validation_protected,reference,tokenizer,cfg,
                                  root,0,cfg['parent_sha256'])
            finally:
                cfg['_rollout_adapter_path']=adapter
        return result
    reward_type=HiddenRouteReward
    from mechet.route_process_reward import ALGORITHM as PROCESS_ALGORITHM
    if cfg['algorithm']==PROCESS_ALGORITHM:
        from mechet.route_process_reward import ProcessRouteReward
        reward_type=ProcessRouteReward
    with worker_lease(root,rank), reward_type(dataset/'references.sqlite',stock,
                                partial_weight=cfg['partial_reward_weight'],
                                **reward_kwargs(cfg,process=cfg['algorithm']==PROCESS_ALGORITHM)) as oracle:
        checkpoint=discover_checkpoint(root,cfg['_sha'])
        continuation=cfg.get('checkpoint_continuation')
        continued_from_source=bool(continuation)
        if checkpoint:
            state=verify_checkpoint(checkpoint,cfg['_sha'])
        elif continuation:
            required={'source_contract','source_contract_sha256','source_output','checkpoint',
                      'checkpoint_round','optimizer_step','actor_sha256'}
            if set(continuation)!=required:
                raise ValueError('INVALID_CHECKPOINT_CONTINUATION_SCHEMA')
            source_contract=Path(continuation['source_contract']).resolve()
            source_output=Path(continuation['source_output']).resolve()
            checkpoint=Path(continuation['checkpoint']).resolve()
            if (file_sha(source_contract)!=continuation['source_contract_sha256']
                    or json.loads(source_contract.read_text())['output_dir']!=str(source_output)
                    or checkpoint.parent!=source_output/'checkpoints'
                    or checkpoint.name!=f"round-{continuation['checkpoint_round']:06d}"):
                raise ValueError('CHECKPOINT_CONTINUATION_BINDING_CHANGED')
            state=verify_checkpoint(checkpoint,continuation['source_contract_sha256'])
            if (state['next_round']!=continuation['checkpoint_round']
                    or state['optimizer_step']!=continuation['optimizer_step']
                    or file_sha(checkpoint/'adapter_model.safetensors')!=continuation['actor_sha256']):
                raise ValueError('CHECKPOINT_CONTINUATION_STATE_CHANGED')
        else:
            state=None
        if state and state['training_order_sha256'] != order_sha:
            raise ValueError('RESUME_FULL_TRAINING_ORDER_CHANGED')
        init_adapter=cfg.get('initial_adapter')
        if init_adapter:
            init_path=Path(init_adapter).resolve()
            if file_sha(init_path/'adapter_model.safetensors')!=cfg.get('initial_adapter_sha256'):
                raise ValueError('INITIAL_ADAPTER_SHA_MISMATCH')
        else:
            init_path=None
        with phase(cfg,'startup.model_load'):
            tokenizer=AutoTokenizer.from_pretrained(cfg['base_path'],revision=OFFICIAL_REVISION,local_files_only=True)
            tokenizer.padding_side='left'
            if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
            cfg['pad_token_id']=tokenizer.pad_token_id
            actor=reference=optimizer=None
            if learns:
                actor,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
                actor=PeftModel.from_pretrained(actor,checkpoint or init_path or cfg['parent'],is_trainable=True).to(local)
                reference,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
                reference=PeftModel.from_pretrained(reference,cfg['parent'],is_trainable=False).to(local).eval()
                for p in reference.parameters():p.requires_grad_(False)
                for m in actor.modules():
                    if isinstance(m,torch.nn.Dropout):m.p=0.
                actor.eval()
                optimizer=torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad],
                    lr=cfg['learning_rate'],betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'],
                    weight_decay=cfg['weight_decay'])
        if learns and cfg.get('policy_backward_warmup'):
            from mechet.route_training_memory import warm_policy_backward
            with phase(cfg,'startup.policy_backward_warmup'):
                warmup=warm_policy_backward(actor,cfg)
            warmup.update(verify_policy_backward_autotuner(cfg,require_cache=True))
            atomic_json(root/f'policy-backward-warmup-rank{rank:02d}.json',dict(
                contract_sha256=cfg['_sha'],rank=rank,**warmup))
        start,step=(state['next_round'],state['optimizer_step']) if state else (0,0)
        actor_sha=(file_sha(checkpoint/'adapter_model.safetensors') if state else
                   cfg['initial_adapter_sha256'] if init_path else cfg['parent_sha256'])
        cfg['_rollout_adapter_path']=str(checkpoint or init_path or cfg['parent'])
        if generates and cfg.get('inference_backend','hf')=='vllm':
            marker=actor_startup_slot(root,cfg,roles,rank) if roles else None
            from mechet.route_vllm_backend import start_vllm_process
            start_vllm_process(cfg)
            if marker is not None:
                atomic_json(marker,dict(startup_nonce=cfg['_startup_nonce'],
                    contract_sha256=cfg['_sha'],rank=rank,ready=True,ready_unix=time.time()))
        if state:
            if learns:
                optimizer.load_state_dict(torch.load(checkpoint/'optimizer.pt',
                                                     map_location=f'cuda:{local}',weights_only=False))
            rng=torch.load(checkpoint/'rng.pt',map_location='cpu',weights_only=False)[rank]
            torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda'])
            random.setstate(rng['python']);np.random.set_state(rng['numpy'])
        else:
            torch.manual_seed(cfg['seed']+rank);random.seed(cfg['seed']+rank);np.random.seed(cfg['seed']+rank)
        if not roles:
            for p in actor.parameters():
                if p.requires_grad:dist.broadcast(p.data,src=0)
        role=('learner' if learns else 'actor' if generates else 'scorer') if roles else 'actor'
        emit(root,rank,f'external-route-{role}-ready',parent_sha256=cfg['parent_sha256'],
             actor_sha256=actor_sha,actor_directory=str(checkpoint or cfg['parent']),
             algorithm=cfg['algorithm'],contract_sha256=cfg['_sha'],
             gpu_name=torch.cuda.get_device_name(local),visible_gpu_count=torch.cuda.device_count(),
             torch_version=torch.__version__,transformers_version=transformers.__version__,
             peft_version=peft.__version__,rdkit_version=rdkit.__version__,
             train_targets=len(ids),total_rounds=len(schedule),next_round=start,teacher_action_tokens=0)
        flush_phase_profile(cfg,root,rank,'startup',start)
        if cfg.get('profile_replay'):
            if start or actor_sha != cfg['parent_sha256']:
                raise ValueError('teacher profile must start from the frozen parent')
            from mechet.route_joint_profile import run_profile
            verdict=run_profile(cfg,actor,reference,optimizer,local,root)
            emit(root,rank,'teacher-profile-complete',status=verdict)
            if '_vllm_process' in cfg:cfg['_vllm_process'].close()
            dist.barrier();dist.destroy_process_group()
            return
        # A checkpoint can have been published immediately before an interrupted
        # scheduled validation. Complete that validation before the next update.
        prior_error=''
        try:
            for boundary in required_prior_validations(cfg,boundaries,start):
                if boundary<start:
                    validation_folder='validation-adaptive-finish' if roles and boundary else 'validation'
                    inherited=(continued_from_source and boundary<=continuation['checkpoint_round'])
                    validation_root=Path(continuation['source_output']) if inherited else root
                    expected_contract=(continuation['source_contract_sha256'] if inherited else cfg['_sha'])
                    prior=validation_root/validation_folder/f'checkpoint-{boundary:06d}'/'summary.json'
                    if not prior.exists():
                        raise ValueError('REQUIRED_PRIOR_FULL_VALIDATION_MISSING:'+str(boundary))
                    previous=json.loads(prior.read_text())
                    if (not previous['complete'] or previous['binding']['contract_sha256']!=expected_contract
                            or previous['denominator']!=validation_count(boundary)):
                        raise ValueError('REQUIRED_PRIOR_FULL_VALIDATION_INVALID:'+str(boundary))
        except Exception as exc:
            prior_error=type(exc).__name__+':'+str(exc)
        prior_errors=[None]*world;dist.all_gather_object(prior_errors,prior_error)
        if any(prior_errors):
            raise RuntimeError('COLLECTIVE_REQUIRED_PRIOR_VALIDATION_FAILED:'+json.dumps(prior_errors))
        if deferred(cfg):
            emit(root,rank,'external-route-train-first',initial_baseline='deferred_after_training',
                 prior_validation_output=cfg['initial_baseline']['parent_output'],optimizer_step=step)
        if validation_due(cfg,boundaries,start):
            if start==0 and 'step_budget' in cfg and not distill and not init_path:
                from mechet.route_joint_schedule import common_baseline
                message=[None]
                if rank==0:
                    try:common_baseline(cfg,validation_rows,root)
                    except Exception as exc:message[0]=repr(exc)
                dist.broadcast_object_list(message,src=0)
                if message[0]:raise ValueError(message[0])
            else:evaluate(start,actor_sha)
        skip_until=start
        for index in range(start,len(schedule)):
            if index<skip_until:
                continue
            pipeline=max(1,int(cfg.get('learner_pipeline_rounds',1))) if roles else 1
            stop=min(index+pipeline,len(schedule))
            # Never jump across a scheduled validation or epoch boundary.
            stop=min([stop,*[n for n in boundaries if index<n<stop]])
            epoch=schedule[index][0]
            for n in range(index+1,stop):
                if schedule[n][0]!=epoch:
                    stop=n;break
            units=[schedule[n][1] for n in range(index,stop)]
            chunk=[task for unit in units for task in unit]
            window_count=len(units);next_index=index+window_count;skip_until=next_index
            own=[byid[k] for k in chunk[rank::world]]
            collector = reference if distill else actor
            if distill:
                cfg['_rollout_adapter_path'] = distill['actor_directory']
            version=f'round{index:06d}:{cfg["parent_sha256"] if distill else actor_sha}'
            directory=root/f'round-{index:06d}'/f'rank{rank:02d}'
            window_began=time.monotonic();began=window_began;error='';groups=[]
            if roles and learns:
                from mechet.route_stepwise_learner import optimize_stepwise
                from mechet.external_route_runtime import require_route_update
                from mechet.route_role_pipeline import load_owned_groups
                def learner_window(broker):
                    torch.cuda.set_device(local)
                    updates=[]
                    for unit_index,unit in enumerate(units,index):
                        durable=None
                        while durable is None:
                            durable=broker.wait_targets(unit,.25)
                        read_began=time.monotonic()
                        actual=load_owned_groups([row['result_path'] for row in durable],unit)
                        loaded=time.monotonic()
                        stats=require_route_update(optimize_stepwise(actor,reference,optimizer,actual,cfg))
                        stats.update(learner_roots=len(actual),learner_unit=unit_index,
                            behavior_update_lag=unit_index-index,
                            learner_receipt_read_seconds=loaded-read_began,
                            learner_compute_seconds=time.monotonic()-loaded)
                        updates.append(stats)
                    return updates
                cfg['_learner_window_callback']=learner_window
            try:
                # The oracle is deliberately absent from the collection API.
                from mechet.external_route_runtime import run_recorded
                with phase(cfg,'collection.total',targets=len(own)):
                    if cfg.get('acceleration'):
                        from mechet.route_distributed_collection import collect_distributed_round
                        groups=run_recorded(contract_path,lambda _:collect_distributed_round(
                            [byid[k] for k in chunk],stock,protected,collector,tokenizer,cfg,
                            root/f'round-{index:06d}',version,oracle),rank=rank)
                        reports=None
                    else:
                        reports=run_recorded(contract_path,
                            lambda _:collect_round(own,stock,protected,collector,tokenizer,cfg,directory,version),rank=rank)
                with phase(cfg,'reward.score',groups=len(own)):
                    if reports is not None:groups=score_groups(own,reports,cfg['candidates'],oracle)
                if not roles:
                    with phase(cfg,'reward.persist'):
                        atomic_json(directory/'rewarded_episodes.json',groups)
            except Exception as exc:
                error=type(exc).__name__+':'+str(exc)
            errors=[None]*world
            with phase(cfg,'sync.collective'):
                dist.all_gather_object(errors,error)
            if any(errors):raise RuntimeError('COLLECTIVE_ROUTE_COLLECTION_FAILED:'+json.dumps(errors))
            sampling_seconds=time.monotonic()-began
            if roles:
                update=[None,None]
                if learns:
                    try:
                        cfg.pop('_learner_window_callback',None)
                        cfg.pop('_collected_group_paths',None)
                        update[0]=streaming_update_summary(cfg.pop('_learner_window_result'))
                    except Exception as exc:
                        update[1]=repr(exc)
                dist.broadcast_object_list(update,src=roles['learner'])
                if update[1]:raise RuntimeError('ROLE_LEARNER_UPDATE_FAILED:'+update[1])
                stats=(update[0] if learns else
                       dict(optimizer_updated=True,optimizer_updates=update[0]['optimizer_updates']))
            elif 'stepwise' in cfg:
                from mechet.route_stepwise_learner import optimize_stepwise
                with phase(cfg,'learner.total',groups=len(own)):
                    stats=optimize_stepwise(actor,reference,optimizer,groups,cfg)
                from mechet.external_route_runtime import require_route_update
                require_route_update(stats)
            elif distill:
                from mechet.route_joint_distillation import prepare_distill_examples
                from mechet.route_self_distill_runtime import distillation_update
                prep_error = ''
                try:
                    targets, coverage = prepare_distill_examples(
                        groups, cfg, [byid[k] for k in chunk], version, tokenizer.eos_token_id, oracle)
                    atomic_json(directory/'distillation_targets.json', dict(
                        source_actor_sha=distill['actor_sha256'], coverage=coverage, targets=targets))
                except Exception as exc:
                    prep_error = type(exc).__name__ + ':' + str(exc)
                prep_errors = [None] * world
                dist.all_gather_object(prep_errors, prep_error)
                if any(prep_errors):
                    raise RuntimeError('COLLECTIVE_DISTILLATION_PREPARATION_FAILED:' + json.dumps(prep_errors))
                with phase(cfg, 'learner.distillation', groups=len(groups)):
                    stats = distillation_update(actor, optimizer, targets, dict(
                        cfg, actual_actor_sha=distill['actor_sha256'],
                        source_actor_sha=distill['actor_sha256'], eos_token_id=tokenizer.eos_token_id))
                stats['distillation_coverage'] = coverage
            else:
                joint_metrics={}
                if cfg.get('joint_forward'):
                    from mechet.route_joint_phase import attach_joint_evidence
                    joint_metrics=attach_joint_evidence(groups,cfg)
                    atomic_json(directory/'joint_rewarded_episodes.json',groups)
                with phase(cfg,'learner.total',groups=len(groups)):
                    stats=optimize_routes(actor,reference,optimizer,groups,cfg)
                if joint_metrics:stats['joint_teacher']=joint_metrics
                from mechet.external_route_runtime import require_route_update
                require_route_update(stats)
            step+=int(stats.get('optimizer_updates',stats['optimizer_updated']))
            stats.update(sampled_behavior_entropy(groups))
            stats.update(cfg.get('_last_collection_metrics',{}))
            stats.update(sampling_seconds=sampling_seconds,targets=len(groups) if roles else len(own),
                sampled_route_episodes=sum(len(g) for g in groups),
                model_decision_requests=sum(
                    sum(len(s['candidates']) for s in r['stepwise']['slates'])
                    if 'stepwise' in r else len(r['records']) for g in groups for r in g),
                completed_reaction_programs=sum(len(r['reactions']) for g in groups for r in g),
                native_stock_solved=sum(r['status']=='stock_solved' for g in groups for r in g),
                verified_stock_solved=sum(r['reward_evidence']['verified_stock_closed'] for g in groups for r in g),
                teacher_action_tokens=0)
            parts=[None]*world
            with phase(cfg,'sync.collective'):
                dist.all_gather_object(parts,stats)
            rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state())
            rngs=[None]*world
            with phase(cfg,'sync.collective'):
                dist.all_gather_object(rngs,rng)
            def writer(path):
                actor.save_pretrained(path,safe_serialization=True)
                torch.save(optimizer.state_dict(),path/'optimizer.pt');torch.save(rngs,path/'rng.pt')
            with phase(cfg,'checkpoint.publish'):
                actor_sha=collective_checkpoint_publish(root,next_index,dict(contract_sha256=cfg['_sha'],next_round=next_index,
                        optimizer_step=step,training_order_sha256=order_sha,epoch=epoch,
                        visited_target_episodes=sum(len(v) for _,v in schedule[:next_index]),round_metrics=parts),writer)
            cfg['_rollout_adapter_path']=str(root/'checkpoints'/f'round-{next_index:06d}')
            if roles and learns:
                elapsed=time.monotonic()-window_began
                atomic_json(root/'latest_throughput.json',dict(checkpoint_round=next_index,
                    actor_sha256=actor_sha,optimizer_targets=len(chunk),roles=roles,
                    optimizer_updates=window_count,behavior_update_lag_max=window_count-1,
                    wall_seconds=elapsed,h20_hours=world*elapsed/3600.,
                    targets_per_hour=len(chunk)*3600./elapsed,
                    qwen_model_decisions=sum(p['model_decision_requests'] for p in parts),
                    stock_closed_full_routes=sum(p['native_stock_solved'] for p in parts),
                    parts=parts))
            emit(root,rank,'external-route-round-complete',round=next_index,total_rounds=len(schedule),
                 train_denominator=len(ids),epoch=epoch,optimizer_step=step,actor_sha256=actor_sha,metrics=parts)
            flush_phase_profile(cfg,root,rank,round_profile_kind(index,start),next_index)
            if validation_due(cfg,boundaries,next_index):
                evaluate(next_index,actor_sha)
        if distill and not step:
            raise RuntimeError('NO_ELIGIBLE_DISTILLATION_TARGETS_IN_TRAIN_POPULATION')
        if 'stepwise' in cfg and not adaptive:
            from mechet.route_stepwise_validation import validate_stepwise
            final_adapter=cfg['_rollout_adapter_path']
            validate_stepwise(validation_rows,stock,validation_protected,actor,tokenizer,cfg,
                              root,64,actor_sha)
            cfg['_rollout_adapter_path']=cfg['parent']
            try:
                validate_stepwise(validation_rows,stock,validation_protected,reference,tokenizer,cfg,
                                  root,0,cfg['parent_sha256'])
            finally:
                cfg['_rollout_adapter_path']=final_adapter
        comparison=compare_distillation(validation_rows,stock,validation_protected,
            actor,reference,tokenizer,cfg,root,len(schedule),actor_sha,boundaries) if distill else None
        if deferred(cfg):
            complete_deferred_baseline(validation_rows,stock,validation_protected,reference,tokenizer,cfg,root)
        completion_error=[None]
        if rank==0:
            try:
                extra = dict(optimizer_updates=step, distill_source=distill,
                             paired_validation=comparison,
                             distilled_checkpoint=str(root/'checkpoints'/f'round-{len(schedule):06d}')) if distill else {}
                atomic_json(root/'completion.json',dict(contract_sha256=cfg['_sha'],train_targets=len(ids),
                    epochs=cfg['epochs'],visited_target_episodes=len(ids)*cfg['epochs'],actor_sha256=actor_sha,
                    validation_targets=len(validation_rows),
                    selected_checkpoint=json.loads((root/(
                        'validation-adaptive-finish' if roles else 'validation')/'best_checkpoint.json').read_text()),
                    chemical_benchmark_improvement='NOT_EVALUATED', **extra))
            except Exception as exc:
                completion_error[0]=type(exc).__name__+':'+str(exc)
        dist.broadcast_object_list(completion_error,src=0)
        if completion_error[0]:
            raise RuntimeError('COLLECTIVE_TRAINING_COMPLETION_PUBLICATION_FAILED:'+completion_error[0])
    if '_train_index_ram' in cfg:cfg['_train_index_ram'].close()
    if '_online_teacher' in cfg:cfg['_online_teacher'].close()
    if '_vllm_process' in cfg:cfg['_vllm_process'].close()
    dist.barrier();dist.destroy_process_group()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract',required=True,type=Path)
    from mechet.external_route_runtime import worker_main
    contract=parser.parse_args().contract
    worker_main(contract,train)
