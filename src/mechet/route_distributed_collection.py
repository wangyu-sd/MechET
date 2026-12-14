"""Dynamic whole-target leases plus same-version GPU inference for all owners."""
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from dataclasses import asdict
import json
import os
from pathlib import Path
from threading import Thread

from .external_route_data import file_sha,signature
from .route_training_contract import atomic_json


def owner_collection_config(cfg,broker,cache):
    return dict(cfg,_policy_broker=broker,_execution_cache=cache,executor_workers_per_rank=1,
                physical_executor_concurrency=cfg['world_size']*cfg['executor_workers_per_rank'])


def collect_owned_targets(broker,rank,directory,collect,*,workers=16,candidates=4):
    directory=Path(directory)
    def work(job):
        row=job['task'];target_dir=directory/'groups'/signature(row['task_id'])
        try:
            groups=collect(row,target_dir)
            if len(groups)!=1 or len(groups[0])!=candidates:raise ValueError('DYNAMIC_GROUP_SIZE_MISMATCH')
            path=target_dir/'scored_group.json';atomic_json(path,groups[0])
            broker.finish(job['lease_id'],rank,str(path),file_sha(path))
        except BaseException as exc:
            broker.fail(type(exc).__name__+':'+str(exc));raise
    with ThreadPoolExecutor(workers) as pool:
        pending=set();exhausted=False
        while pending or not exhausted:
            # One dispatcher connection per rank owns dynamic leasing.  Worker
            # threads retain full target execution/GPU-request concurrency but
            # never create hundreds of Manager claim connections at tail-off.
            while not exhausted and len(pending)<workers:
                job=broker.claim(rank)
                if job is None:
                    exhausted=True
                else:
                    pending.add(pool.submit(work,job))
            if pending:
                completed,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in completed:future.result()
    return [json.loads(Path(r['result_path']).read_text()) for r in broker.results() if r['rank']==rank]


def collect_distributed_round(rows,stock,protected,actor,tokenizer,cfg,directory,version,oracle):
    import torch
    import torch.distributed as dist
    from scripts.train_external_route_rl import collect_round,score_groups,backend_collection_metrics
    from .route_work_broker import WorkBroker
    from .route_global_sampler import broker_server,connect_broker,serve_gpu,LockedTokenizer
    from .route_gpu_backend import make_gpu_sampler,close_gpu_sampler,recover_gpu_journal
    from scripts.pr96_earho_contract import token_logps_batch
    rank,world=dist.get_rank(),dist.get_world_size()
    stepwise=cfg.get('stepwise')
    roles=cfg.get('role_partition')
    generating=not roles or rank in roles['actors']
    scoring=not roles or rank in roles['scorers']
    scorer_server=wal=None
    if int(os.environ.get('LOCAL_WORLD_SIZE',world))!=world:
        raise ValueError('PR111_FIRST_VERSION_REQUIRES_SINGLE_FOUR_GPU_HOST')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    server=None;control=[None];error=''
    if rank==0:
        try:
            from .route_acceleration import dispatch_settings
            settings=dispatch_settings(cfg)
            if roles:
                settings['gpu_count']=len(roles['actors'])
            state=WorkBroker(rows,actor_version=version,contract_sha=cfg['_sha'],journal_path=directory/'claims.jsonl',
                             dispatch=settings)
            # Restore physical GPU work once, regardless of which CPU owner or
            # GPU receives the request after restart. No fresh sample is forged.
            def recompute(p,r):
                from .route_precision import precision_mode
                with torch.no_grad():
                    return token_logps_batch(actor,[(p,r)],cfg['pad_token_id'],precision=precision_mode(cfg))[0].tolist()
            for gpu in range(world):
                path=directory/f'gpu-rank{gpu:02d}.jsonl'
                for request,value in recover_gpu_journal(path,version,cfg,recompute):
                    state.seed_result(request,value)
            if not stepwise and cfg.get('acceleration',{}).get('version')=='pr111_full_acceleration_v2':
                from .route_request_accounting import restore_finished_request_labels
                restore_finished_request_labels(state,version)
            server,address,key=broker_server(state,host='127.0.0.1')
            control[0]=dict(address=address,key=key,error='')
        except BaseException as exc:control[0]=dict(error=type(exc).__name__+':'+str(exc))
    dist.broadcast_object_list(control,src=0)
    if control[0]['error']:raise RuntimeError('DYNAMIC_BROKER_START_FAILED:'+control[0]['error'])
    broker=worker=sampler=None
    endpoint=None
    try:
        broker=connect_broker(control[0]['address'],control[0]['key'])
        tokenizer=LockedTokenizer(tokenizer)
        if stepwise and scoring and '_online_teacher' not in cfg:
            import atexit
            from .route_stepwise_teacher import OnlineTeacher
            cfg['_online_teacher']=OnlineTeacher(cfg['stepwise_teacher'],rank,
                Path(cfg['output_dir'])/f'online-teacher-rank{rank:02d}.log')
            atexit.register(cfg['_online_teacher'].close)
        if roles and scoring:
            scorer_server,address,key=broker_server(cfg['_online_teacher'],host='127.0.0.1')
            endpoint=(address,key)
        if generating:
            sampler=make_gpu_sampler(actor,tokenizer,cfg,directory,version,rank)
            slot=roles['actors'].index(rank) if roles else rank
            worker=Thread(target=serve_gpu,args=(broker,sampler,slot),daemon=True);worker.start()
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)
    startup=[None]*world;dist.all_gather_object(startup,(error,endpoint))
    startup_errors=[row[0] for row in startup]
    if any(startup_errors):
        if broker:broker.fail(json.dumps(startup_errors))
        if worker and worker.ident is not None:worker.join(timeout=5)
        if sampler is not None and (worker is None or not worker.is_alive()):close_gpu_sampler(sampler,cfg)
        if server:server.stop_event.set()
        if scorer_server:scorer_server.stop_event.set()
        raise RuntimeError('DYNAMIC_WORKER_START_FAILED:'+json.dumps(startup_errors))
    groups=[]
    learner_thread=None;learner_result=[None,None]
    try:
        from .route_execution_cache import ExecutionCache
        cache=ExecutionCache(cfg['acceleration']['execution_cache_capacity'])
        extra={}
        if roles:
            from .route_role_pipeline import ScorerProxy,ScoreJournal,recover_scores
            # All owners see committed scores from prior interrupted attempts.
            # No rank opens the new writers until rank zero repairs torn tails.
            recovered=[None,None]
            if rank==0:
                try:recovered[0]=recover_scores(sorted(directory.glob('online-rank*.jsonl')))
                except Exception as exc:recovered[1]=repr(exc)
            dist.broadcast_object_list(recovered,src=0)
            if recovered[1]:
                raise RuntimeError(recovered[1])
            wal=ScoreJournal(directory/f'online-rank{rank:02d}.jsonl')
            extra=dict(_online_teacher=ScorerProxy([row[1] for row in startup if row[1] is not None]),
                       _score_wal=wal,_recovered_scores=recovered[0])
        def collect(row,target_dir):
            local=owner_collection_config(cfg,broker,cache)
            local.update(extra)
            reports=collect_round([row],stock,protected,actor,tokenizer,local,target_dir,version)
            # SQLite connections are thread-owned; never use the main learner's
            # hidden-reference connection from a target worker.
            from .route_failure_policy import reward_kwargs
            from .route_process_reward import ALGORITHM
            replay_process=cfg['algorithm']==ALGORITHM and oracle.split=='training' and not cfg.get('adaptive_population')
            from .external_route_rl import HiddenRouteReward
            oracle_type=HiddenRouteReward if cfg.get('adaptive_population') else type(oracle)
            with oracle_type(Path(cfg['dataset'])/'references.sqlite',stock,
                    split=oracle.split,partial_weight=cfg['partial_reward_weight'],
                    **reward_kwargs(cfg,process=replay_process)) as own_oracle:
                return score_groups([row],reports,1 if stepwise else cfg['candidates'],own_oracle)
        callback=cfg.get('_learner_window_callback')
        if roles and rank==roles['learner'] and callback is not None:
            def learn_during_collection():
                try:learner_result[0]=callback(broker)
                except BaseException as exc:
                    learner_result[1]=type(exc).__name__+':'+str(exc)
                    broker.fail(learner_result[1])
            learner_thread=Thread(target=learn_during_collection,daemon=True)
            learner_thread.start()
        groups=collect_owned_targets(broker,rank,directory,collect,workers=cfg['executor_workers_per_rank'],
                                     candidates=1 if stepwise else cfg['candidates'])
        # Waiting is CPU RPC, not an NCCL polling kernel competing with a GPU
        # that is still serving other owners' requests.
        while not broker.wait_collection(.25):pass
        if rank==0:broker.stop()
    except BaseException as exc:
        error=type(exc).__name__+':'+str(exc);broker.fail(error)
    if worker is not None:
        worker.join(timeout=cfg.get('collective_timeout_seconds',604800))
        if worker.is_alive():
            error='GPU_OWNER_DID_NOT_STOP_BEFORE_LEARNER';broker.fail(error)
        else:
            try:close_gpu_sampler(sampler,cfg)
            except BaseException as exc:
                error=type(exc).__name__+':'+str(exc);broker.fail(error)
    if wal is not None:
        try:wal.close()
        except BaseException as exc:
            error=type(exc).__name__+':'+str(exc);broker.fail(error)
    if learner_thread is not None:
        learner_thread.join(timeout=cfg.get('collective_timeout_seconds',604800))
        if learner_thread.is_alive():
            error='STREAMING_LEARNER_DID_NOT_FINISH';broker.fail(error)
        elif learner_result[1]:
            error=learner_result[1]
        else:
            cfg['_learner_window_result']=learner_result[0]
    # Another worker may have failed after its local CPU work finished.
    observed=broker.snapshot()
    if roles and rank==roles['learner'] and not observed['error'] and not error:
        try:cfg['_collected_group_paths']=[r['result_path'] for r in broker.results()]
        except Exception as exc:error=repr(exc)
    errors=[None]*world;dist.all_gather_object(errors,error)
    publication_error=''
    try:
        if rank==0:atomic_json(directory/'scheduler_summary.json',observed)
    except BaseException as exc:publication_error=type(exc).__name__+':'+str(exc)
    try:
        publication_errors=[None]*world;dist.all_gather_object(publication_errors,publication_error)
    finally:
        if server:server.stop_event.set()
        if scorer_server:scorer_server.stop_event.set()
    if any(publication_errors):raise RuntimeError('DYNAMIC_SUMMARY_PUBLICATION_FAILED:'+json.dumps(publication_errors))
    if any(errors) or observed['error']:
        raise RuntimeError('DYNAMIC_COLLECTION_FAILED:'+json.dumps([*errors,observed['error']]))
    if observed['complete']!=len(rows):raise ValueError('DYNAMIC_TARGET_DENOMINATOR_MISMATCH')
    metrics=backend_collection_metrics(directory/f'gpu-rank{rank:02d}.jsonl')
    if '_last_native_engine_metrics' in cfg:
        metrics['native_engine']=cfg['_last_native_engine_metrics']
        atomic_json(directory/f'native-engine-rank{rank:02d}.json',cfg['_last_native_engine_metrics'])
    if '_last_native_journal_metrics' in cfg:
        metrics['native_journal']=cfg['_last_native_journal_metrics']
    if 'request_accounting' in observed:metrics['physical_request_accounting']=observed['request_accounting']
    if cfg.get('acceleration',{}).get('version')=='pr111_full_acceleration_v2':
        metrics['cache_witness_provenance']=cache.persist_provenance(directory/f'cache-witnesses-rank{rank:02d}.json')
    metrics.update(dynamic_owned_target_groups=len(groups),deterministic_execution_cache=cache.metrics(),
                   global_scheduler=observed['counts'],physical_generation_owner_rank=rank)
    if wal is not None:
        metrics['online_score_wal']=dict(flushes=wal.flushes,rows=wal.rows,write_seconds=wal.flush_seconds)
    if roles:
        metrics['hardware_role']=('actor' if generating else 'scorer' if scoring else 'learner')
    if stepwise:
        if scoring:
            teacher=cfg['_online_teacher']
            metrics['stepwise_teacher_cumulative']=teacher.metrics()
        if cfg.get('adaptive_population'):
            from collections import Counter
            reports=[group[0] for group in groups]
            metrics['adaptive_round']=dict(
                lanes=dict(Counter(r['stepwise']['lane'] for r in reports)),
                k_counts=dict(Counter(str(len(s['candidates'])) for r in reports for s in r['stepwise']['slates'])),
                segment_unknown=sum(r['status']=='segment_complete_continuation_unknown' for r in reports),
                finish_matches=dict(Counter(e['category'] for r in reports for e in r['stepwise']['finish_events'])),
                finish_reward=sum(r['stepwise']['finish_reward'] for r in reports),
                extra_requests=sum(r['stepwise']['extra_requests'] for r in reports),
                online_wait_seconds=sum(r['stepwise']['online_wait_seconds'] for r in reports))
        metrics['stepwise_local_root_metrics']=dict(
            stock_closed=sum(g[0]['status']=='stock_solved' for g in groups),
            backtracks=sum(g[0]['stepwise']['backtracks'] for g in groups),
            slates=sum(len(g[0]['stepwise']['slates']) for g in groups),
            teacher_scored_candidates=sum(x['teacher_score'] is not None and x['duplicate_of'] is None
                for g in groups for slate in g[0]['stepwise']['slates'] for x in slate['candidates']))
    cfg['_last_collection_metrics']=metrics
    return groups
