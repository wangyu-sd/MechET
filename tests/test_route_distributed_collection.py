from concurrent.futures import ThreadPoolExecutor
import json
import threading


def test_target_workers_keep_full_g4_ownership_and_result_normalization(tmp_path):
    from mechet.route_distributed_collection import collect_owned_targets
    from mechet.route_work_broker import WorkBroker
    rows=[{'task_id':str(i),'target':'C'} for i in range(9)]
    b=WorkBroker(rows,actor_version='v',contract_sha='c',journal_path=tmp_path/'claims')
    def collect(row,directory):
        directory.mkdir(parents=True,exist_ok=True)
        return [[dict(task_id=row['task_id'],reward=float(k)) for k in range(4)]]
    with ThreadPoolExecutor(3) as pool:
        outputs=list(pool.map(lambda rank:collect_owned_targets(b,rank,tmp_path,collect,workers=2),range(3)))
    groups=[g for owned in outputs for g in owned]
    assert sorted(g[0]['task_id'] for g in groups)==list(map(str,range(9)))
    assert all(len(g)==4 for g in groups) and len(b.results())==9
    # Same declared source rows; load balance never changes the group denominator.
    assert sum(len(x) for x in outputs)==9


def test_recovered_target_uses_verified_result_without_running_actor(tmp_path):
    from mechet.route_distributed_collection import collect_owned_targets
    from mechet.route_work_broker import WorkBroker
    rows=[{'task_id':'one','target':'C'}]
    def make():return WorkBroker(rows,actor_version='v',contract_sha='c',journal_path=tmp_path/'claims')
    groups=collect_owned_targets(make(),0,tmp_path,lambda row,path:[[{'task_id':'one'}]*4],workers=1)
    actual=collect_owned_targets(make(),0,tmp_path,lambda *a:(_ for _ in ()).throw(AssertionError('replayed model')),workers=1)
    assert actual==groups


def test_physical_memory_admission_counts_all_target_workers_not_local_pool():
    from mechet.route_distributed_collection import owner_collection_config
    from scripts.train_external_route_rl import make_episodes
    cfg=dict(world_size=4,executor_workers_per_rank=16,max_action_tokens=2048,candidates=4,seed=17)
    local=owner_collection_config(cfg,object(),object())
    episodes=make_episodes([{'task_id':'t','target':'CO'}],set(),set(),local,'version')
    assert local['executor_workers_per_rank']==1
    assert all(ep.chemistry.memory_divisor==64 for ep in episodes)


def test_only_rank_dispatcher_claims_targets_while_workers_keep_parallel_execution(tmp_path):
    from mechet.route_distributed_collection import collect_owned_targets
    from mechet.route_work_broker import WorkBroker

    owner=threading.get_ident()
    real=WorkBroker([{'task_id':str(i),'target':'C'} for i in range(12)],
        actor_version='v',contract_sha='c',journal_path=tmp_path/'claims')

    class ThreadBoundClaims:
        def claim(self,rank):
            assert threading.get_ident()==owner
            return real.claim(rank)

        def __getattr__(self,name):
            return getattr(real,name)

    active=peak=0
    lock=threading.Lock()
    release=threading.Event()
    started=0
    def collect(row,directory):
        nonlocal active,peak,started
        directory.mkdir(parents=True,exist_ok=True)
        with lock:
            active+=1;started+=1;peak=max(peak,active)
            if started>=4:release.set()
        assert release.wait(timeout=30)
        with lock:
            active-=1
        return [[dict(task_id=row['task_id'])]]

    groups=collect_owned_targets(ThreadBoundClaims(),0,tmp_path,collect,workers=4,candidates=1)
    assert len(groups)==12
    assert peak==4


def test_real_manager_transport_uses_one_claim_connection_per_rank(tmp_path):
    from mechet.route_distributed_collection import collect_owned_targets
    from mechet.route_global_sampler import broker_server,connect_broker
    from mechet.route_work_broker import WorkBroker

    class RecordingBroker(WorkBroker):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.claim_threads=set()
        def claim(self,rank):
            self.claim_threads.add(threading.current_thread().name)
            return super().claim(rank)

    real=RecordingBroker([{'task_id':str(i),'target':'C'} for i in range(16)],
        actor_version='v',contract_sha='c',journal_path=tmp_path/'claims')
    server,address,key=broker_server(real,host='127.0.0.1')
    proxy=None
    try:
        proxy=connect_broker(address,key)
        def collect(row,directory):
            directory.mkdir(parents=True,exist_ok=True)
            return [[dict(task_id=row['task_id'])]]
        groups=collect_owned_targets(proxy,0,tmp_path,collect,workers=8,candidates=1)
        assert len(groups)==16
        assert len(real.claim_threads)==1
    finally:
        if proxy is not None:proxy._close()
        server.stop_event.set()


def test_dispatcher_propagates_worker_failure_through_real_manager(tmp_path):
    import pytest
    from mechet.route_distributed_collection import collect_owned_targets
    from mechet.route_global_sampler import broker_server,connect_broker
    from mechet.route_work_broker import WorkBroker

    real=WorkBroker([{'task_id':'bad','target':'C'}],actor_version='v',contract_sha='c',
                    journal_path=tmp_path/'claims')
    server,address,key=broker_server(real,host='127.0.0.1')
    proxy=None
    try:
        proxy=connect_broker(address,key)
        with pytest.raises(RuntimeError,match='intentional'):
            collect_owned_targets(proxy,0,tmp_path,
                lambda row,directory:(_ for _ in ()).throw(RuntimeError('intentional')),
                workers=8,candidates=1)
        assert 'intentional' in real.snapshot()['error']
    finally:
        if proxy is not None:proxy._close()
        server.stop_event.set()
