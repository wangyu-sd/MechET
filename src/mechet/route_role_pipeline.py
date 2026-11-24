"""Physical role layout and small, durable cross-target online-scoring utilities."""
from concurrent.futures import Future
from copy import copy
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sqlite3
from threading import Lock,Thread
import time

from .external_route_data import signature
from .route_policy_sampling import read_owned_journal


def layout(world, scorers=1):
    if world not in (4,8) or not 1 <= scorers <= 2 or world-scorers<3:
        raise ValueError("expected a single host and at most eight physical H20 GPUs")
    return dict(learner=0,actors=list(range(1,world-scorers)),scorers=list(range(world-scorers,world)))


def cpu_profile(world, proposed):
    available=len(os.sched_getaffinity(0))
    quota=Path("/sys/fs/cgroup/cpu.max")
    if quota.is_file():
        units, interval=quota.read_text().split()
        if units!="max":
            available=min(available,max(1,int(units)//int(interval)))
    # Target workers are predominantly IO-bound (waiting on vLLM/PR18 RPC),
    # so capping them at physical cores // world starves the GPU decode batch.
    workers=max(1,min(proposed,max(64,(available//world)*4)))
    return dict(cpu_affinity=len(os.sched_getaffinity(0)),cpu_quota_cores=available,
                workers_per_rank=workers,active_target_workers=workers*world)


def load_train_index(path):
    database=sqlite3.connect(":memory:",check_same_thread=False)
    if hasattr(database,"deserialize"):
        database.deserialize(Path(path).read_bytes())
    else:
        with sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as source:
            source.backup(database)
    database.execute("PRAGMA query_only=ON")
    return database


def fork_for_trial(episode, namespace):
    if not episode.cfg.get("role_cow_enabled"):
        return episode.fork(namespace)
    # Existing records, obligations and history-table values are append-only
    # during native execution. The actual executor copies the active Node
    # before mutating it. Copy container boundaries, not past receipts.
    branch=copy(episode)
    branch.cfg=dict(episode.cfg,refit_request_namespaces=[
        *episode.cfg.get("refit_request_namespaces",()),
        dict(start=len(episode.records),namespace=namespace)])
    for field in ("records","pending","reactions","stock_leaves","full_history"):
        setattr(branch,field,list(getattr(episode,field)))
    if episode.event_history is not None:
        previous=episode.event_history
        history=copy(previous)
        history.data={k:list(v) if isinstance(v,list) else v for k,v in previous.data.items()}
        history.indexes={k:dict(v) for k,v in previous.indexes.items()}
        history.started=set(previous.started)
        branch.event_history=history
    return branch


def recover_scores(paths):
    scores={}
    for path in paths:
        for row in read_owned_journal(path):
            if scores.setdefault(row["key"],row["scores"])!=row["scores"]:
                raise ValueError("durable adaptive scoring evidence changed")
    return scores


class ScoreJournal:
    """Return to the target only after the group containing its score is synced."""
    def __init__(self,path,window=.012,batch_size=32):
        self.path=path
        self.window=window
        self.batch_size=batch_size
        self.queue=Queue()
        self.lock=Lock()
        self.error=None
        self.flushes=self.rows=0
        self.flush_seconds=0.
        self.thread=Thread(target=self._run,daemon=True)
        self.thread.start()

    def _run(self):
        batch=[]
        try:
            with self.path.open("a",encoding="utf-8") as out:
                while True:
                    entry=self.queue.get()
                    if entry is None:
                        break
                    batch=[entry]
                    end=time.monotonic()+self.window
                    while len(batch)<self.batch_size:
                        try:
                            other=self.queue.get(timeout=max(end-time.monotonic(),0.))
                        except Empty:
                            break
                        if other is None:
                            self.queue.put(None)
                            break
                        batch.append(other)
                    started=time.monotonic()
                    for row,_ in batch:
                        out.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
                    out.flush()
                    os.fsync(out.fileno())
                    self.flush_seconds+=time.monotonic()-started
                    self.flushes+=1
                    self.rows+=len(batch)
                    for _,future in batch:
                        future.set_result(None)
                    batch=[]
        except BaseException as error:
            with self.lock:
                self.error=error
                while not self.queue.empty():
                    value=self.queue.get_nowait()
                    if value is not None:
                        batch.append(value)
                for _,future in batch:
                    if not future.done():
                        future.set_exception(error)

    def append(self,row):
        future=Future()
        with self.lock:
            if self.error is not None:
                raise RuntimeError("online score journal failed") from self.error
            self.queue.put((row,future))
        future.result()

    def close(self):
        self.queue.put(None)
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("online score journal failed") from self.error

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


class ScorerProxy:
    def __init__(self,endpoints):
        from .route_global_sampler import connect_broker
        if not endpoints:
            raise ValueError("at least one online score role required")
        self.clients=[connect_broker(address,key) for address,key in endpoints]

    def score(self,rows):
        # Stable event affinity preserves the in-flight/cache single flight.
        # K4 alternatives may still be batched together on their selected peer.
        peer=0 if len(self.clients)==1 else int(signature(rows[0])[:8],16)%len(self.clients)
        return self.clients[peer].score(rows)


def load_owned_groups(paths, expected_ids):
    """Read the exact one-element groups emitted by the target broker."""
    groups={}
    for path in paths:
        group=json.loads(Path(path).read_bytes())
        if not isinstance(group,list) or len(group)!=1 or not isinstance(group[0],dict):
            raise ValueError("ROLE_LEARNER_GROUP_SCHEMA")
        task=group[0].get("task_id")
        if not isinstance(task,str) or task in groups:
            raise ValueError("ROLE_LEARNER_GROUP_IDENTITY")
        groups[task]=group
    expected=list(expected_ids)
    if len(groups)!=len(expected) or set(groups)!=set(expected):
        raise ValueError("ROLE_LEARNER_ROOT_DENOMINATOR_MISMATCH")
    return [groups[task] for task in expected]
