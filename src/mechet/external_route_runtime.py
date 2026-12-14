"""Preserve failures on Ceph while leaving the original stdout/stderr live."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

from .route_training_contract import atomic_json


def require_route_update(stats):
    """Do not consume training targets or publish progress without an update."""
    if not stats.get('global_policy_groups',0):
        raise RuntimeError('NO_TRAINABLE_ROUTE_GROUPS: round remains pending; '
                           'no target advancement or training checkpoint')
    if stats.get('optimizer_updated') is not True:
        raise RuntimeError('OPTIMIZER_UPDATE_NOT_CONFIRMED: round remains pending')
    return stats


def record_phase_failure(cfg,output_root,rank,error,phase):
    """Persist the first exception using CPU-only state before CUDA cleanup."""
    try:
        root=Path(output_root).resolve()
        if not root.is_relative_to('/aaa/fionafyang/buddy1'):
            raise ValueError('SHARED_FAILURE_STORAGE_REQUIRED')
        path=root/'failures'/f'rank{rank:02d}-{time.time_ns()}-{uuid.uuid4().hex}.json'
        atomic_json(path,dict(status='failed',phase=phase,rank=rank,pid=os.getpid(),
            observed_unix=time.time(),contract_sha256=cfg.get('_sha'),
            parent_sha256=cfg.get('parent_sha256'),exception_type=type(error).__name__,
            exception_message=str(error),traceback=traceback.format_exc(),
            progress_scope='failure receipt; no optimizer completion is inferred'))
        return path
    except Exception as receipt_error:
        print('FAILED_TO_PERSIST_PHASE_EXCEPTION:'+str(receipt_error),file=sys.stderr,flush=True)
        return None


def run_recorded(contract_path,train_fn,*,rank=None):
    path=Path(contract_path)
    try:
        return train_fn(path)
    except BaseException as exc:
        trace=traceback.format_exc()
        try:
            raw=path.read_bytes();cfg=json.loads(raw);root=Path(cfg['output_dir']).resolve()
            if not root.is_relative_to('/aaa/fionafyang/buddy1'):
                raise ValueError('SHARED_FAILURE_STORAGE_REQUIRED')
            actual_rank=int(os.environ.get('RANK','0')) if rank is None else rank
            filename=f'rank{actual_rank:02d}-{time.time_ns()}-{uuid.uuid4().hex}.json'
            atomic_json(root/'failures'/filename,dict(
                status=('interrupted' if isinstance(exc,KeyboardInterrupt) else
                        'exited' if isinstance(exc,SystemExit) and exc.code in (None,0) else 'failed'),
                rank=actual_rank,pid=os.getpid(),observed_unix=time.time(),contract=str(path.resolve()),
                contract_sha256=hashlib.sha256(raw).hexdigest(),parent_sha256=cfg.get('parent_sha256'),
                exception_type=type(exc).__name__,exception_message=str(exc),traceback=trace,
                progress_scope='failure receipt; no optimizer completion is inferred'))
        except Exception as receipt_error:
            print('FAILED_TO_PERSIST_TRAINING_EXCEPTION:'+str(receipt_error),file=sys.stderr,flush=True)
        raise


def worker_main(contract_path, train_fn):
    """Preserve both the Ceph receipt and torchrun's structured error file."""
    from torch.distributed.elastic.multiprocessing.errors import record

    return record(lambda: run_recorded(contract_path, train_fn))()
