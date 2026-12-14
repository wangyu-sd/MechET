"""One isolated, resident PR18 worker per local H20 and a cross-target batch queue."""
from collections import OrderedDict,deque
from concurrent.futures import Future
import json
import math
import os
from queue import Empty, Queue
from selectors import DefaultSelector, EVENT_READ
import subprocess
from threading import Lock, Thread
import time

from .external_route_data import signature


class OnlineTeacher:
    def __init__(self, opts, device, log):
        env = os.environ.copy()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[device] if visible else str(device)
        env["PYTHONPATH"] = opts["teacher_pythonpath"]
        for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
            env.pop(key, None)
        self._logfile = open(log, "ab", buffering=0)
        self.process = subprocess.Popen(
            [opts["teacher_python"], "-S", opts["teacher_script"], opts["teacher_config"], "--serve"],
            env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._logfile,
            bufsize=1,
        )
        self.timeout = opts["timeout_seconds"]
        self.bidirectional = opts.get("bidirectional",False)
        self.closed = False
        self.seconds = 0.
        self.direction_counts = {"chemical_forward":0,"retrosynthetic_inverse":0}
        self.batch_items=opts.get("online_batch_items",16)
        self.coalesce=opts.get("online_coalesce_seconds",.006)
        self.batch_latency=deque(maxlen=2048)
        self.batch_items_observed=0
        self.cache_hits=0
        self.inflight_reuse=0
        self.queue, self.lock = Queue(), Lock()
        self.pending, self.cache = {}, OrderedDict()
        self.error = None
        self.requested = self.scored = self.batches = 0
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    def _read(self):
        with DefaultSelector() as selector:
            selector.register(self.process.stdout, EVENT_READ)
            if not selector.select(self.timeout):
                raise TimeoutError("online CRN-JEPA response timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"online CRN-JEPA exited ({self.process.poll()})")
        return json.loads(line)

    def _run(self):
        try:
            greeting = self._read()
            if greeting.get("ready") != "crn_jepa_pr18":
                raise ValueError("invalid online CRN-JEPA admission")
            while True:
                first = self.queue.get()
                if first is None:
                    return
                batch = [first]
                until = time.monotonic() + self.coalesce
                while len(batch) < self.batch_items:
                    try:
                        batch.append(self.queue.get(timeout=max(until - time.monotonic(), 0.)))
                    except Empty:
                        break
                started = time.monotonic()
                self.process.stdin.write(json.dumps([{"electron_events":[e]} for _, e in batch]) + "\n")
                self.process.stdin.flush()
                values = self._read()
                if len(values) != len(batch):
                    raise ValueError("invalid PR18 batch size")
                if self.bidirectional:
                    from .route_adaptive import DIRECTIONS
                    for row in values:
                        if set(row)!=set(DIRECTIONS):
                            raise ValueError("invalid PR18 directional receipt")
                        for direction, result in row.items():
                            value = result["nll"]
                            if value is not None and (not math.isfinite(value) or value < 0 or
                                                      not result["exact_replay"]):
                                raise ValueError("invalid PR18 directional score")
                elif any(value is not None and (not isinstance(value,(float,int)) or
                                                not math.isfinite(value) or not 0 <= value <= 1)
                         for value in values):
                    raise ValueError("invalid PR18 batch scores")
                with self.lock:
                    self.batches += 1
                    elapsed=time.monotonic()-started
                    self.seconds += elapsed
                    self.batch_latency.append(elapsed)
                    self.batch_items_observed+=len(batch)
                    if self.bidirectional:
                        for row in values:
                            self.scored += any(result["nll"] is not None for result in row.values())
                            for direction,result in row.items():
                                self.direction_counts[direction] += result["nll"] is not None
                    else:
                        self.scored += sum(v is not None for v in values)
                    for (key, _), value in zip(batch, values, strict=True):
                        self.cache[key] = value
                        if len(self.cache) > 8192:
                            self.cache.popitem(last=False)
                        self.pending.pop(key).set_result(value)
        except BaseException as exc:
            with self.lock:
                self.error = exc
                for future in self.pending.values():
                    future.set_exception(exc)
                self.pending.clear()

    def score(self, events):
        futures = []
        with self.lock:
            if self.error is not None:
                raise RuntimeError("online CRN-JEPA unavailable") from self.error
            self.requested += len(events)
            for event in events:
                key = signature(event)
                if key in self.cache:
                    self.cache_hits+=1
                    future = Future()
                    future.set_result(self.cache[key])
                    self.cache.move_to_end(key)
                elif key in self.pending:
                    self.inflight_reuse+=1
                    future = self.pending[key]
                else:
                    future = self.pending[key] = Future()
                    self.queue.put((key, event))
                futures.append(future)
        return [future.result(timeout=self.timeout * 2) for future in futures]

    def metrics(self):
        with self.lock:
            values=sorted(self.batch_latency)
            return dict(requested=self.requested,scored=self.scored,batches=self.batches,
                batched_inference_seconds=self.seconds,directional_scores=dict(self.direction_counts),
                cache_hits=self.cache_hits,inflight_reuse=self.inflight_reuse,
                avg_candidates_per_batch=self.batch_items_observed/max(self.batches,1),
                batch_p95_seconds=values[int(.95*(len(values)-1))] if values else 0.)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.queue.put(None)
        self.worker.join(timeout=2)
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.worker.join(timeout=2)
        self._logfile.close()
