"""Opt-in, rank-local host timings; no model, device, or private-text telemetry.

Counts/totals cover every completed measurement. Intervals retain the first
``max_samples`` completions per window: capped unions are lower bounds and
quantiles describe only that nonrepresentative retained sample. Host generation
wall time does not separate device prefill/decode. Flushes omit unfinished work;
cross-window work is assigned in full to its completion window and flagged.
"""
from contextlib import contextmanager, nullcontext
from collections import deque
import json
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import threading
import time


_PHASES = frozenset("""
startup.imports startup.model_load startup.policy_backward_warmup sampling.render sampling.encode
sampling.generate sampling.decode_receipts sampling.batch_plan io.journal_write
io.journal_flush collection.recover collection.total collection.snapshot
executor.queue_wait executor.accept executor.next_decision scheduler.wait
scheduler.dispatch reward.score reward.persist learner.reference_forward
learner.actor_forward learner.backward learner.gradient_reduce
learner.optimizer_step learner.total sync.collective checkpoint.publish round.total
""".split())
_METRICS = frozenset("""
batch_size prompt_tokens generated_tokens padded_tokens ready inflight blocked rows
bytes targets groups nonzero_advantage_groups policy_tokens rank round
""".split())
_SHARED_ROOT = Path("/aaa/fionafyang/buddy1").resolve()


def _union(intervals):
    end = None
    total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


def _window(window):
    if not isinstance(window, dict) or set(window) - {"kind", "round"}:
        raise ValueError("window must contain only kind and optional round")
    if window.get("kind") not in {"startup", "cold", "round", "validation"}:
        raise ValueError("unsupported window kind")
    if "round" in window and (type(window["round"]) is not int or window["round"] < 0):
        raise ValueError("window round must be a nonnegative integer")
    return dict(window)


class RoutePhaseProfile:
    """Thread-safe bounded completion recorder; flush only at coordinator boundaries."""

    def __init__(self, rank, contract_sha256, *, clock=time.monotonic, max_samples=131072):
        if type(rank) is not int or rank < 0:
            raise ValueError("rank must be a nonnegative integer")
        if not isinstance(contract_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", contract_sha256):
            raise ValueError("contract_sha256 must be a SHA256 hex digest")
        if type(max_samples) is not int or max_samples < 0:
            raise ValueError("max_samples must be a nonnegative integer")
        self.rank, self.contract_sha256 = rank, contract_sha256
        self.clock, self.max_samples = clock, max_samples
        self._lock = threading.Lock()
        self._active = 0
        self._reset(clock())

    def _reset(self, now):
        self._start = now
        self._first_start = now
        self._phases = {}
        self._retained = 0
        self._cross_window = 0
        self._missed_flush_windows = deque(maxlen=64)
        self._missed_flush_count = 0

    def measure(self, name, **numeric_metrics):
        """Validate before retaining metadata; never hold a lock during caller work."""
        if name not in _PHASES:
            raise ValueError("unsupported phase name")
        for key, value in numeric_metrics.items():
            if key not in _METRICS:
                raise ValueError("unsupported numeric metric key")
            if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
                raise ValueError("metric values must be finite numbers")
        return self._measure(name, numeric_metrics)

    @contextmanager
    def _measure(self, name, metrics):
        start = self.clock()
        with self._lock:
            self._active += 1
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            end = self.clock()
            with self._lock:
                self._active -= 1
                row = self._phases.setdefault(name, {
                    "count": 0, "sum_seconds": 0.0, "failed_count": 0,
                    "metric_totals": {}, "intervals": [], "dropped_samples": 0,
                })
                row["count"] += 1
                row["sum_seconds"] += end - start
                row["failed_count"] += int(failed)
                for key, value in metrics.items():
                    row["metric_totals"][key] = row["metric_totals"].get(key, 0) + value
                self._first_start = min(self._first_start, start)
                self._cross_window += int(start < self._start)
                if self._retained < self.max_samples:
                    row["intervals"].append((start, end))
                    self._retained += 1
                else:
                    row["dropped_samples"] += 1

    def _report(self, window, now):
        phases, intervals, dropped = {}, [], 0
        for name, row in self._phases.items():
            samples = row["intervals"]
            intervals.extend(samples)
            durations = sorted(stop - start for start, stop in samples)
            dropped += row["dropped_samples"]
            phases[name] = {key: value.copy() if isinstance(value, dict) else value
                            for key, value in row.items() if key != "intervals"}
            phases[name].update(
                union_seconds=_union(samples),
                median_seconds=statistics.median(durations) if durations else None,
                p95_seconds=durations[math.ceil(0.95 * len(durations)) - 1] if durations else None,
                retained_samples=len(samples),
                union_is_lower_bound=bool(row["dropped_samples"]),
                quantiles_representative=not bool(row["dropped_samples"]),
            )
        return {
            "schema_version": 1, "rank": self.rank, "contract_sha256": self.contract_sha256,
            "window": window, "phases": phases,
            "window_span_seconds": now - self._first_start,
            "all_phase_union_seconds": _union(intervals),
            "coverage": {
                "counts_and_totals_complete": True, "completed_only": True,
                "retained_samples": self._retained, "dropped_samples": dropped,
                "max_samples": self.max_samples, "intervals_complete": not bool(dropped),
                "union_is_lower_bound": bool(dropped),
                "quantiles_representative": not bool(dropped),
                "sample_policy": "first_completed", "inflight_at_flush": self._active,
                "cross_window_completions": self._cross_window,
                "missed_flush_windows": [item.copy() for item in self._missed_flush_windows],
                "missed_flush_count": self._missed_flush_count,
                "missed_flush_windows_dropped": self._missed_flush_count - len(self._missed_flush_windows),
                "merged_windows": (self._missed_flush_count > len(self._missed_flush_windows)
                                   or any(item != window for item in self._missed_flush_windows)),
                "pre_module_startup_observed": False, "gpu_prefill_decode_split_observed": False,
            },
        }

    def flush(self, path, *, window, reset=True):
        """Atomically replace one owned Ceph JSON; a failed write retains all state.

        Serialization holds the completion lock, so no records can be lost by
        reset. Measured caller work remains unlocked; flush is a boundary action.
        Failed-window history retains the last 64 attempts plus a complete count;
        truncated history conservatively marks possible merged windows.
        """
        window = _window(window)
        destination = Path(path).resolve()
        if not destination.is_relative_to(_SHARED_ROOT):
            raise ValueError("profile path must resolve under shared Ceph storage")
        with self._lock:
            now = self.clock()
            report = self._report(window, now)
            temporary = None
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                                 prefix="." + destination.name + ".", delete=False) as handle:
                    temporary = handle.name
                    json.dump(report, handle, sort_keys=True, allow_nan=False)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, destination)
            except Exception:
                self._missed_flush_windows.append(window)
                self._missed_flush_count += 1
                raise
            finally:
                if temporary is not None and os.path.exists(temporary):
                    os.unlink(temporary)
            if reset:
                self._reset(now)
            return report


def phase(cfg, name, **numeric_metrics):
    """Zero clock/RNG/validation activity when telemetry is disabled."""
    profiler = cfg.get("_phase_profile") if cfg is not None else None
    return profiler.measure(name, **numeric_metrics) if profiler is not None else nullcontext()
