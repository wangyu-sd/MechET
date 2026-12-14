"""Sample whole-device memory, including inference allocations in another process."""
import math
import threading


class DeviceMemoryPeak:
    def __init__(self,query,*,interval=.02):
        if not math.isfinite(interval) or interval<=0:raise ValueError('INVALID_DEVICE_SAMPLE_INTERVAL')
        self.query,self.interval=query,interval
        self.max_used=0;self.min_free=None;self.total=None;self.samples=0;self.error=None
        self.stop=threading.Event()

    def _sample(self):
        used,free,total=self.query()
        if total<=0 or min(used,free)<0 or (self.total is not None and total!=self.total):
            raise ValueError('INVALID_OR_CHANGED_DEVICE_MEMORY')
        self.total=total;self.max_used=max(self.max_used,used)
        self.min_free=free if self.min_free is None else min(self.min_free,free)
        self.samples+=1

    def _run(self):
        while not self.stop.wait(self.interval):
            try:self._sample()
            except Exception as exc:self.error=exc;return

    def __enter__(self):
        self._sample();self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()
        return self

    def __exit__(self,kind,*_):
        self.stop.set();self.thread.join()
        if kind is None:
            if self.error:raise RuntimeError('DEVICE_MEMORY_SAMPLING_FAILED') from self.error
            self._sample()
