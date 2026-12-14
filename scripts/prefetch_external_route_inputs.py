"""Warm immutable Ceph inputs through bounded parallel reads; no file writes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

cfg=json.loads(Path(sys.argv[1]).read_text())
began=time.monotonic();block=8*1024*1024
possible=[Path(p) for p in cfg['files_sha256'] if p.endswith(('.safetensors','.sqlite','.whl'))
          or p==cfg.get('runtime_archive') or p==str(Path(cfg['dataset'])/'stock.txt')]
large=[p for p in possible if p.stat().st_size>=4*1024*1024]
large.sort(key=lambda p:(not str(p).endswith('.safetensors'),-p.stat().st_size))
for path in large:
    size=path.stat().st_size;fd=os.open(path,os.O_RDONLY);finished=0
    def read(offset):
        wanted=min(block,size-offset);data=os.pread(fd,wanted,offset)
        if len(data)!=wanted:raise ValueError('INCOMPLETE_READONLY_PREFETCH:'+str(path))
        return len(data)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            pending=[pool.submit(read,offset) for offset in range(0,size,block)]
            last=time.monotonic()
            for future in as_completed(pending):
                finished+=future.result();now=time.monotonic()
                if now-last>=10:
                    print(json.dumps(dict(event='readonly-input-prefetch-progress',path=str(path),
                        bytes_read=finished,total_bytes=size,elapsed_seconds=now-began)),flush=True)
                    last=now
    finally:os.close(fd)
    print(json.dumps(dict(event='readonly-input-prefetch-file-complete',path=str(path),bytes_read=finished,
                         elapsed_seconds=time.monotonic()-began)),flush=True)
names=list(cfg['code_files_sha256'])
def source_read(name):
    with (Path(cfg['code_root'])/name).open('rb') as f:return len(f.read())
with ThreadPoolExecutor(max_workers=8) as pool:count=sum(pool.map(source_read,names))
print(json.dumps(dict(event='readonly-formal-input-prefetch-complete',source_files=len(names),
                     source_bytes=count,elapsed_seconds=time.monotonic()-began)),flush=True)
