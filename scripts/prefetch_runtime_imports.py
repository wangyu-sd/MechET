"""Bounded read-only warmup for immutable deployed Python import paths.

No imports of these packages, file mutations, cache deletion or local copies.
Stdout is suitable for a frozen launcher's default POD log/heartbeat stream.
"""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import argparse, json, os, time

DEFAULT_RUNTIME = '/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/tmp/meteor-pr96-mcts.83nJdu/runtime'
PACKAGES = ['transformers', 'huggingface_hub', 'anyio', 'httpcore', 'httpx',
            'peft', 'fla', 'triton', 'safetensors']

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runtime', default=DEFAULT_RUNTIME)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--fallback-site', default='/root/miniconda3/envs/meteor/lib/python3.11/site-packages')
    p.add_argument('--packages', nargs='+', default=PACKAGES)
    p.add_argument('--summary')
    args = p.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError('workers must be1..16')
    started = time.monotonic()
    totals = dict(directories=0, entries=0, files_read=0, bytes_read=0,
                  capped_files=0, skipped_symlinks=0)
    errors = []
    package_paths = {}
    for package in args.packages:
        primary = Path(args.runtime) / package
        package_paths[package] = str(primary if primary.is_dir() else Path(args.fallback_site) / package)
    todo = deque(package_paths.values())

    def scan(path):
        children, local_errors = [], []
        counts = dict(entries=0, files_read=0, bytes_read=0,
                      capped_files=0, skipped_symlinks=0)
        try:
            with os.scandir(path) as stream:
                for item in stream:
                    counts['entries'] += 1
                    try:
                        if item.is_symlink():
                            counts['skipped_symlinks'] += 1
                        elif item.is_dir(follow_symlinks=False):
                            children.append(item.path)
                        elif item.name.endswith(('.py', '.pyc')):
                            # Cap each source/bytecode file read at1MiB; no file writes.
                            with open(item.path, 'rb') as source:
                                data = source.read(1024 * 1024)
                            counts['files_read'] += 1
                            counts['bytes_read'] += len(data)
                            counts['capped_files'] += len(data) == 1024 * 1024
                    except OSError as error:
                        local_errors.append(dict(path=item.path, error=str(error)))
        except OSError as error:
            local_errors.append(dict(path=path, error=str(error)))
        return children, counts, local_errors

    last_progress = started
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        while todo or pending:
            while todo and len(pending) < args.workers * 2:
                path = todo.popleft()
                pending[pool.submit(scan, path)] = path
            ready, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in ready:
                pending.pop(future)
                children, counts, local_errors = future.result()
                todo.extend(children)
                totals['directories'] += 1
                for key, value in counts.items():
                    totals[key] += value
                errors.extend(local_errors)
            now = time.monotonic()
            if now - last_progress >= 5:
                print(json.dumps(dict(event='readonly-import-prefetch-progress', **totals,
                    pending=len(pending), queued=len(todo), errors=len(errors), elapsed_seconds=now-started)), flush=True)
                last_progress = now
    summary = dict(event='readonly-import-prefetch-complete', runtime=args.runtime,
        package_paths=package_paths, workers=args.workers, per_file_read_cap_bytes=1024 * 1024,
        **totals, errors=errors, elapsed_seconds=time.monotonic()-started)
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)

if __name__ == '__main__':
    main()
