#!/usr/bin/env python3
"""Prepare/verify the full corrected Qwen3 continuation, without submitting jobs."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT)]


def main():
    from mechet.qwen3_continuation import continuation_config, shared_path, verify_bindings
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-config', type=Path, required=True)
    p.add_argument('--verify-inputs', action='store_true')
    p.add_argument('--verify-cache', action='store_true')
    p.add_argument('--world-size', type=int, choices=(4,8), default=4)
    args = p.parse_args()
    cfg = continuation_config(world_size=args.world_size)
    target = shared_path(args.output_config)
    if target.exists() and json.loads(target.read_text()) != cfg:
        raise ValueError('REFUSE_OVERWRITE_DIFFERENT_CONTINUATION_CONFIG')
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(cfg,indent=2)+'\n')
    if args.verify_inputs or args.verify_cache:
        cache = (json.loads((Path(cfg['pretokenized_cache_dir'])/'manifest.json').read_text())
                 if args.verify_cache else None)
        result = verify_bindings(cfg,cache)
        print(json.dumps(dict(config=str(target),verified_inputs=len(result['files']),
                              cache_verified=result['cache_verified'],gpu_training_verified=False)))
    else:
        print(json.dumps(dict(config=str(target),status='prepared_not_verified_or_submitted')))


if __name__ == '__main__':
    main()
