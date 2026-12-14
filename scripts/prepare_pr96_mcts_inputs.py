"""Freeze ALL original TEST IDs; roots use only the annotated product side."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import pyarrow.parquet as pq
from scripts.pr96_mcts_protocol import public_product, verify_population


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parquet', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    groups = defaultdict(list)
    for row in pq.read_table(args.parquet, columns=['rxn_idx', 'rxn_prod_equ', 'step_idx_forward',
                                                   'elem_reac_spe']).to_pylist():
        groups[str(row['rxn_idx'])].append(row)
    if len(groups) != 3120:
        raise ValueError('NOT_FULL3120_TEST')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    public, private = [], []
    for rid in sorted(groups, key=int):
        group = groups[rid]
        sides = {row['rxn_prod_equ'] for row in group}
        if len(sides) != 1:
            raise ValueError('INCONSISTENT_SOURCE_PRODUCT:' + rid)
        row = public_product(rid, next(iter(sides)))
        public.append(row)
        first = min(group, key=lambda r: r['step_idx_forward'])
        private.append({'id': rid, 'source_product_side': next(iter(sides)),
                        'source_reactants': first['elem_reac_spe']})
    verify_population(public, groups)
    hashes = {}
    for name, rows in [('public.jsonl', public), ('private_reference.jsonl', private)]:
        path = out / name
        with path.open('x') as sink:
            for row in rows:
                sink.write(json.dumps(row, ensure_ascii=False) + '\n')
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {'denominator': len(public), 'ids': [r['id'] for r in public], 'files_sha256': hashes,
              'root_selection': 'rxn_prod_equ_unique_largest_carbon_heavy_atom_count_product_only',
              'root_errors': dict(Counter(r['root_error'] for r in public if r['root_error'])),
              'source_parquet_sha256': hashlib.sha256(Path(args.parquet).read_bytes()).hexdigest(),
              'gt_used_for_generation_or_stopping': False}
    (out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'ids'}), flush=True)


if __name__ == '__main__':
    main()
