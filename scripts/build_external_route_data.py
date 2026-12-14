"""Curate the complete supplied external route corpus; no model execution."""
import argparse
import json
from pathlib import Path
from mechet.external_route_data import build_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','output','stock-file'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--protected-targets', required=True, nargs='+', type=Path)
    parser.add_argument('--protected-reactions', type=Path)
    parser.add_argument('--validation-dataset', type=Path, help='Freeze this v1 validation set and clean TRAIN witnesses against its roots/reactions')
    parser.add_argument('--validation-fraction', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(dict(event='external-route-curation-start',source=str(args.source))),flush=True)
    report = build_dataset(args.source,args.output,args.stock_file,args.protected_targets,
                           validation_fraction=args.validation_fraction,seed=args.seed,
                           protected_reactions=args.protected_reactions,validation_dataset=args.validation_dataset,
                           progress=lambda value:print(json.dumps(value),flush=True))
    print(json.dumps(report,ensure_ascii=False))


if __name__ == '__main__':
    main()
