"""Audit saved endpoint roles without rewriting trajectories or their rewards."""
import argparse
from collections import Counter
import json
from pathlib import Path

from mechet.endpoints import (ROUTE_ENDPOINT_CONTRACT, split_precursor_endpoints,
                              split_route_precursor_endpoints)
from mechet.external_route_data import file_sha
from mechet.route_training_contract import chemical_identity, atomic_json


def audit(paths):
    totals = Counter()
    changed = []
    bindings = {}
    for path in paths:
        path = Path(path).resolve()
        bindings[str(path)] = file_sha(path)
        for group in json.loads(path.read_text()):
            for report in group:
                totals['episodes'] += 1
                affected = False
                for index, edge in enumerate(report['reactions']):
                    totals['reactions'] += 1
                    old = split_precursor_endpoints(edge['final_state'], edge['initial_state'])
                    new = split_route_precursor_endpoints(edge['final_state'], edge['initial_state'])
                    if chemical_identity(old.structural) != chemical_identity('.'.join(edge['precursors'])):
                        raise ValueError('SOURCE_RECORDED_ENDPOINT_MISMATCH:'+report['episode_id'])
                    totals['legacy_auxiliary_fragments'] += len(old.auxiliary)
                    totals['route_auxiliary_fragments'] += len(new.auxiliary)
                    removed = Counter(old.structural.split('.'))-Counter(new.structural.split('.'))
                    if removed:
                        affected = True
                        totals['changed_reactions'] += 1
                        totals['hydrogen_only_obligations_removed'] += sum(removed.values())
                        changed.append(dict(source=str(path), episode_id=report['episode_id'],
                            task_id=report['task_id'], reaction_index=index,
                            original_status=report['status'],
                            removed_obligations=list(removed.elements()),
                            original_precursors=edge['precursors'],
                            corrected_structural=chemical_identity(new.structural)))
                totals['affected_episodes'] += int(affected)
                totals['original_stock_closed_episodes'] += int(report['status']=='stock_solved')
                totals['affected_original_stock_closed_episodes'] += int(affected and report['status']=='stock_solved')
    return dict(schema='saved_route_endpoint_role_audit_v1',
        endpoint_contract=ROUTE_ENDPOINT_CONTRACT, files_sha256=bindings,
        totals=dict(totals), changed_endpoints=changed,
        interpretation='Historical diagnostic only; changed endpoints alter future observations. '
            'No trajectories or rewards rewritten; not a corrected-policy evaluation or learning result.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.round_directory.glob('rank*/rewarded_episodes.json'))
    if not paths:
        raise ValueError('NO_SAVED_REWARDED_EPISODES')
    if not args.output.resolve().is_relative_to('/aaa/fionafyang/buddy1'):
        raise ValueError('SHARED_STORAGE_REQUIRED')
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(paths)
    atomic_json(args.output, result)
    print(json.dumps(dict(output=str(args.output), **result['totals'])))
