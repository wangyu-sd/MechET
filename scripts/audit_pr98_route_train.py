"""TRAIN-only full-source reference audit. No actor load or policy samples."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

from mechet.route_training_contract import chemical_identity,public_molecule,make_reference_edge,reference_closure
from mechet.route_training_contract import atomic_json as durable_json
from scripts.pr96_earho_storage import IndexedJsonl


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as reader:
        for b in iter(lambda:reader.read(8*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def verify_reference(source,history):
    from mechet.pr96_evaluation import public_root,messages_for
    from scripts.run_natural_language_value_search import Action,execute
    from scripts.build_mech31k_main_product_only_sft import same_chemical_state
    from mechet.endpoints import split_precursor_endpoints
    node=public_root(source)
    initial=node.state
    from mechet.route_policy_episode import RouteEpisode
    online=RouteEpisode({'behavior_version':'reference-audit','episode_token_budget':1},
                        node.target,set(),'reference-audit',0)
    if online.next_decision().messages!=messages_for(node,True) or online.node.state!=node.state:
        raise ValueError('REFERENCE_ONLINE_ROOT_OBSERVATION_MISMATCH')
    flow=0
    for index,row in enumerate(history):
        if row['messages'][:2]!=messages_for(node,True) or int(row['metadata']['decision_index'])!=index:
            raise ValueError('REFERENCE_HISTORY_PREFIX_MISMATCH')
        fn=row['messages'][2]['tool_calls'][0]['function']
        child,error=execute(node,Action(fn['name'],fn['arguments'],'',0.,0),max_imports=float('inf'))
        if child is None:
            raise ValueError('REFERENCE_EXECUTION:'+error)
        if node.terminal:
            raise ValueError('REFERENCE_ACTION_AFTER_FINISH')
        flow+=fn['name']=='apply_electron_flow'
        node=child
    if not node.terminal or not flow or not same_chemical_state(node.state,source['full_precursor_state']):
        raise ValueError('REFERENCE_ENDPOINT_MISMATCH')
    structural=split_precursor_endpoints(node.state,initial).structural
    if not same_chemical_state(structural,source['structural_precursor']):
        raise ValueError('REFERENCE_STRUCTURAL_MISMATCH')
    return dict(reaction_id=str(source['source_id']),electronic_replay_verified=True,
                decisions=len(history),flow_events=flow,initial_state=initial,final_state=node.state,
                structural_precursor=chemical_identity(structural),
                public_product=node.target,structural_public=public_molecule(structural),
                online_root_observation_parity=True,
                chemical_conditions_verified=False)


def _init_worker(cfg):
    global _SOURCE,_HISTORY
    _SOURCE=IndexedJsonl(cfg['train_file'],cfg['indexes']['train_file'])
    _HISTORY=IndexedJsonl(cfg['history_file'],cfg['indexes']['history_file'])


def _verify_id(rid):
    try:
        return verify_reference(_SOURCE.get(rid)[0],_HISTORY.get(rid))
    except (ValueError,KeyError) as exc:
        return dict(reaction_id=rid,electronic_replay_verified=False,error=str(exc))


def audit_train(cfg,output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    contract_sha=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    if (output/'complete.json').exists():
        old=json.loads((output/'complete.json').read_text())
        if old['audit_contract_sha256']!=contract_sha:
            raise ValueError('AUDIT_CONTRACT_CHANGED')
        for name,digest in old['artifacts'].items():
            if sha(output/name)!=digest:
                raise ValueError('AUDIT_ARTIFACT_CHANGED:'+name)
        return old
    for path,digest in cfg['audit_files_sha256'].items():
        if sha(path)!=digest:
            raise ValueError('AUDIT_INPUT_HASH_CHANGED:'+path)
    stock=set(Path(cfg['stock_file']).read_text().splitlines())
    # Do not consult reference_routes, labels, candidates or any MCTS cache.
    protected=set()
    for line in Path(cfg['protected_targets']).open():
        r=json.loads(line)
        protected.add(chemical_identity(r['product_unmapped']))
    edges,roots,exclusions=[],[],[]
    with IndexedJsonl(cfg['train_file'],cfg['indexes']['train_file']) as source:
        ids=source.ids()
        if len(ids)!=cfg['train_reactions']:
            raise ValueError('AUDIT_SOURCE_DENOMINATOR_CHANGED')
        for index,rid in enumerate(ids):
            row=source.get(rid)[0]
            product=chemical_identity(row['target_smiles'])
            try:
                edge=make_reference_edge(row,stock)
            except ValueError as exc:
                edge=None
                error=str(exc)
            else:
                error=''
            if product in protected or (edge and any(c in protected for c in edge.precursors)):
                exclusions.append(dict(reaction_id=rid,reason='FROZEN_EVAL_IDENTITY'))
                continue
            roots.append(dict(reaction_id=rid,product=product,public_product=public_molecule(row['target_smiles']),
                              reference_edge_error=error))
            if edge:
                edges.append(edge)
            if index%4096==0:
                print(json.dumps(dict(event='route-audit-source',rows=index+1,total=len(ids))),flush=True)
    eligible={r['reaction_id'] for r in roots}
    verified=set(); failed=[]; receipts=output/'reference_replays.jsonl'
    # Re-starting an interrupted audit rebuilds its .building outputs. Complete
    # publications remain immutable and are checked above.
    temporary=receipts.with_suffix('.building')
    with temporary.open('w') as sink, ProcessPoolExecutor(max_workers=cfg['audit_workers'],
            mp_context=mp.get_context('fork'),initializer=_init_worker,initargs=(cfg,)) as pool:
        for i,receipt in enumerate(pool.map(_verify_id,[r['reaction_id'] for r in roots],chunksize=16)):
            sink.write(json.dumps(receipt)+'\n')
            if receipt['electronic_replay_verified']:
                verified.add(receipt['reaction_id'])
            else:
                failed.append(receipt)
            if i%256==0:
                sink.flush()
                print(json.dumps(dict(event='route-audit-replay',completed=i+1,total=len(roots),
                    percent=100*(i+1)/len(roots),failed=len(failed))),flush=True)
    temporary.replace(receipts)
    graph=reference_closure([e for e in edges if e.reaction_id in verified],stock,excluded=protected)
    multi=graph.any_multistep_witness_roots
    for r in roots:
        r.update(gt_verified=r['reaction_id'] in verified,
                 reference_min_depth=graph.depths.get(r['product']),reference_multistep=r['product'] in multi,
                 already_stock=r['product'] in stock)
    def jsonl(name,values):
        path=output/name; tmp=path.with_suffix('.building')
        with tmp.open('w') as sink:
            for v in values:
                sink.write(json.dumps(v)+'\n')
        tmp.replace(path)
    jsonl('roots.jsonl',roots)
    jsonl('reference_edges.jsonl',(asdict(e) for e in graph.edges.values()))
    jsonl('excluded.jsonl',exclusions)
    jsonl('failed_reference_replays.jsonl',failed)
    # Minimal complete certificates are sufficient for depth>=2; alternative
    # witnesses retain their forced first edge and all repeated occurrences.
    def witnesses():
        for p in sorted(multi):
            for rid in graph.by_product[p]:
                try:
                    cert=graph.certificate(p,first_reaction=rid)
                except ValueError:
                    continue
                if len(cert['reactions'])>=2:
                    cert['electronic_replay_verified']=True
                    cert['electronic_replay_scope']='each_source_reaction_original_observation'
                    cert['composed_policy_rollout_verified']=False
                    yield cert
                    break
    jsonl('multistep_certificates.jsonl',witnesses())
    durable_json(output/'protected_identities.json',sorted(protected))
    artifacts={p.name:sha(p) for p in output.iterdir() if p.suffix in ('.jsonl','.json') and p.name!='complete.json'}
    report=dict(audit_contract_sha256=contract_sha,model_execution=False,track=cfg['track'],
        original_accepted_train_rows=len(ids),eligible_route_train_rows=len(roots),excluded_rows=len(exclusions),
        verified_gt_reactions=len(verified),reference_replay_failures=len(failed),
        minimum_multistep_roots=len(graph.minimum_multistep_roots),
        multistep_witness_roots_lower_bound=len(multi),
        reference_depth_histogram=dict(Counter(graph.depths[p] for p in graph.by_product if p in graph.depths)),
        stock_sha256=sha(cfg['stock_file']),artifacts=artifacts,chemical_conditions_verified=False)
    report['public_observation_contract']='native_explicit_H_preserving_v1'
    durable_json(output/'complete.json',report)
    print(json.dumps(dict(event='route-audit-complete',**report)),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract',required=True,type=Path)
    args=p.parse_args()
    cfg=json.loads(args.contract.read_text())
    audit_train(cfg,cfg['audit_dir'])
