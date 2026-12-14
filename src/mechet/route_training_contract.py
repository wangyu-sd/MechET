"""TRAIN-only reference hypergraphs, not inferred chemistry or policy samples.

Identity and stock rules are the existing executor's charge/stereo-preserving
rules. A reference certificate proves source connectivity; each electronic
program still needs its independent replay receipt before supervised use.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq


def chemical_identity(value: str) -> str:
    from .proof_program import _canonical_unmapped
    if not isinstance(value, str) or not value.strip():
        raise ValueError('EMPTY_CHEMICAL_IDENTITY')
    return '.'.join(sorted(_canonical_unmapped(v) for v in value.split('.')))


def public_molecule(value: str) -> str:
    """Actor observation, NOT endpoint identity: retain explicit graph H atoms."""
    from scripts.run_natural_language_value_search import visible
    return visible(value)


@dataclass(frozen=True)
class ReferenceEdge:
    reaction_id: str
    product: str
    precursors: tuple[str, ...]
    reference_steps: int


def make_reference_edge(row: dict, stock: set[str]) -> ReferenceEdge:
    structural = row.get('structural_precursor', '')
    if not structural:
        raise ValueError('EMPTY_STRUCTURAL_REFERENCE')
    events = row.get('metadata', {}).get('trace_plan', {}).get('steps', [])
    if not events:
        raise ValueError('NO_REFERENCE_EVENTS')
    product = chemical_identity(row['target_smiles'])
    if '.' in product:
        raise ValueError('NON_MAIN_ONLY_REFERENCE_ROOT')
    structural = chemical_identity(structural)
    children = (structural,) if structural in stock else tuple(structural.split('.'))
    if children == (product,):
        raise ValueError('NONPRODUCTIVE_REFERENCE')
    return ReferenceEdge(str(row['source_id']), product, children, len(events))


class ReferenceGraph:
    def __init__(self, edges, stock, excluded):
        self.stock = frozenset(stock)
        self.excluded = frozenset(excluded)
        self.edges = {}
        self.by_product = defaultdict(list)
        self.excluded_reaction_ids = []
        for edge in edges:
            if edge.product in excluded or any(c in excluded for c in edge.precursors):
                self.excluded_reaction_ids.append(edge.reaction_id)
                continue
            if not edge.precursors or edge.reference_steps < 1:
                raise ValueError('INVALID_REFERENCE_EDGE')
            if edge.reaction_id in self.edges:
                raise ValueError('DUPLICATE_REFERENCE_ID:' + edge.reaction_id)
            self.edges[edge.reaction_id] = edge
            self.by_product[edge.product].append(edge.reaction_id)
        self.excluded_reaction_ids.sort()
        self.depths = {s: 0 for s in stock if s not in excluded}
        self.best = {}
        waiting = defaultdict(list)
        missing, depth_so_far, ready = {}, defaultdict(int), []
        for rid, edge in self.edges.items():
            needed = set(edge.precursors) - self.depths.keys()
            missing[rid] = len(needed)
            for child in needed:
                waiting[child].append(rid)
            if not needed:
                heapq.heappush(ready, (1, edge.product, rid))
        while ready:
            depth, product, rid = heapq.heappop(ready)
            if product in self.depths:
                continue
            self.depths[product] = depth
            self.best[product] = rid
            for pending in waiting.get(product, ()):
                missing[pending] -= 1
                depth_so_far[pending] = max(depth_so_far[pending], depth)
                if missing[pending] == 0:
                    edge = self.edges[pending]
                    heapq.heappush(ready, (depth_so_far[pending] + 1, edge.product, pending))

    @property
    def minimum_multistep_roots(self):
        return {p for p in self.by_product if self.depths.get(p, 0) >= 2}

    @property
    def any_multistep_witness_roots(self):
        """A lower bound using each first edge and the minimal downstream proofs.

        Alternative downstream proofs are not exhaustively enumerated. Every
        returned positive has a real acyclic certificate, not just a cycle
        involving a root that happens to have a separate one-step solution.
        """
        result = set()
        for product, rids in self.by_product.items():
            if product in self.stock:
                continue
            for rid in rids:
                edge = self.edges[rid]
                if not any(c not in self.stock for c in edge.precursors):
                    continue
                try:
                    certificate = self.certificate(product, first_reaction=rid)
                except ValueError:
                    continue
                if len(certificate['reactions']) >= 2:
                    result.add(product)
                    break
        return result

    def certificate(self, product: str, *, first_reaction: str | None = None):
        if product not in self.depths:
            raise ValueError('REFERENCE_NOT_STOCK_CLOSED:' + product)
        pending = [(product, frozenset(), 0, first_reaction)]
        reactions, leaves, depth = [], [], 0
        while pending:
            node, ancestors, level, forced = pending.pop()
            if node in ancestors:
                raise ValueError('REFERENCE_CYCLE')
            if node in self.excluded:
                raise ValueError('HELDOUT_REFERENCE_IDENTITY')
            if node in self.stock:
                leaves.append(node)
                depth = max(depth, level)
                continue
            rid = forced or self.best.get(node)
            if rid not in self.edges or self.edges[rid].product != node:
                raise ValueError('MISSING_REFERENCE_CERTIFICATE')
            edge = self.edges[rid]
            reactions.append(dict(reaction_id=rid, product=node,
                                  precursors=list(edge.precursors), reference_steps=edge.reference_steps))
            for child in reversed(edge.precursors):
                pending.append((child, ancestors | {node}, level + 1, None))
        return dict(root=product, depth=depth, reactions=reactions, stock_leaves=leaves,
                    kind='TRAIN_reference_connectivity_not_policy_sample', electronic_replay_verified=False,
                    chemical_conditions_verified=False)


def reference_closure(edges, stock, *, excluded=frozenset()):
    return ReferenceGraph(list(edges), set(stock), set(excluded))


def validate_training_contract(cfg):
    from pathlib import Path
    parents={'flower':('2c98a9bff3afeaffbf2ee2733885cccc68e936f9310fd9f46ba4ee2211e5f453',243753),
             'mech31k':('cd5f2f9dbdc883674be2f87781452366a3fb2c01c7c930482e0b5e4b3dab49ca',10137)}
    if cfg.get('algorithm')!='pr98_route_rl_v1' or cfg.get('track') not in parents:
        raise ValueError('ROUTE_ALGORITHM_OR_TRACK_MISMATCH')
    parent,count=parents[cfg['track']]
    if (cfg.get('parent_sha256'),cfg.get('train_reactions'))!=(parent,count):
        raise ValueError('ROUTE_PARENT_OR_DENOMINATOR_CHANGED')
    if cfg.get('candidates')!=2 or cfg.get('optimization_passes')!=1 or cfg.get('world_size') not in (4,8):
        raise ValueError('ROUTE_FRESH_K2_SINGLE_PASS_REQUIRED')
    for key in ('train_file','history_file'):
        if Path(cfg[key]).name!='train.jsonl' or 'DIAGNOSTIC' in cfg[key].upper():
            raise ValueError('TRAIN_ONLY_SOURCE_REQUIRED')
    for key in ('learned_critic','test_used'):
        if cfg.get(key) is not False:
            raise ValueError('ROUTE_FORBIDDEN:'+key)
    if (cfg.get('stock_reward'),cfg.get('template_reward_weight'),cfg.get('reference_successor_reward'))!=(1.,0.,0.):
        raise ValueError('ROUTE_REWARD_MUST_BE_COMPLETE_STOCK_CLOSURE')
    for key in ('episode_token_budget','max_context','max_action_tokens','loss_token_normalizer','learning_rate'):
        if cfg.get(key,0)<=0:
            raise ValueError('ROUTE_INVALID:'+key)
    if cfg['max_action_tokens']>cfg['episode_token_budget'] or cfg['max_action_tokens']>=cfg['max_context']:
        raise ValueError('ROUTE_BUDGET_INCONSISTENT')
    if not 0<cfg['clip_epsilon']<1 or cfg['kl_beta']<0 or cfg['gt_weight']<0:
        raise ValueError('ROUTE_OBJECTIVE_INVALID')


def atomic_json(path,value):
    """Plain JSON, fsync and atomic rename. Not shared-cache envelope format."""
    import json
    import os
    from pathlib import Path
    import tempfile
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.building',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as sink:
            json.dump(value,sink,ensure_ascii=False)
            sink.write('\n'); sink.flush(); os.fsync(sink.fileno())
        os.replace(temporary,path)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
