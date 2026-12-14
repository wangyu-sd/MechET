"""New actor/protocol binding for the existing electronic PUCT kernel.

No gold information is consumed by the controller. Single-reaction searches
have renewable work windows, not a finite number of trajectory attempts.
"""
from collections import Counter
from pathlib import Path
from mechet.dynamic_electron_tree import Proposal
from mechet.shared_electron_search import read_record, durable_json
from scripts.shared_route_mcts import MCTSRouteNetwork
from scripts.single_reaction_mcts import SingleReactionMCTS
from scripts.ray_mcts_store import RayMCTSStore


def public_product(identifier, product_side, **private_unused):
    from rdkit import Chem
    out = {'id': str(identifier), 'product': '', 'root_error': ''}
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    mol = Chem.MolFromSmiles(product_side, parser)
    if mol is None:
        out['root_error'] = 'INVALID_SOURCE_PRODUCT'
        return out
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    candidates = [f for f in Chem.GetMolFrags(mol, asMols=True)
                  if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())]
    if not candidates:
        out['root_error'] = 'NO_CARBON_MAIN_PRODUCT'
        return out
    size = max(f.GetNumHeavyAtoms() for f in candidates)
    largest = {Chem.MolToSmiles(f, isomericSmiles=True, canonical=True)
               for f in candidates if f.GetNumHeavyAtoms() == size}
    if len(largest) != 1:
        out['root_error'] = 'AMBIGUOUS_MAIN_PRODUCT'
    else:
        out['product'] = next(iter(largest))
    return out


def verify_population(rows, expected_ids):
    ids = [str(r['id']) for r in rows]
    expected = list(map(str, expected_ids))
    if len(ids) != len(set(ids)) or Counter(ids) != Counter(expected):
        raise ValueError('MCTS_POPULATION_CHANGED')


def cache_contract(actor_sha, executor_sha, base_sha):
    return {'actor_sha256': actor_sha, 'executor_archive_sha256': executor_sha,
            'base_manifest_sha256': base_sha, 'prompt': 'pr96_qwen35_history_official_xml_v1',
            'decoder': 'sample_T1_topP1_no_penalty_batched_hf_v1'}


def planning_contract(policy, goal, stock_sha):
    contract = {**policy, 'evaluation_unit': goal, 'stock_sha256': stock_sha,
                'gold_used': False, 'stopping': 'renewable_windows_no_total_attempt_or_depth_cap'}
    if goal == 'route':
        from mechet.endpoints import ROUTE_ENDPOINT_CONTRACT
        contract['route_endpoint_contract'] = ROUTE_ENDPOINT_CONTRACT
    return contract


def proposal_from_output(value):
    from mechet.pr96_evaluation import parsed
    name, arguments, error = parsed(value)
    return Proposal(name, arguments, value.get('raw', ''), value.get('logprob', 0.),
                    len(value.get('generated_token_ids', [])), error,
                    value.get('truncated', False), value.get('generated_token_ids', []))


class LocalRPCStore(RayMCTSStore):
    """Same tested RAM/WAL owner, using stdlib local RPC, not a Ray dependency."""
    def __init__(self, core):
        import os, uuid
        self.core = core
        self.owner = uuid.uuid4().hex
        root, self.contract = self._call('identity')
        self.root = Path(root)
        self._call('register_owner', self.owner, os.getpid())
        self.recovery_ready()

    def _call(self, method, *args, **kwargs):
        return getattr(self.core, method)(*args, **kwargs)


class DurableTransitions:
    def _ensure_transition(self, sid, edge):
        super()._ensure_transition(sid, edge)
        journal = getattr(self, '_native_journal', None)
        if journal is not None:
            # Backup/first-solution checkpoint must never outrun its native graph.
            for parent, native in self.drain_cached_events():
                journal.record(self, parent, native)


class DurableRouteMCTS(DurableTransitions, MCTSRouteNetwork):
    pass


class RenewableSingleMCTS(DurableTransitions, SingleReactionMCTS):
    def __init__(self, case_id, product, *, mcts_store, shared_store=None, checkpoint_path=None):
        # Parent initialization is reused; its finite-attempt scheduler is not.
        super().__init__(case_id, product, mcts_store=mcts_store, shared_store=shared_store,
                         checkpoint_path=checkpoint_path, program_goal=1)

    def next_context(self):
        self.rollout_concurrency = 8
        return MCTSRouteNetwork.next_context(self)

    def _complete(self, rollout, reward):
        if reward:
            record = self.mcts_store.snapshot(rollout['sid'])['state']
            key = record['terminal_context']
            if not self.contexts[key].node.terminal:
                raise ValueError('NONTERMINAL_MCTS_SUCCESS')
            self.completed_programs.add(key)
            self.positive_backups += 1
        self.mcts_store.backup(rollout['lease'].uid, rollout['path'], reward)
        rollout['lease'].close()
        self.completed_rollouts += 1
        # A valid terminal is a leaf to back up, NOT a global search stop.

    def checkpoint(self):
        if self.checkpoint_path is None:
            return
        rollouts = list(self.rollouts) + ([self.selected['rollout']] if self.selected else [])
        durable_json(self.checkpoint_path, {
            'case_id': self.case_id, 'root': self.mcts_root,
            'planning_contract': self.mcts_store.contract, 'stop_reason': self.stop_reason,
            'metrics': self.mcts_metrics(), 'seen_states': sorted(self.seen_states),
            'blocked': sorted(self.blocked), 'first_solution': self.first_solution_work,
            'pending_rollouts': [{'uid': r['lease'].uid, 'sid': r['sid'], 'path': r['path']} for r in rollouts],
            'completed_programs': sorted(self.completed_programs),
            'search_complete': False, 'stopping': 'renewable_work_windows'})

    @classmethod
    def restore(cls, journal, *, mcts_store, checkpoint_path, shared_store=None):
        base = journal.restore(stock=set(), shared_store=shared_store)
        controller = cls(base.case_id, base.target, mcts_store=mcts_store,
                         checkpoint_path=checkpoint_path, shared_store=shared_store)
        root = controller.mcts_root
        controller.__dict__.update(base.__dict__)
        if Path(checkpoint_path).exists():
            saved = read_record(checkpoint_path)
            if saved['root'] != root or saved['planning_contract'] != mcts_store.contract:
                raise ValueError('MCTS_RESUME_CONTRACT_CHANGED')
            if any(mcts_store.alive(r['uid']) for r in saved['pending_rollouts']):
                raise ValueError('MCTS_RESUME_OWNER_STILL_ALIVE')
            for name in ('completed_rollouts', 'positive_backups', 'censored_rollouts'):
                setattr(controller, name, saved['metrics'][name])
            controller.censored_rollouts += len(saved['pending_rollouts'])
            controller.completed_programs = set(saved['completed_programs'])
            controller.seen_states = set(saved['seen_states'])
            controller.blocked = set(saved['blocked'])
            controller.stop_reason = saved.get('stop_reason', '')
        controller.has_pending = not bool(controller.stop_reason)
        controller.checkpoint()
        return controller

    def report(self):
        return {'id': self.case_id, 'target': self.target, 'evaluation_unit': 'single_reaction',
                'collected_programs': len(self.completed_programs), 'work': self.work,
                'stop_reason': self.stop_reason, 'mcts': self.mcts_metrics(),
                'gold_used_by_search': False, 'search_complete': False,
                'stopping': 'renewable_work_windows'}
