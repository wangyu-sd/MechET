"""Full-population PR96 Stage-III electronic MCTS; no gold-guided decisions.

One shared RAM/WAL owner per goal/stock serves all GPU workers on a server.
The GPU owner batches requests from fair round-robin independent roots.
"""
import argparse
from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from multiprocessing.managers import BaseManager
import os
from pathlib import Path
import signal
import time
import threading

from scripts.pr96_mcts_protocol import (RenewableSingleMCTS, DurableRouteMCTS, LocalRPCStore,
    cache_contract, planning_contract, proposal_from_output, verify_population)
from scripts.ray_mcts_store import MemoryMCTSCore
from scripts.shared_route_mcts import MCTSRouteNetwork
from mechet.dynamic_electron_tree import DynamicWorkCheckpoints, chemical_key, available_host_memory
from mechet.shared_electron_search import (SearchJournal, SharedSearchStore,
    durable_json, fingerprint, resolve_policy_requests)
from mechet.pr96_eval_runtime import sha
from mechet.pr96_evaluation import messages_for
from mechet.qwen35_protocol import tool_prefix, load_language_model, OFFICIAL_REVISION
from scripts.build_natural_language_event_sft import TOOLS


class SampleLogprobs:
    """Accumulate sampled logprobs with ONE vocabulary tensor, not all steps."""
    def __init__(self, eos_id):
        self.eos_id = eos_id
        self.previous = self.total = self.done = None

    def finish(self, tokens):
        import torch
        if self.previous is None:
            return
        active = ~self.done
        # Generation creates inference tensors. Finalization may run after that
        # context; out-of-place updates do not mutate those protected tensors.
        self.total = self.total + self.previous.gather(1, tokens[:, None]).squeeze(1) * active
        self.done = self.done | (tokens == self.eos_id)
        self.previous = None

    def __call__(self, input_ids, scores):
        import torch
        self.finish(input_ids[:, -1])
        if self.total is None:
            self.total = torch.zeros(scores.shape[0], device=scores.device)
            self.done = torch.zeros(scores.shape[0], dtype=torch.bool, device=scores.device)
        self.previous = scores.float().log_softmax(-1)
        return scores


class SampleBackend:
    def __init__(self, model, tokenizer, *, batch_size, max_context, raw_path=None):
        self.model, self.tokenizer = model, tokenizer
        self.batch_size, self.max_context = batch_size, max_context
        self.raw_path = raw_path
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    def generate(self, requests):
        import torch
        from transformers import GenerationConfig, LogitsProcessorList
        groups = defaultdict(list)
        for i, r in enumerate(requests):
            groups[r['max_new_tokens']].extend([(i, r)] * r['count'])
        batches = [group[start:start + self.batch_size] for _, group in sorted(groups.items())
                   for start in range(0, len(group), self.batch_size)]
        outputs = [[] for _ in requests]
        for batch in batches:
            prompts = [r['prompt'] for _, r in batch]
            encoded = self.tokenizer(prompts, padding=True, return_tensors='pt', add_special_tokens=False)
            width = encoded['input_ids'].shape[1]
            room = min(max(r['max_new_tokens'] for _, r in batch), self.max_context - width)
            if room <= 0:
                for i, r in batch:
                    outputs[i].append({'raw': '', 'generated_token_ids': [], 'prompt_token_ids': r['prompt_ids'],
                        'truncated': True, 'resource_error': 'PHYSICAL_CONTEXT_LIMIT', 'logprob': 0.})
                continue
            encoded = {k:v.to(next(self.model.parameters()).device) for k,v in encoded.items()}
            capture = SampleLogprobs(self.tokenizer.eos_token_id)
            config = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0,
                repetition_penalty=1., num_beams=1, pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id, use_cache=True)
            seed = int(fingerprint([r['request_id'] for _, r in batch])[:8], 16)
            torch.manual_seed(seed)
            before = time.monotonic()
            with torch.inference_mode():
                sequences = self.model.generate(**encoded, generation_config=config,
                    max_new_tokens=room, logits_processor=LogitsProcessorList([capture]))
            # Save every GPU batch before probability finalization/cache/execution.
            # A later batch or postprocessor failure cannot erase completed I/O.
            batch_ids = []
            for sequence in sequences:
                ids = sequence[width:].tolist()
                if self.tokenizer.eos_token_id in ids:
                    ids = ids[:ids.index(self.tokenizer.eos_token_id) + 1]
                batch_ids.append(ids)
            if self.raw_path is not None:
                append_raw(self.raw_path, {'event': 'gpu-generation-returned',
                    'request_ids': [r['request_id'] for _, r in batch],
                    'requests': [r for _, r in batch], 'generated_token_ids': batch_ids,
                    'raw_outputs': [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in batch_ids],
                    'effective_completion_room': room, 'batch_seed': seed,
                    'elapsed_seconds': time.monotonic()-before, 'logprobs_pending': True})
            capture.finish(sequences[:, -1])
            totals = capture.total.tolist()
            batch_tokens = 0
            for index, ((i, r), sequence) in enumerate(zip(batch, sequences)):
                ids = sequence[width:].tolist()
                ended = self.tokenizer.eos_token_id in ids
                if ended:
                    ids = ids[:ids.index(self.tokenizer.eos_token_id) + 1]
                batch_tokens += len(ids)
                outputs[i].append({'raw': self.tokenizer.decode(ids, skip_special_tokens=False),
                    'generated_token_ids': ids, 'prompt_token_ids': r['prompt_ids'],
                    'truncated': not ended, 'logprob': totals[index], 'batch_seed': seed,
                    'effective_completion_room': room, 'padded_prompt_width': width,
                    'physical_context_exhausted': not ended and room >= self.max_context-len(r['prompt_ids']),
                    'batch_seconds': time.monotonic() - before})
            print(json.dumps({'event': 'mcts-sampled-batch', 'sequences': len(batch),
                              'tokens': batch_tokens,
                              'seconds': time.monotonic() - before}), flush=True)
        return outputs


class TreeManager(BaseManager):
    pass


TreeManager.register('Core', MemoryMCTSCore)
_RAW_LOCK = threading.Lock()


def append_raw(path, value):
    with _RAW_LOCK, Path(path).open('a') as sink:
        sink.write(json.dumps(value, ensure_ascii=False) + '\n')
        sink.flush()
        os.fsync(sink.fileno())


def worker(rank, cfg, rows, cores):
    import torch
    from transformers import AutoTokenizer
    from peft import PeftModel
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    tokenizer = AutoTokenizer.from_pretrained(cfg['base_path'], local_files_only=True,
                                               revision=OFFICIAL_REVISION)
    base, _ = load_language_model(cfg['base_path'], dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, cfg['adapter'], is_trainable=False).to(rank).eval()
    output = Path(cfg['output']) / f'rank{rank:02d}'
    output.mkdir(exist_ok=True)
    backend = SampleBackend(model, tokenizer, batch_size=cfg['sequence_batch'], max_context=cfg['max_context'],
                            raw_path=output/'gpu_batches.jsonl')
    print(json.dumps({'event': 'mcts-model-ready', 'rank': rank, 'actor_sha256': cfg['actor_sha256'],
                      'gpu': torch.cuda.get_device_name(rank)}), flush=True)
    # One live process per shard. A restart cannot overwrite a live worker.
    import fcntl
    lock = (output / '.worker.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    stores = {name: LocalRPCStore(core) for name, core in cores.items()}
    policy = SharedSearchStore(cfg['shared_cache'], cfg['policy_contract'])
    stocks = {name: set(Path(r['canonical_path']).read_text().splitlines())
              for name, r in cfg.get('stocks', {}).items()}
    selected_rows = rows[rank::cfg['world_size']]
    queue = deque(selected_rows)
    controllers, journals, expanded, productive, resource_limited = {}, {}, set(), set(), {}
    already_stock = set()
    latest = output / 'progress.json'
    if latest.exists():
        # Progress is accounting only; native graphs/statistics come from journals/WAL.
        from mechet.shared_electron_search import read_record
        previous = read_record(latest)
        expanded.update(previous.get('expanded_ids', []))
        productive.update(previous.get('productive_ids', []))
        already_stock.update(previous.get('already_in_stock_ids', []))
        resource_limited.update(previous.get('resource_limited', {}))
    for row in selected_rows:
        if row.get('root_error'):
            resource_limited[row['id']] = row['root_error']
    queue = deque(r for r in queue if r['id'] not in resource_limited)
    running = True
    def stopping(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    raw = output / 'raw_generations.jsonl'
    iterations = 0
    windows = DynamicWorkCheckpoints(initial_tokens=80_000_000, initial_seconds=24*3600)
    began = time.monotonic()
    tokens_total = 0

    def load(row):
        rid = row['id']
        if rid not in controllers:
            stock_name = row.get('stock', 'single')
            store = stores[stock_name]
            journal = SearchJournal(output / 'journals', rid,
                                    {'run_contract': cfg['contract_sha256'], 'actor': cfg['actor_sha256']})
            cp = output / 'checkpoints' / (fingerprint(rid) + '.json')
            kwargs = {'mcts_store': store, 'shared_store': policy, 'checkpoint_path': cp}
            if cfg['mode'] == 'single':
                c = (RenewableSingleMCTS.restore(journal, **kwargs) if journal.sequence
                     else RenewableSingleMCTS(rid, row['product'], **kwargs))
            else:
                stock = stocks[stock_name]
                c = (DurableRouteMCTS.restore(journal, stock=stock, **kwargs) if journal.sequence
                     else DurableRouteMCTS(rid, row['product'], stock, **kwargs))
            if not journal.sequence:
                journal.initialize(c)
            c._native_journal = journal
            controllers[rid], journals[rid] = c, journal
        return controllers[rid], journals[rid]

    def plan(row):
        c, journal = load(row)
        ctx = c.next_context()
        for parent, edges in c.drain_cached_events():
            journal.record(c, parent, edges)
        return row, c, journal, ctx

    def persist_progress():
        value = {'rank': rank, 'mode': cfg['mode'], 'shard_denominator': len(selected_rows),
            'full_denominator': cfg['denominator'], 'expanded_ids': sorted(expanded),
            'first_expansion_percent': 100*len(expanded)/max(1, len(selected_rows)),
            'productive_ids': sorted(productive), 'productive_percent': 100*len(productive)/max(1, len(selected_rows)),
            'already_in_stock_ids': sorted(already_stock),
            'resource_limited': resource_limited, 'pending_roots': len(queue),
            'model_tokens_this_incarnation': tokens_total, 'iterations_this_incarnation': iterations,
            'elapsed_seconds_this_incarnation': time.monotonic() - began,
            'search_complete': cfg['mode'] == 'route' and not queue,
            'timestamp': time.time(), 'actor_sha256': cfg['actor_sha256']}
        durable_json(latest, value)
        print(json.dumps({'event': 'mcts-progress', **{k:v for k,v in value.items()
            if k not in ('expanded_ids', 'productive_ids', 'already_in_stock_ids', 'resource_limited')}}), flush=True)

    with ThreadPoolExecutor(max_workers=cfg['cpu_workers']) as cpu:
        try:
            while running and queue:
                if available_host_memory() < cfg['world_size'] * 2 * 1024**3:
                    # Pause with reusable frontier, never score low RAM as chemistry failure.
                    append_raw(output / 'work_windows.jsonl', {
                        'event': 'PHYSICAL_RAM_PAUSE', 'pending_roots': len(queue),
                        'available_bytes': available_host_memory(), 'search_complete': False})
                    break
                admitted = [queue.popleft() for _ in range(min(cfg['prompt_batch'], len(queue)))]
                planned = list(cpu.map(plan, admitted))
                ready, requests = [], []
                for row, c, journal, ctx in planned:
                    if ctx is None:
                        if c.has_pending:
                            queue.append(row)
                        elif cfg['mode'] == 'route' and (c.already_in_stock or c.first_solution_work):
                            (already_stock if c.already_in_stock else productive).add(row['id'])
                            durable_json(output / 'results' / (fingerprint(row['id']) + '.json'), c.report())
                        else:
                            resource_limited[row['id']] = c.stop_reason or 'NO_ACTIVE_CONTEXT'
                        continue
                    messages = messages_for(ctx.node, True)
                    prompt = tool_prefix(tokenizer, messages, TOOLS)
                    ids = tokenizer.encode(prompt, add_special_tokens=False)
                    if len(ids) >= cfg['max_context']:
                        c.censor_selected('PHYSICAL_CONTEXT_LIMIT')
                        if c.has_pending:
                            queue.append(row)
                        else:
                            resource_limited[row['id']] = c.stop_reason
                        continue
                    request = {'context': ctx.key, 'batch': ctx.stats.batches, 'prompt': prompt,
                        'messages': messages, 'prompt_ids': ids, 'count': c.proposal_count(ctx),
                        'max_new_tokens': min(ctx.max_new_tokens, cfg['max_context']-len(ids))}
                    request['request_id'] = fingerprint(request)
                    requests.append(request)
                    ready.append((row, c, journal, ctx))
                # Shared cache commit completes before any executor consumes the outputs.
                sampled = resolve_policy_requests(policy, requests, backend.generate)
                def incorporate(job):
                    (row, c, journal, ctx), request, sampled_value = job
                    if sampled_value is None:
                        # Exact state is owned by another server; keep its selected claim.
                        return row, 0, False, False
                    values, cache_hit = sampled_value
                    append_raw(raw, {'reaction_id': row['id'], 'request': request,
                                     'outputs': values, 'cache_hit': cache_hit})
                    proposals = [proposal_from_output(v) for v in values]
                    edges = c.incorporate(ctx.key, proposals)
                    if values and all(v.get('physical_context_exhausted') for v in values):
                        ctx.resource_closed = 'PHYSICAL_CONTEXT_LIMIT'
                    journal.record(c, ctx.key, edges)
                    c.checkpoint()
                    # These are discovered endpoints, not ranked candidate answers.
                    for edge in edges:
                        if edge.get('terminal'):
                            node = c.contexts[edge['child_context']].node
                            append_raw(output / 'discovered_endpoints.jsonl', {
                                'reaction_id': row['id'], 'context': edge['child_context'],
                                'endpoint': chemical_key(node.state), 'private_state': node.state,
                                'actions': node.actions, 'logprob': node.logprob, 'tokens': node.tokens,
                                'productive': any(a['name']=='apply_electron_flow' for a in node.actions)})
                    return row, sum(v.tokens for v in proposals), cache_hit, True
                for row, tokens, cache_hit, consumed in cpu.map(incorporate, zip(ready, requests, sampled)):
                    c = controllers[row['id']]
                    if not consumed:
                        queue.append(row)
                        continue
                    tokens_total += 0 if cache_hit else tokens
                    expanded.add(row['id'])
                    if cfg['mode'] == 'single' and c.completed_programs:
                        productive.add(row['id'])
                    if c.has_pending:
                        queue.append(row)
                    else:
                        if cfg['mode'] == 'route' and (c.already_in_stock or c.first_solution_work):
                            (already_stock if c.already_in_stock else productive).add(row['id'])
                        durable_json(output / 'results' / (fingerprint(row['id']) + '.json'), c.report())
                iterations += 1
                persist_progress()
                window = windows.update(tokens=tokens_total, seconds=time.monotonic()-began, active_roots=len(queue))
                if window:
                    append_raw(output / 'work_windows.jsonl', window)
                    print(json.dumps(window), flush=True)
        finally:
            # Native journal events are already durable; close/censor outstanding leases.
            for c in controllers.values():
                c.checkpoint()
                c.close()
            persist_progress()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--contract', required=True)
    args = p.parse_args()
    cfg = json.loads(Path(args.contract).read_text())
    cfg['contract_sha256'] = sha(args.contract)
    if sha(Path(cfg['adapter']) / 'adapter_model.safetensors') != cfg['actor_sha256']:
        raise ValueError('MCTS_ACTOR_CHANGED')
    for name, expected in cfg['files_sha256'].items():
        if sha(name) != expected:
            raise ValueError('MCTS_INPUT_CHANGED:' + name)
    rows = [json.loads(line) for line in Path(cfg['public_rows']).open()]
    if len(rows) != cfg['denominator']:
        raise ValueError('MCTS_FULL_DENOMINATOR_CHANGED')
    verify_population(rows, cfg['expected_ids'])
    import torch
    if torch.cuda.device_count() != cfg['world_size']:
        raise ValueError('MCTS_GPU_COUNT_MISMATCH')
    if not all(cfg['gpu_name'] in torch.cuda.get_device_name(i) for i in range(cfg['world_size'])):
        raise ValueError('MCTS_GPU_MODEL_MISMATCH')
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    durable_json(out / 'contract.json', cfg)
    policy_contract = cache_contract(cfg['actor_sha256'], cfg['reference_code_archive_sha256'], cfg['base_manifest_sha256'])
    policy_contract['search_code_sha'] = cfg['code_sha']
    cfg['policy_contract'] = policy_contract
    context = mp.get_context('spawn')
    manager = TreeManager(ctx=context)
    manager.start()
    cores = {}
    try:
        bindings = cfg.get('stocks') or {'single': {'canonical_sha256': ''}}
        for name, stock in bindings.items():
            contract = planning_contract(policy_contract, cfg['mode'], stock['canonical_sha256'])
            contract['c_puct'] = 1.5
            cores[name] = manager.Core(str(out / 'shared_mcts' / name), contract,
                                       expected_workers=cfg['world_size'])
        workers = [context.Process(target=worker, args=(rank, cfg, rows, cores))
                   for rank in range(cfg['world_size'])]
        for process in workers:
            process.start()
        while any(process.is_alive() for process in workers):
            if any(process.exitcode not in (None, 0) for process in workers):
                for process in workers:
                    if process.is_alive():
                        process.terminate()
                raise RuntimeError('MCTS_WORKER_FAILED_PRESERVE_JOURNALS')
            time.sleep(2)
        if any(process.exitcode != 0 for process in workers):
            raise RuntimeError('MCTS_WORKER_FAILED')
    finally:
        for process in locals().get('workers', []):
            if process.is_alive():
                process.terminate()
            process.join(timeout=30)
        for core in cores.values():
            core.close()
        manager.shutdown()


if __name__ == '__main__':
    main()
