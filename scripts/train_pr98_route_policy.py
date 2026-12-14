"""PR98 independent cross-reaction route RL + independent verified TRAIN CE.

One fresh K2 collection, one full-route token-sum update, fixed Stage-II KL.
No learned value model, best-of-tree replay, or teacher-injected RL successes.
"""
import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import time
import uuid
from contextlib import contextmanager

from mechet.route_training_contract import validate_training_contract
from mechet.route_training_contract import atomic_json as durable_json
from scripts.audit_pr98_route_train import sha


def training_order(rows,seed):
    ids=[r['reaction_id'] for r in rows]
    if len(set(ids))!=len(ids):
        raise ValueError('DUPLICATE_TRAIN_ROOT_ID')
    # Each eligible source row once. Priority changes ORDER, not epoch weights.
    return [r['reaction_id'] for r in sorted(rows,key=lambda r:(
        not r['reference_multistep'],hashlib.sha256(f"{seed}:{r['reaction_id']}".encode()).hexdigest()))]


def publish_checkpoint(root,version,state,writer):
    directory=Path(root)/'checkpoints'; directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'round-{version:06d}'
    if path.exists():
        raise ValueError('CHECKPOINT_ALREADY_PUBLISHED')
    staging=directory/(path.name+'.building-'+uuid.uuid4().hex)
    staging.mkdir()
    writer(staging)
    for payload in staging.rglob('*'):
        if payload.is_file():
            with payload.open('rb') as handle:
                os.fsync(handle.fileno())
    files={str(p.relative_to(staging)):sha(p) for p in staging.rglob('*') if p.is_file()}
    if not files:
        raise ValueError('EMPTY_CHECKPOINT')
    receipt=dict(state,payload_sha256=files)
    durable_json(staging/'complete.json',receipt)
    staging.rename(path)
    durable_json(Path(root)/'latest.json',dict(path=str(path),complete_sha256=sha(path/'complete.json')))
    return path


def verify_checkpoint(path,contract_sha):
    path=Path(path)
    state=json.loads((path/'complete.json').read_text())
    if state['contract_sha256']!=contract_sha:
        raise ValueError('RESUME_CONTRACT_CHANGED')
    for name,digest in state['payload_sha256'].items():
        if not (path/name).is_file() or sha(path/name)!=digest:
            raise ValueError('CHECKPOINT_PAYLOAD_CHANGED:'+name)
    return state


def discover_checkpoint(root,contract_sha):
    candidates=sorted((Path(root)/'checkpoints').glob('round-*/complete.json'),reverse=True)
    for manifest in candidates:
        if '.building-' not in str(manifest.parent):
            verify_checkpoint(manifest.parent,contract_sha)
            return manifest.parent
    return None


def load_rows(path):
    with Path(path).open() as reader:
        return [json.loads(line) for line in reader if line.strip()]


def emit(root,rank,event,**values):
    from mechet.route_policy_sampling import append_receipt
    record=dict(event=event,rank=rank,time=time.time(),**values)
    print(json.dumps(record),flush=True)
    append_receipt(root/f'progress.rank{rank:02d}.jsonl',record)
    durable_json(root/f'progress.rank{rank:02d}.json',record)


@contextmanager
def worker_lease(root,rank):
    import fcntl
    path=Path(root)/f'.worker.rank{rank:02d}.lock'
    with path.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle,fcntl.LOCK_UN)


def collect_round(rows,stock,protected,model,tokenizer,cfg,directory,version):
    from mechet.route_policy_episode import RouteEpisode
    from mechet.route_policy_sampling import (NativeRouteSampler,collect_route_groups,append_receipt,
                                             recover_behavior_receipts,read_owned_journal)
    from scripts.pr96_earho_contract import token_logps_batch
    directory.mkdir(parents=True,exist_ok=True)
    binding=dict(behavior_version=version,contract_sha256=cfg['_sha'],
                 root_ids=[r['reaction_id'] for r in rows])
    if (directory/'binding.json').exists():
        if json.loads((directory/'binding.json').read_text())!=binding:
            raise ValueError('PENDING_COLLECTION_BEHAVIOR_CHANGED')
    else:
        durable_json(directory/'binding.json',binding)
    contract=dict(behavior_version=version,episode_token_budget=cfg['episode_token_budget'],
                  protected_identities=protected,
                  concurrent_executors=cfg['world_size']*cfg['executor_workers_per_rank'])
    episodes=[]
    for row in rows:
        for k in range(cfg['candidates']):
            uid=version+'/'+row['reaction_id']+'/'+str(k)
            ep=RouteEpisode(contract,row['public_product'],stock,uid,cfg['seed'])
            episodes.append(ep)
    indexed={ep.uid:ep for ep in episodes}
    journal=directory/'executed_calls.jsonl'
    seen=set()
    if journal.exists():
        # Re-execute accepted receipts under EXACTLY the old behavior version.
        # No resampling a new candidate after rejection, and no duplicate reward.
        for receipt in read_owned_journal(journal):
            uid=receipt['request_id'].rsplit('/r',1)[0]
            if receipt['request_id'] in seen:
                raise ValueError('DUPLICATE_EXECUTION_RECEIPT')
            indexed[uid].accept(receipt)
            seen.add(receipt['request_id'])
    sampler=NativeRouteSampler(model,tokenizer,cfg,directory/'raw_generation.jsonl')
    def recompute(prompt,response):
        import torch
        model.eval()
        with torch.no_grad():
            return token_logps_batch(model,[(prompt,response)],tokenizer.pad_token_id)[0].tolist()
    recovered=recover_behavior_receipts(sampler.raw_path,version,recompute)
    def record(receipt):
        if receipt['request_id'] in seen:
            raise ValueError('DUPLICATE_NEW_EXECUTION_RECEIPT')
        append_receipt(journal,receipt)
        seen.add(receipt['request_id'])
    reports=collect_route_groups(episodes,sampler,workers=cfg['executor_workers_per_rank'],journal=record,
                                 recovered=recovered)
    for row,k0 in zip(rows,range(0,len(reports),cfg['candidates'])):
        for report in reports[k0:k0+cfg['candidates']]:
            report['source_id']=row['reaction_id']
    durable_json(directory/'episodes.json',reports)
    return [reports[i:i+cfg['candidates']] for i in range(0,len(reports),cfg['candidates'])]


def optimize(actor,reference,optimizer,groups,gt_sequences,cfg,rank):
    import torch
    import torch.distributed as dist
    from mechet.route_policy_objective import route_advantages,action_loss,policy_sequences
    from scripts.pr96_earho_contract import token_logps_batch,synchronize_gradients
    usable=[(g,route_advantages([r['reward'] for r in g])) for g in groups]
    usable=[(g,a) for g,a in usable if a is not None]
    local_groups=len(usable)
    count=torch.tensor([local_groups,sum(len(r) for p,r in gt_sequences)],dtype=torch.float64,
                       device=next(actor.parameters()).device)
    dist.all_reduce(count)
    group_den,gt_den=count.tolist()
    policy=[]
    for group,advantages in usable:
        for report,advantage in zip(group,advantages):
            policy.extend((p,r,b,advantage) for p,r,b in policy_sequences(report))
    optimizer.zero_grad(set_to_none=True)
    actor.eval(); reference.eval()
    stats=Counter(policy_groups=local_groups,censored_groups=len(groups)-local_groups,
        effective_groups=sum(any(v!=0 for v in a) for g,a in usable),gt_tokens=sum(len(r) for p,r in gt_sequences))
    size=cfg['loss_batch_size']
    for start in range(0,len(policy),size):
        batch=policy[start:start+size]
        sequences=[(p,r) for p,r,b,a in batch]
        with torch.no_grad():
            refs=token_logps_batch(reference,sequences,cfg['pad_token_id'])
        news=token_logps_batch(actor,sequences,cfg['pad_token_id'])
        loss=0.
        for new,ref,(_,_,behavior,advantage) in zip(news,refs,batch):
            behavior=torch.tensor(behavior,device=new.device,dtype=new.dtype)
            drift=(new.detach()-behavior).abs().max().item()
            stats['max_behavior_logprob_drift']=max(stats['max_behavior_logprob_drift'],drift)
            if drift>cfg['behavior_logprob_tolerance']:
                raise ValueError('GENERATION_TRAIN_LOGPROB_MISMATCH:'+str(drift))
            values=action_loss(new,behavior,ref,advantage,clip=cfg['clip_epsilon'],beta=cfg['kl_beta'],
                               normalizer=cfg['loss_token_normalizer']*group_den*cfg['candidates'])
            loss=loss+values['total']
            stats['pg_loss']+=values['pg'].detach().item()
            stats['reference_kl']+=values['kl'].detach().item()
            stats['policy_tokens']+=len(behavior)
        if not torch.isfinite(loss):
            raise ValueError('NONFINITE_ROUTE_POLICY_LOSS')
        loss.backward()
    # GT uses its OWN token denominator; never a positive on-policy episode.
    for start in range(0,len(gt_sequences),size):
        batch=gt_sequences[start:start+size]
        logps=token_logps_batch(actor,batch,cfg['pad_token_id'])
        ce=-sum(lp.sum() for lp in logps)/gt_den
        if not torch.isfinite(ce):
            raise ValueError('NONFINITE_GT_LOSS')
        (cfg['gt_weight']*ce).backward()
        stats['gt_ce']+=ce.detach().item()
    # Losses above are already divided by GLOBAL denominators, including empty
    # ranks. Reduce sums, do NOT average again by world_size/local tokens.
    synchronize_gradients(actor,1.)
    norm=torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad],cfg['max_grad_norm'])
    if not torch.isfinite(norm):
        raise ValueError('NONFINITE_ROUTE_GRADIENT')
    has_update=bool(group_den or gt_den)
    if has_update:
        optimizer.step()
    stats['grad_norm']=norm.item()
    stats['optimizer_updated']=has_update
    stats['global_policy_groups']=group_den
    stats['global_gt_tokens']=gt_den
    return dict(stats)


def train_route_policy(contract_path):
    import torch
    import torch.distributed as dist
    import numpy as np
    from peft import PeftModel
    from transformers import AutoTokenizer
    from mechet.qwen35_protocol import load_language_model,OFFICIAL_REVISION
    from mechet.route_policy_objective import supervised_sequence
    from scripts.pr96_earho_storage import IndexedJsonl
    from scripts.audit_pr98_route_train import audit_train
    cfg=json.loads(Path(contract_path).read_text())
    validate_training_contract(cfg)
    audit_contract_sha=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    digest=sha(contract_path); cfg['_sha']=digest
    rank,world=int(os.environ['RANK']),int(os.environ['WORLD_SIZE'])
    local=int(os.environ['LOCAL_RANK'])
    if world!=cfg['world_size'] or torch.cuda.device_count()!=world:
        raise ValueError('ROUTE_GPU_WORLD_MISMATCH')
    if any(cfg['gpu_name'] not in torch.cuda.get_device_name(i) for i in range(world)):
        raise ValueError('ROUTE_GPU_TYPE_MISMATCH')
    torch.cuda.set_device(local); torch.set_num_threads(cfg['cpu_threads_per_rank'])
    dist.init_process_group('nccl',timeout=timedelta(hours=6))
    root=Path(cfg['output_dir']); root.mkdir(parents=True,exist_ok=True)
    lease=worker_lease(root,rank)
    lease.__enter__()  # kept until process exit, including exception cleanup
    # Bootstrap already verifies input/code/runtime/base; direct entry verifies
    # too. Never accept a stale marker with a different contract hash.
    if os.environ.get('MECHET_ROUTE_VERIFIED_CONTRACT_SHA256')!=digest and rank==0:
        for path,expected in cfg['files_sha256'].items():
            if sha(path)!=expected:
                raise ValueError('ROUTE_INPUT_HASH_CHANGED:'+path)
    dist.barrier()
    if sha(Path(cfg['parent'])/'adapter_model.safetensors')!=cfg['parent_sha256']:
        raise ValueError('ROUTE_WRONG_PARENT')
    audit=json.loads((Path(cfg['audit_dir'])/'complete.json').read_text())
    if audit['audit_contract_sha256']!=audit_contract_sha:
        raise ValueError('AUDIT_CONTRACT_MISMATCH')
    if audit.get('public_observation_contract')!='native_explicit_H_preserving_v1':
        raise ValueError('LEGACY_IDENTITY_ONLY_POLICY_ROOTS_FORBIDDEN')
    for name,expected in audit['artifacts'].items():
        if sha(Path(cfg['audit_dir'])/name)!=expected:
            raise ValueError('AUDIT_PUBLICATION_CHANGED:'+name)
    rows=load_rows(Path(cfg['audit_dir'])/'roots.jsonl')
    if len(rows)!=audit['eligible_route_train_rows'] or audit['original_accepted_train_rows']!=cfg['train_reactions']:
        raise ValueError('ROUTE_TRAIN_POPULATION_CHANGED')
    stock=set(Path(cfg['stock_file']).read_text().splitlines())
    if sha(cfg['stock_file'])!=audit['stock_sha256']:
        raise ValueError('ROUTE_STOCK_CHANGED')
    protected=json.loads((Path(cfg['audit_dir'])/'protected_identities.json').read_text())
    ids=training_order(rows,cfg['seed']); byid={r['reaction_id']:r for r in rows}
    order_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    checkpoint=discover_checkpoint(root,digest)
    state=verify_checkpoint(checkpoint,digest) if checkpoint else None
    if state and state['training_order_sha256']!=order_sha:
        raise ValueError('RESUME_TRAIN_ORDER_CHANGED')
    base_path=cfg['base_path']
    tokenizer=AutoTokenizer.from_pretrained(base_path,revision=OFFICIAL_REVISION,local_files_only=True)
    tokenizer.padding_side='left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    cfg['pad_token_id']=tokenizer.pad_token_id
    actor,_=load_language_model(base_path,dtype=torch.bfloat16)
    actor=PeftModel.from_pretrained(actor,checkpoint or cfg['parent'],is_trainable=True).to(local)
    reference,_=load_language_model(base_path,dtype=torch.bfloat16)
    reference=PeftModel.from_pretrained(reference,cfg['parent'],is_trainable=False).to(local).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    for module in actor.modules():
        if isinstance(module,torch.nn.Dropout):
            module.p=0.
    actor.eval()
    optimizer=torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=0.)
    start=state['next_round'] if state else 0
    step=state['optimizer_step'] if state else 0
    actor_sha=sha(checkpoint/'adapter_model.safetensors') if checkpoint else cfg['parent_sha256']
    if state:
        optimizer.load_state_dict(torch.load(checkpoint/'optimizer.pt',map_location=f'cuda:{local}',weights_only=False))
        rng=torch.load(checkpoint/'rng.pt',map_location='cpu',weights_only=False)[rank]
        torch.set_rng_state(rng['torch']); torch.cuda.set_rng_state(rng['cuda'])
        random.setstate(rng['python']); np.random.set_state(rng['numpy'])
    else:
        torch.manual_seed(cfg['seed']+rank); random.seed(cfg['seed']+rank); np.random.seed(cfg['seed']+rank)
    for p in actor.parameters():
        if p.requires_grad:
            dist.broadcast(p.data,src=0)
    history=IndexedJsonl(cfg['history_file'],cfg['indexes']['history_file'])
    rounds=[ids[i:i+cfg['products_per_round']] for i in range(0,len(ids),cfg['products_per_round'])]
    emit(root,rank,'route-actor-ready',parent_sha256=cfg['parent_sha256'],train_roots=len(ids),
         accepted_source_rows=cfg['train_reactions'],next_round=start,total_rounds=len(rounds),
         reference_multistep_roots=audit['multistep_witness_roots_lower_bound'])
    for index in range(start,len(rounds)):
        own=[byid[rid] for rid in rounds[index][rank::world]]
        version=f'round{index:06d}:{actor_sha}'
        directory=root/f'round-{index:06d}'/f'rank{rank:02d}'
        began=time.monotonic()
        groups=collect_round(own,stock,protected,actor,tokenizer,cfg,directory,version)
        sampling_seconds=time.monotonic()-began
        gt=[]
        for row in own:
            if row['gt_verified']:
                gt.extend(supervised_sequence(tokenizer,r,cfg['max_context']) for r in history.get(row['reaction_id']))
        began=time.monotonic()
        stats=optimize(actor,reference,optimizer,groups,gt,cfg,rank)
        step+=int(stats['optimizer_updated'])
        stats.update(sampling_seconds=sampling_seconds,optimization_seconds=time.monotonic()-began,
            solved_episodes=sum(e['status']=='stock_solved' for g in groups for e in g),
            multireaction_solved=sum(e['status']=='stock_solved' and len(e['reactions'])>=2 for g in groups for e in g),
            template_diagnostics='PENDING_OFFLINE_ETA_ZERO',gt_reactions=sum(r['gt_verified'] for r in own))
        parts=[None]*world; dist.all_gather_object(parts,stats)
        rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state())
        rngs=[None]*world; dist.all_gather_object(rngs,rng)
        next_sha=[None]
        if rank==0:
            def writer(path):
                actor.save_pretrained(path,safe_serialization=True)
                torch.save(optimizer.state_dict(),path/'optimizer.pt')
                torch.save(rngs,path/'rng.pt')
            saved=publish_checkpoint(root,index+1,dict(contract_sha256=digest,behavior_version=index+1,
                next_round=index+1,optimizer_step=step,training_order_sha256=order_sha,
                visited_train_roots=sum(map(len,rounds[:index+1])),round_metrics=parts),writer)
            next_sha[0]=sha(saved/'adapter_model.safetensors')
        dist.broadcast_object_list(next_sha,src=0)
        actor_sha=next_sha[0]
        emit(root,rank,'route-round-complete',round=index+1,total_rounds=len(rounds),optimizer_step=step,
             visited_train_roots=sum(map(len,rounds[:index+1])),train_denominator=len(ids),
             percent=100*sum(map(len,rounds[:index+1]))/len(ids),actor_sha256=actor_sha,metrics=parts)
    if rank==0:
        durable_json(root/'completion.json',dict(contract_sha256=digest,visited_train_roots=len(ids),
                     optimizer_steps=step,actor_sha256=actor_sha,experimental_improvement='NOT_EVALUATED'))
    history.close(); dist.barrier(); dist.destroy_process_group(); lease.__exit__(None,None,None)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract',required=True,type=Path)
    train_route_policy(parser.parse_args().contract)
