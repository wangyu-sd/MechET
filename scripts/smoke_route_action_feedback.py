"""Explicitly authorized whole-route diagnostic; no optimizer or policy changes."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from collections import Counter
import json
from pathlib import Path
import time
from types import SimpleNamespace


def partial_report(ep):
    """Keep the live environment untouched when the diagnostic boundary is reached."""
    if ep.status is not None:
        report = ep.finish_report()
    else:
        report = dict(episode_id=ep.uid, root=ep.root, public_root=ep.public_root,
                      status='smoke_decision_cap_censored', error='', reactions=ep.reactions,
                      records=ep.records, stock_leaves=ep.stock_leaves, pending=ep.pending,
                      depth=ep.depth, gt_used_for_generation_or_stopping=False)
        report.update(seed=ep.seed,route_endpoint_contract=ep.cfg['route_endpoint_contract'],
                      public_observation_contract=ep.cfg['public_observation_contract'])
    report['environment_status'] = ep.status
    report['current_obligation'] = deepcopy(ep.current)
    return report


def run(manifest_path):
    import torch, transformers, peft
    from peft import PeftModel
    from safetensors.torch import load_file
    from mechet.route_vllm_adapter import verify_hashes, sha256
    from mechet.route_training_contract import atomic_json
    from mechet.external_route_actor import verify_actor_binding
    from mechet.external_route_rl import TargetOnlyRouteEpisode, HiddenRouteReward
    from mechet.route_event_history import EVENT_ROUTE_HISTORY, ACTION_ROUTE_HISTORY
    from mechet.route_action_feedback import semantic_action, tools_for_request
    from mechet.route_precision import configure_precision, policy_autocast
    from mechet.qwen35_protocol import load_language_model, OFFICIAL_REVISION, tool_prefix
    from mechet.external_route_io import BatchedNativeRouteSampler, ReceiptBatch
    from scripts.replay_route_hf_precision import source_master_names
    from scripts.build_natural_language_event_sft import TOOLS
    from scripts.pr96_earho_contract import token_logps_batch
    manifest = json.loads(Path(manifest_path).read_text())
    root = Path(manifest['output_dir']); root.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    def event(name, **values):
        value = dict(event=name, elapsed_seconds=time.monotonic()-began, **values)
        atomic_json(root/'progress.json', value)
        print(json.dumps(value), flush=True)
    verify_hashes(manifest['files_sha256'])
    cfg = json.loads(Path(manifest['learner_contract']).read_text())
    provenance = verify_actor_binding(cfg)
    tasks = json.loads(Path(manifest['public_tasks']).read_text())
    assert len(tasks)==2 and all(set(t)=={'task_id','target'} for t in tasks)
    assert manifest['arms']==['deployed_full_history_v3','repaired_action_feedback_v8']
    assert manifest['max_decisions_per_episode']==64 and manifest['replicas_per_target']==2
    assert cfg['public_observation_contract']==EVENT_ROUTE_HISTORY
    assert torch.__version__.startswith('2.6.0') and torch.version.cuda=='11.8'
    assert transformers.__version__=='5.5.0' and peft.__version__=='0.18.1'
    torch.cuda.set_device(0); torch.set_num_threads(4)
    assert 'H20' in torch.cuda.get_device_name(0)
    configure_precision(cfg)
    event('long-route-loading', checkpoint=cfg['parent'], parent_sha256=cfg['parent_sha256'])
    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg['base_path'], revision=OFFICIAL_REVISION, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    actor, _ = load_language_model(cfg['base_path'], dtype=torch.bfloat16)
    actor = PeftModel.from_pretrained(actor, cfg['parent'], is_trainable=True).cuda().eval()
    for module in actor.modules():
        if isinstance(module, torch.nn.Dropout): module.p=0.
    def audit():
        source = Path(cfg['parent'])/'adapter_model.safetensors'
        assert sha256(source)==cfg['parent_sha256']
        saved=load_file(str(source),device='cpu'); mapping=source_master_names(saved)
        params=dict(actor.named_parameters())
        assert {n for n in params if '.lora_' in n}==set(mapping.values())
        for name,mapped in mapping.items():
            p=params[mapped]
            assert p.device.type=='cuda' and p.dtype==torch.float32 and torch.isfinite(p).all()
            assert p.shape==saved[name].shape and torch.equal(p.detach().cpu(),saved[name])
        layers=[m for m in actor.modules() if hasattr(m,'lora_A') and len(m.lora_A)]
        assert len(layers)==186 and all(not m.disable_adapters and 'default' in m.active_adapters for m in layers)
        return dict(tensor_count=len(mapping),active_modules=len(layers),exact_cuda_source_equality=True,source_sha256=cfg['parent_sha256'])
    before=audit()
    dataset=Path(cfg['dataset'])
    stock=set((dataset/'stock.txt').read_text().splitlines())
    protected=json.loads((dataset/'training_protected_identities.json').read_text())
    class NativeEpisode(TargetOnlyRouteEpisode):
        def _messages(self): return deepcopy(self.chemistry.messages(self.node))
    def contexts(arm):
        cls=NativeEpisode if arm=='native_control' else TargetOnlyRouteEpisode
        ecfg=dict(public_observation_contract=(ACTION_ROUTE_HISTORY if arm=='repaired_action_feedback_v8' else EVENT_ROUTE_HISTORY),max_consecutive_recoveries=cfg['max_consecutive_recoveries'],
                  behavior_version='long-route-smoke/'+cfg['parent_sha256']+'/'+arm,
                  max_action_tokens=cfg['max_action_tokens'],protected_identities=protected,concurrent_executors=4)
        return [dict(task=t,replica=k,ep=cls(ecfg,t['target'],stock,'long_route_smoke_20261113_01/'+t['task_id']+'/'+str(k),17),
                     last_probability_reaction=None) for t in tasks for k in range(2)]
    control=contexts('native_control')[0]['ep'].next_decision()
    ids=tokenizer(tool_prefix(tokenizer,control.messages,TOOLS),return_tensors='pt',add_special_tokens=False)
    ids={k:v.cuda() for k,v in ids.items()}
    with torch.inference_mode(),policy_autocast(actor,cfg['policy_precision']):
        enabled=actor(**ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        with actor.disable_adapter():disabled=actor(**ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    effect=(enabled-disabled).abs().max().item()
    assert effect>1e-5 and torch.isfinite(enabled).all()
    del ids,enabled,disabled
    event('long-route-actual-gpu-verified',audit=before,active_logit_effect=effect)
    reports={}; probability_audits=[]; decisions=0
    local=dict(cfg,seed=17,generation_batch_size=4,pad_token_id=tokenizer.pad_token_id,_sha=sha256(manifest_path))
    for arm in manifest['arms']:
        ctx=contexts(arm)
        execution=ReceiptBatch(root/arm/'executed.jsonl',cfg=local)
        sampler=BatchedNativeRouteSampler(actor,tokenizer,local,root/arm/'raw.jsonl',execution)
        with ThreadPoolExecutor(max_workers=4) as pool:
            while True:
                active=[c for c in ctx if c['ep'].status is None and len(c['ep'].records)<64]
                pairs=[(c,c['ep'].next_decision()) for c in active]
                pairs=[(c,r) for c,r in pairs if r is not None]
                if not pairs:break
                outputs=sampler.generate([r for c,r in pairs]); decisions+=len(outputs)
                assert len(outputs)==len(pairs)
                for (context,request),output in zip(pairs,outputs):
                    assert output['request_id']==request.request_id and output['behavior_version']==request.behavior_version
                    output['offered_tool_names']=[t['function']['name'] for t in tools_for_request(request)]
                    check=(context['last_probability_reaction']!=request.reaction_id or len(context['ep'].records)%8==0)
                    if check and output.get('generated_token_ids'):
                        with torch.inference_mode():
                            actual=token_logps_batch(actor,[(output['prompt_token_ids'],output['generated_token_ids'])],tokenizer.pad_token_id,precision=cfg['policy_precision'])[0]
                        expected=torch.tensor(output['behavior_logprobs'],device=actual.device,dtype=actual.dtype)
                        assert len(actual)==len(output['generated_token_ids']) and torch.isfinite(actual).all()
                        evidence=dict(arm=arm,episode_id=context['ep'].uid,decision=len(context['ep'].records)+1,
                                      reaction_id=request.reaction_id,max_abs_drift=(actual-expected).abs().max().item())
                        probability_audits.append(evidence)
                        output['diagnostic_probability_check']=evidence
                        context['last_probability_reaction']=request.reaction_id
                reaction_counts=[len(c['ep'].reactions) for c,r in pairs]
                futures=[pool.submit(c['ep'].accept,o) for (c,r),o in zip(pairs,outputs)]
                for future in futures:future.result()
                for (c,request),output,prior_reactions in zip(pairs,outputs,reaction_counts):
                    ep=c['ep']; execution.append(ep.records[-1])
                    # Persist at every reaction boundary and each fourth decision.
                    if len(ep.reactions)>prior_reactions or ep.status is not None or len(ep.records)%4==0:
                        atomic_json(root/arm/('target'+str(tasks.index(c['task'])))/('replica'+str(c['replica'])+'.snapshot.json'),ep.snapshot(include_stock=False))
                event('long-route-continuing',arm=arm,model_decisions=decisions,
                      episodes=[dict(target=tasks.index(c['task']),replica=c['replica'],decisions=len(c['ep'].records),
                                     reactions=len(c['ep'].reactions),depth=c['ep'].depth,status=c['ep'].status,
                                     pending=len(c['ep'].pending)+int(c['ep'].current is not None),stock_leaves=len(c['ep'].stock_leaves)) for c in ctx])
        execution.flush()
        # References are opened only AFTER policy generation for this arm is over.
        results=[]
        with HiddenRouteReward(dataset/'references.sqlite',stock,split='training') as oracle:
            for c in ctx:
                ep=c['ep']; result=partial_report(ep)
                result.update(task_id=c['task']['task_id'],replica=c['replica'],arm=arm)
                result['reference_evidence']=oracle.score(c['task']['task_id'],result)
                atomic_json(root/arm/('target'+str(tasks.index(c['task'])))/('replica'+str(c['replica'])+'.json'),result)
                results.append(result)
        repeated=0;skipped=0;recovered_episodes=0
        for result in results:
            failed=set();had_failure=False;recovered=False
            for record in result['records']:
                parsed_action=semantic_action(record.get('raw',''))
                key=(record['reaction_id'],record['state_before'],parsed_action[0]) if parsed_action else None
                if not record['accepted']:
                    if key is not None:
                        repeated+=int(key in failed);failed.add(key)
                    had_failure=True
                elif had_failure:recovered=True
                skipped+=int(record.get('executor_skipped')=='repeated_rejected_action')
            recovered_episodes+=int(recovered)
        summary=dict(episodes=len(results),model_decisions=sum(len(r['records']) for r in results),
                     repeated_rejected_proposals=repeated,skipped_repeated_executor_calls=skipped,
                     episodes_with_accepted_action_after_failure=recovered_episodes,
                     started_reaction_programs=sum(len({x['reaction_id'] for x in r['records']}) for r in results),
                     completed_reactions=sum(len(r['reactions']) for r in results),
                     episodes_with_at_least_two_reactions=sum(len(r['reactions'])>=2 for r in results),
                     maximum_depth=max(r['depth'] for r in results),
                     stock_closed=sum(r['reference_evidence'].get('structural_stock_closed',False) for r in results),
                     reference_verified_closed=sum(r['reference_evidence']['verified_stock_closed'] for r in results),
                     statuses=dict(Counter(r['status'] for r in results)),
                     missing_atom_errors=sum(x.get('error','').startswith('KeyError:') for r in results for x in r['records']),
                     rejected_finishes=sum('FINISH' in x.get('error','') or x.get('error','').startswith('ROUTE_CYCLE:') for r in results for x in r['records']),
                     supported_reference_edges=sum(r['reference_evidence']['supported_reactions'] for r in results),
                     unsupported_edges=sum(r['reference_evidence']['unsupported_reactions'] for r in results))
        reports[arm]=summary; atomic_json(root/arm/'summary.json',summary)
        event('long-route-arm-complete',arm=arm,summary=summary)
    after=audit()
    max_drift=max((r['max_abs_drift'] for r in probability_audits),default=None)
    baseline=reports['deployed_full_history_v3'];candidate=reports['repaired_action_feedback_v8']
    behavior_improved=(candidate['repeated_rejected_proposals']<baseline['repeated_rejected_proposals']
        and candidate['completed_reactions']>=baseline['completed_reactions']
        and candidate['stock_closed']>=baseline['stock_closed'] and candidate['missing_atom_errors']==0
        and candidate['statuses'].get('resource_censored',0)==0)
    result=dict(scope=manifest['scope'],checkpoint=cfg['parent'],parent_sha256=cfg['parent_sha256'],
                behavior_status='IMPROVED' if behavior_improved else 'NOT_ESTABLISHED',
                actual_gpu_audit_before=before,actual_gpu_audit_after=after,active_logit_effect=effect,
                hardware=torch.cuda.get_device_name(0),summaries=reports,model_decisions=decisions,optimizer_updates=0,
                probability_audit_count=len(probability_audits),max_audited_probability_drift=max_drift,
                numerical_status='PASS' if max_drift is not None and max_drift<=.25 else 'FAIL',
                multistep_expansion_status='OBSERVED' if candidate['episodes_with_at_least_two_reactions'] else 'NOT_OBSERVED',
                reference_closure_status='OBSERVED' if candidate['reference_verified_closed'] else 'NOT_OBSERVED',
                source_provenance=provenance,elapsed_seconds=time.monotonic()-began,
                limitation='Two fixed TRAIN roots, two independent replicas per arm. Reference support is hidden reference-edge agreement, not experimental chemical validation. A 64-decision cap is diagnostic censoring, not chemical failure. Fresh v3 and repaired v8 both preserve complete history. v8 scopes past aliases, adds current-state constraints, advertises eligible tools and reuses equivalent rejected execution results. No logits mask or proposal filtering. No MCTS, training, or process-credit deployment.')
    atomic_json(root/'probability_audits.json',probability_audits)
    atomic_json(root/'report.json',result)
    event('long-route-diagnostic-complete',numerical_status=result['numerical_status'],
          multistep_expansion_status=result['multistep_expansion_status'],reference_closure_status=result['reference_closure_status'],behavior_status=result['behavior_status'])
