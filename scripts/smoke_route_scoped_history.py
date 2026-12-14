"""Explicitly authorized fixed-state paired smoke, never training/benchmark data."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace


def audit_probe_batches(path):
    """A configured maximum B4 is not evidence that a physical B4 ran."""
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    returned=[r for r in rows if r.get('event')=='gpu-returned']
    sizes=[len(r['requests']) for r in returned]
    nonempty=sum(bool(ids) for r in returned for ids in r['generated_token_ids'])
    return dict(physical_batch_sizes=sizes,nonempty_outputs=nonempty,
                complete=sizes==[4] and nonempty==4)


def smoke_arms(manifest):
    if manifest['scope']=='explicit_user_authorized_paired_history_smoke_v1':
        expected=['native','v3','v4']
    elif manifest['scope']=='explicit_user_authorized_native_history_smoke_v1':
        expected=['native','v5']
    elif manifest['scope']=='explicit_user_authorized_native_last_history_smoke_v1':
        expected=['native','v6']
    elif manifest['scope']=='explicit_user_authorized_passive_history_smoke_v1':
        expected=['native','v7']
    else:
        raise ValueError('UNRECOGNIZED_SMOKE_SCOPE')
    if manifest.get('arms',expected)!=expected:
        raise ValueError('SMOKE_ARM_PROTOCOL_MISMATCH')
    return tuple(expected)


def behavior_evidence(summaries, results, candidate_arm):
    candidate=summaries[candidate_arm];native=summaries['native']
    changed_cases={r['case_id'] for r in results if r['arm']==candidate_arm and r['target_changing_flow']}
    eligible=(candidate['missing_atom_errors']==0 and candidate['historical_handle_rejections']==0
        and {1,3}.issubset(changed_cases) and candidate['target_changing_draws']>=native['target_changing_draws'])
    # V6's separately predeclared gate also requires committed reactions:
    # temporary graph movement alone cannot establish the requested repair.
    if candidate_arm in ('v6','v7'):
        eligible=eligible and candidate['productive_finishes']>=native['productive_finishes']
    return eligible


def run(manifest_path):
    manifest_path=Path(manifest_path)
    manifest=json.loads(manifest_path.read_text())
    root=Path(manifest['output_dir']);root.mkdir(mode=0o700,parents=True,exist_ok=True)
    began=time.monotonic()
    from mechet.route_training_contract import atomic_json,chemical_identity
    from mechet.route_vllm_adapter import verify_hashes
    def event(name,**values):
        data=dict(event=name,time=time.time(),elapsed_seconds=time.monotonic()-began,**values)
        atomic_json(root/'progress.json',data);print(json.dumps(data),flush=True)
    try:
        with (root/'attempt_started.json').open('x') as f:
            json.dump(dict(manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()),f)
        event('scope-smoke-verifying')
        arms=smoke_arms(manifest)
        candidate_arm=arms[-1]
        verify_hashes(manifest['files_sha256'])
        cfg=json.loads(Path(manifest['learner_contract']).read_text())
        from mechet.external_route_actor import verify_actor_binding
        verify_actor_binding(cfg)
        bank=json.loads(Path(manifest['cases']).read_text())
        assert len(bank['cases'])==4 and bank['parent_sha256']==cfg['parent_sha256']
        assert manifest['draw_seeds']==[17,18] and manifest['max_new_decisions']==8
        assert manifest['generation_batch_size']==1 and manifest['padding_probe_batch_size']==4
        import torch,peft,transformers
        from peft import PeftModel
        from transformers import AutoTokenizer
        from mechet.qwen35_protocol import load_language_model,OFFICIAL_REVISION
        from mechet.route_precision import configure_precision,policy_autocast
        from mechet.external_route_rl import TargetOnlyRouteEpisode
        from mechet.route_event_history import (EVENT_ROUTE_HISTORY,SCOPED_ROUTE_HISTORY,
            NATIVE_ROUTE_HISTORY,NATIVE_LAST_ROUTE_HISTORY,PASSIVE_ROUTE_HISTORY)
        from mechet.external_route_io import BatchedNativeRouteSampler,ReceiptBatch
        from mechet.agent_inference import parse_tool_calls
        from scripts.replay_route_hf_precision import audit_adapter_masters
        from scripts.pr96_earho_contract import token_logps_batch
        assert torch.__version__.startswith('2.6.0') and torch.version.cuda=='11.8'
        assert peft.__version__=='0.18.1' and transformers.__version__=='5.5.0'
        torch.cuda.set_device(0);torch.set_num_threads(4)
        assert 'H20' in torch.cuda.get_device_name(0)
        configure_precision(cfg)
        event('scope-smoke-loading-original-history89442',parent_sha256=cfg['parent_sha256'])
        tokenizer=AutoTokenizer.from_pretrained(cfg['base_path'],revision=OFFICIAL_REVISION,local_files_only=True)
        tokenizer.padding_side='left'
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        actor,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        actor=PeftModel.from_pretrained(actor,cfg['parent'],is_trainable=True).cuda().eval()
        reference,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        reference=PeftModel.from_pretrained(reference,cfg['parent'],is_trainable=False).cuda().eval()
        for p in reference.parameters():p.requires_grad_(False)
        for model in (actor,reference):
            for module in model.modules():
                if isinstance(module,torch.nn.Dropout):module.p=0.
        before=audit_adapter_masters(actor,reference,Path(cfg['parent'])/'adapter_model.safetensors')
        layers=[m for m in actor.modules() if hasattr(m,'lora_A') and len(m.lora_A)]
        assert len(layers)==186 and all(not m.disable_adapters and 'default' in m.active_adapters for m in layers)
        event('scope-smoke-actual-gpu-adapter-verified',audit=before,active_lora_modules=len(layers))
        stock=set((Path(cfg['dataset'])/'stock.txt').read_text().splitlines())
        class NativeViewEpisode(TargetOnlyRouteEpisode):
            def _messages(self):
                return deepcopy(self.chemistry.messages(self.node))
        def episode(case,arm):
            snapshot=deepcopy(case['snapshot'])
            snapshot['cfg']['public_observation_contract']={
                'native':EVENT_ROUTE_HISTORY,'v3':EVENT_ROUTE_HISTORY,
                'v4':SCOPED_ROUTE_HISTORY,'v5':NATIVE_ROUTE_HISTORY,
                'v6':NATIVE_LAST_ROUTE_HISTORY,'v7':PASSIVE_ROUTE_HISTORY}[arm]
            cls=NativeViewEpisode if arm=='native' else TargetOnlyRouteEpisode
            return cls.restore(snapshot,stock=stock)
        run_cfg=dict(cfg,pad_token_id=tokenizer.pad_token_id,_sha=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
        first_draws={};results=[];drifts=[];model_calls=0;request_attempts=0
        def sample(requests,cases,arm,seed,batch_size,path):
            nonlocal model_calls,request_attempts
            local_cfg=dict(run_cfg,seed=seed,generation_batch_size=batch_size)
            writer=ReceiptBatch(path/'executed.jsonl',cfg=local_cfg)
            sampler=BatchedNativeRouteSampler(actor,tokenizer,local_cfg,path/'raw.jsonl',writer)
            # Correlation IDs are not model input. Keep the physical ID and the
            # logical environment ID explicitly; identical keys pair RNG across arms.
            wire=[SimpleNamespace(**dict(vars(req),request_id=
                'smoke_case'+str(case['case_id'])+'/draw'+str(seed)+'/'+req.request_id))
                for req,case in zip(requests,cases)]
            outputs=sampler.generate(wire);request_attempts+=len(outputs)
            model_calls+=sum(not output.get('resource_error') for output in outputs)
            for output,transport,logical in zip(outputs,wire,requests):
                assert output['request_id']==transport.request_id
                output['sampler_request_id']=output['request_id']
                output['request_id']=logical.request_id
                if output.get('generated_token_ids'):
                    with torch.inference_mode():
                        actual=token_logps_batch(actor,[(output['prompt_token_ids'],output['generated_token_ids'])],
                            tokenizer.pad_token_id,precision='bf16_autocast')[0]
                    expected=torch.tensor(output['behavior_logprobs'],device=actual.device,dtype=actual.dtype)
                    drift=(actual.detach()-expected).abs().max().item()
                    assert torch.isfinite(actual).all() and len(actual)==len(output['generated_token_ids'])
                    drifts.append(drift);output['teacherforced_max_abs_drift']=drift
            return outputs
        # Verify the adapter affects a real native prompt, rather than merely
        # finding correctly named but disabled CUDA tensors.
        from mechet.qwen35_protocol import tool_prefix
        from scripts.build_natural_language_event_sft import TOOLS
        control=episode(bank['cases'][0],'native').next_decision()
        ids=tokenizer(tool_prefix(tokenizer,control.messages,TOOLS),return_tensors='pt',add_special_tokens=False)
        ids={k:v.cuda() for k,v in ids.items()}
        with torch.inference_mode(),policy_autocast(actor,'bf16_autocast'):
            enabled=actor(**ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            with actor.disable_adapter():disabled=actor(**ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        adapter_effect=(enabled-disabled).abs().max().item()
        assert adapter_effect>1e-5 and torch.isfinite(enabled).all()
        del enabled,disabled,ids
        event('scope-smoke-active-adapter-effect-confirmed',max_abs_logit_effect=adapter_effect)
        for arm in arms:
            for seed in manifest['draw_seeds']:
                contexts=[dict(case=c,ep=episode(c,arm),start=len(c['snapshot']['reactions']),
                    previous_records=len(c['snapshot']['records']),target_changing_flow=False,
                    stop=None,first_tool=None) for c in bank['cases']]
                for step in range(manifest['max_new_decisions']):
                    active=[c for c in contexts if c['stop'] is None]
                    if not active:break
                    requests=[c['ep'].next_decision() for c in active]
                    assert all(r is not None for r in requests)
                    outputs=sample(requests,[c['case'] for c in active],arm,seed,1,
                                   root/arm/('seed'+str(seed))/('step'+str(step)))
                    if step==0:first_draws[(arm,seed)]=deepcopy(outputs)
                    for context,output in zip(active,outputs):
                        ep=context['ep']
                        try:
                            calls=parse_tool_calls(output.get('raw',''));name=calls[0].name if len(calls)==1 else 'UNPARSED'
                        except Exception:name='UNPARSED'
                        if context['first_tool'] is None:context['first_tool']=name
                        ep.accept(output)
                        record=ep.records[-1]
                        if name=='apply_electron_flow' and record.get('accepted'):
                            changed=(chemical_identity(ep.chemistry.precursors(ep.node,ep.initial))!=ep.current['product'])
                            context['target_changing_flow']|=changed
                        if len(ep.reactions)>context['start']:context['stop']='productive_reaction_committed'
                        elif ep.status is not None:context['stop']=ep.status
                    event('scope-smoke-continuing',arm=arm,seed=seed,step=step+1,
                          model_calls=model_calls,active_contexts=sum(c['stop'] is None for c in contexts))
                for context in contexts:
                    ep=context['ep'];records=ep.records[context['previous_records']:]
                    result=dict(arm=arm,seed=seed,case_id=context['case']['case_id'],label=context['case']['label'],
                        first_tool=context['first_tool'],target_changing_flow=context['target_changing_flow'],
                        stop=context['stop'] or 'smoke_decision_cap_censored',new_decisions=len(records),
                        missing_atom_errors=sum(r.get('error','').startswith('KeyError:') for r in records),
                        historical_handle_rejections=sum('past_' in r.get('raw','') and not r.get('accepted') for r in records),
                        rejected_finish=sum('FINISH' in r.get('error','') or r.get('error','').startswith('ROUTE_CYCLE:') for r in records),
                        records=records)
                    results.append(result)
                    atomic_json(root/arm/('seed'+str(seed))/('case'+str(result['case_id'])+'.json'),result)
        probes=[];probe_coverage={}
        for arm in arms:
            eps=[episode(c,arm) for c in bank['cases']]
            requests=[ep.next_decision() for ep in eps]
            outputs=sample(requests,bank['cases'],arm,17,4,root/arm/'padding_probe')
            probe_coverage[arm]=audit_probe_batches(root/arm/'padding_probe'/'raw.jsonl')
            for case,single,batched in zip(bank['cases'],first_draws[(arm,17)],outputs):
                common=0;worst=0.
                for a,b,x,y in zip(single['generated_token_ids'],batched['generated_token_ids'],
                                   single['behavior_logprobs'],batched['behavior_logprobs']):
                    if a!=b:break
                    common+=1;worst=max(worst,abs(x-y))
                probes.append(dict(arm=arm,case_id=case['case_id'],same_output=
                    single['generated_token_ids']==batched['generated_token_ids'],
                    common_prefix_positions=common,max_common_prefix_logprob_difference=worst))
        after=audit_adapter_masters(actor,reference,Path(cfg['parent'])/'adapter_model.safetensors')
        summaries={arm:dict(continuations=8,target_changing_draws=sum(r['target_changing_flow'] for r in results if r['arm']==arm),
            productive_finishes=sum(r['stop']=='productive_reaction_committed' for r in results if r['arm']==arm),
            immediate_finish=sum(r['first_tool']=='finish_trace' for r in results if r['arm']==arm),
            missing_atom_errors=sum(r['missing_atom_errors'] for r in results if r['arm']==arm),
            historical_handle_rejections=sum(r['historical_handle_rejections'] for r in results if r['arm']==arm),
            rejected_finish=sum(r['rejected_finish'] for r in results if r['arm']==arm),
            resource_censored_continuations=sum(r['stop']=='resource_censored' for r in results if r['arm']==arm),
            capped_continuations=sum(r['stop']=='smoke_decision_cap_censored' for r in results if r['arm']==arm))
            for arm in arms}
        software_ok=(bool(drifts) and max(drifts)<=manifest['logprob_max_abs_tolerance']
                     and all(v['complete'] for v in probe_coverage.values()))
        behavior_ok=behavior_evidence(summaries,results,candidate_arm)
        report=dict(scope=manifest['scope'],arms=list(arms),candidate_arm=candidate_arm,
            status='PASS' if software_ok and behavior_ok else 'INCONCLUSIVE' if software_ok else 'FAIL',
            software_status='PASS' if software_ok else 'FAIL',behavior_status='EVIDENCE_OF_FIX' if behavior_ok else 'NOT_ESTABLISHED',
            parent_sha256=cfg['parent_sha256'],actual_gpu_master_audit_before=before,actual_gpu_master_audit_after=after,
            active_adapter_logit_effect=adapter_effect,model_calls=model_calls,request_attempts=request_attempts,
            model_calls_scope='completed policy sampling requests; excludes receipt/logit verification forwards',optimizer_updates=0,
            max_teacherforced_logprob_drift=max(drifts,default=0.),logprob_tolerance=manifest['logprob_max_abs_tolerance'],
            behavior_summary_by_arm=summaries,padding_probe=probes,probe_coverage=probe_coverage,
            elapsed_seconds=time.monotonic()-began,
            limitation='Four fixed diagnostic contexts, two seeds, eight-decision cap; not full route evaluation or RL improvement. Recorded prefix actions are fixed historical predictions, not fresh samples from each condition.')
        atomic_json(root/'report.json',report)
        event('scope-smoke-complete',status=report['status'],software_status=report['software_status'],
              behavior_status=report['behavior_status'],model_calls=model_calls,summaries=summaries)
    except BaseException as exc:
        atomic_json(root/'bootstrap_failure.json',dict(status='FAIL',error=type(exc).__name__+':'+str(exc)))
        event('scope-smoke-failed',error=type(exc).__name__+':'+str(exc))
        raise
