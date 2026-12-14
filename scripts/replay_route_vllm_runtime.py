"""Paired original-input runtime verification, never chemical evaluation or RL."""
import argparse
from concurrent.futures import as_completed
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time


def run(manifest_path):
    from mechet.route_vllm_adapter import sha256,verify_hashes
    from mechet.route_training_contract import atomic_json
    manifest=json.loads(Path(manifest_path).read_text())
    if manifest['scope']!='original_dispatch_runtime_software_check_v1':raise ValueError('REPLAY_SCOPE')
    for key in ('logprob_max_abs_tolerance','gradient_relative_tolerance'):
        if (type(manifest[key]) not in (int,float) or not math.isfinite(manifest[key])
                or manifest[key]<=0):raise ValueError('INVALID_REPLAY_NUMERICAL_TOLERANCE:'+key)
    verify_hashes(manifest['files_sha256'])
    learner_cfg=json.loads(Path(manifest['learner_contract']).read_text())
    cfg=dict(learner_cfg)
    cfg.update(inference_backend='vllm',vllm_runtime=json.loads(Path(manifest['runtime_config']).read_text()),
        output_dir=manifest['output_dir'],_sha=sha256(manifest_path),
        _rollout_adapter_path=cfg['parent'])
    from mechet.route_vllm_contract import configure_runtime
    configure_runtime(cfg,cfg['vllm_runtime'])
    cfg['vllm_runtime']=dict(cfg['vllm_runtime'],software_replay=True)
    root=Path(cfg['output_dir']);root.mkdir(parents=True,exist_ok=True)
    if (root/'attempt_started.json').exists():raise ValueError('REPLAY_ALREADY_ATTEMPTED')
    atomic_json(root/'attempt_started.json',dict(manifest_sha256=sha256(manifest_path),started_unix=time.time()))
    def event(name,**values):
        stage[0]=name
        data=dict(event=name,updated_unix=time.time(),**values)
        atomic_json(root/'progress.json',data);print(json.dumps(data),flush=True)
    process=None;matrix=[];probability_failed=False;diagnostic_errors=[];current_batch_size=None
    stage=["initializing"]
    try:
        from mechet.route_runtime_efficiency import configure_profile,require_kernel_unit
        configure_profile(learner_cfg,Path(manifest['learner_code_root']))
        require_kernel_unit(learner_cfg,sha256(manifest['learner_contract']))
        from mechet.route_transformers_import import import_transformers_indexed
        import_transformers_indexed(cfg)
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer
        from mechet.qwen35_protocol import load_language_model,OFFICIAL_REVISION
        from mechet.external_route_actor import verify_actor_binding
        from mechet.route_vllm_protocol import validate_probe
        from mechet.route_policy_objective import action_loss
        from mechet.route_training_memory import checkpointed_policy_forward
        from scripts.pr96_earho_contract import token_logps_batch
        from mechet.route_vllm_backend import (start_vllm_process,bind_rollout_adapter,VllmRouteSampler)
        from mechet.external_route_io import BatchedNativeRouteSampler,ReceiptBatch
        verify_actor_binding(cfg)
        torch.cuda.set_device(0);torch.set_num_threads(cfg['cpu_threads_per_rank'])
        if 'H20' not in torch.cuda.get_device_name():raise ValueError('ACTUAL_H20_REQUIRED')
        event('loading-learner-reference',parent_sha256=cfg['parent_sha256'])
        tokenizer=AutoTokenizer.from_pretrained(cfg['base_path'],revision=OFFICIAL_REVISION,local_files_only=True)
        tokenizer.padding_side='left'
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        actor,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        actor=PeftModel.from_pretrained(actor,cfg['parent'],is_trainable=True).cuda().eval()
        reference,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        reference=PeftModel.from_pretrained(reference,cfg['parent'],is_trainable=False).cuda().eval()
        for parameter in reference.parameters():parameter.requires_grad_(False)
        for module in actor.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.
        cfg['pad_token_id']=tokenizer.pad_token_id
        data=json.loads(Path(manifest['original_requests']).read_text())
        requests=[SimpleNamespace(**r) for r in data['requests']]
        if len(requests)!=64 or len({r.behavior_version for r in requests})!=1:
            raise ValueError('ORIGINAL_FULL_DISPATCH_REQUIRED')
        version=requests[0].behavior_version
        event('starting-isolated-vllm',requests=len(requests))
        began=time.monotonic();process=start_vllm_process(cfg)
        audit=bind_rollout_adapter(cfg,version)
        engine_start_seconds=time.monotonic()-began
        if len(audit)!=1 or audit[0]['tensor_count']!=372 or audit[0]['module_count']!=186:
            raise ValueError('EXHAUSTIVE_REAL_ADAPTER_AUDIT_REQUIRED')
        event('engine-loaded-all-adapter-tensors',audit=audit,seconds=engine_start_seconds)
        writers=ReceiptBatch(root/'hf_executions.jsonl')
        hf_warm=BatchedNativeRouteSampler(actor,tokenizer,cfg,root/'hf_warm_generation.jsonl',writers)
        began=time.monotonic();warm_hf=hf_warm.generate(requests);hf_warm_seconds=time.monotonic()-began
        atomic_json(root/'hf_warm_outputs.json',warm_hf)
        warm_sampler=VllmRouteSampler(process,tokenizer,cfg,root/'vllm_warm_generation.jsonl')
        began=time.monotonic()
        try:
            warm_futures=[warm_sampler.submit(r) for r in requests]
            warm_native=[f.result() for f in warm_futures]
        finally:warm_sampler.close()
        process.rpc('drain',{}).result(timeout=process.timeout)
        vllm_warm_seconds=time.monotonic()-began
        atomic_json(root/'vllm_warm_outputs.json',warm_native)
        for expected,h,n in zip(data['prompt_token_ids'],warm_hf,warm_native):
            if expected!=h['prompt_token_ids'] or expected!=n['prompt_token_ids']:
                raise ValueError('ORIGINAL_WARM_PROMPT_PARITY')
        event('matched-full-request-warmups-complete',hf_seconds=hf_warm_seconds,
              vllm_seconds=vllm_warm_seconds,requests_per_backend=64)
        version='software-timed:'+cfg['parent_sha256']
        requests=[SimpleNamespace(**dict(vars(r),behavior_version=version)) for r in requests]
        began=time.monotonic();bind_rollout_adapter(cfg,version)
        rebind_seconds=time.monotonic()-began
        hf=BatchedNativeRouteSampler(actor,tokenizer,cfg,root/'hf_generation.jsonl',writers)
        began=time.monotonic();hf_outputs=hf.generate(requests);hf_seconds=time.monotonic()-began
        for expected,value in zip(data['prompt_token_ids'],hf_outputs):
            if value['prompt_token_ids']!=expected:raise ValueError('ORIGINAL_HF_PROMPT_PARITY')
        atomic_json(root/'hf_outputs.json',hf_outputs)
        event('hf-original-dispatch-complete',requests=len(hf_outputs),seconds=hf_seconds)
        sampler=VllmRouteSampler(process,tokenizer,cfg,root/'vllm_generation.jsonl')
        native_outputs=[None]*len(requests);began=time.monotonic()
        try:
            pending={sampler.submit(r):i for i,r in enumerate(requests)}
            for future in as_completed(pending):native_outputs[pending[future]]=future.result()
        finally:sampler.close()
        process.rpc('drain',{}).result(timeout=process.timeout)
        vllm_seconds=time.monotonic()-began
        for expected,value in zip(data['prompt_token_ids'],native_outputs):
            if value['prompt_token_ids']!=expected:raise ValueError('ORIGINAL_VLLM_PROMPT_PARITY')
        atomic_json(root/'vllm_outputs.json',native_outputs)
        event('vllm-original-dispatch-complete',requests=len(native_outputs),seconds=vllm_seconds)
        from mechet.route_probability_audit import compare_receipt
        tolerance=manifest['logprob_max_abs_tolerance']
        differences=[];comparisons=[];amp_comparisons=[]
        for value in native_outputs:
            with torch.no_grad():
                expected=token_logps_batch(actor,[(value['prompt_token_ids'],value['generated_token_ids'])],
                                          tokenizer.pad_token_id)[0]
            original=torch.tensor(value['behavior_logprobs'],device=expected.device)
            if not torch.isfinite(expected).all():raise ValueError('NONFINITE_HF_NATIVE_PROBABILITY_CHECK')
            differences.extend((expected-original).abs().tolist())
            comparisons.append(compare_receipt(value,expected.tolist(),tolerance))
        probability_failed=max(differences)>tolerance
        def diagnostic_compare(value,amp=False):
            try:
                from contextlib import nullcontext
                with torch.no_grad(),(torch.autocast('cuda',dtype=torch.bfloat16) if amp else nullcontext()):
                    estimate=token_logps_batch(actor,[(value['prompt_token_ids'],value['generated_token_ids'])],
                                               tokenizer.pad_token_id)[0]
                return compare_receipt(value,estimate.tolist(),tolerance)
            except Exception as exc:
                failure=dict(request_id=value['request_id'],autocast=amp,
                             error=type(exc).__name__+':'+str(exc))
                diagnostic_errors.append(failure)
                return failure
        amp_comparisons=[diagnostic_compare(value,True) for value in native_outputs]
        self_comparisons=[diagnostic_compare(value) for value in hf_outputs]
        historical=[]
        if manifest.get('historical_native_outputs'):
            try:
                previous=json.loads(Path(manifest['historical_native_outputs']).read_text())
                if len(previous)!=64:raise ValueError('HISTORICAL_FULL64_REQUIRED')
                historical=[dict(default=diagnostic_compare(value),
                    bf16_autocast_diagnostic=diagnostic_compare(value,True)) for value in previous]
            except Exception as exc:
                diagnostic_errors.append(dict(stage='historical_input',error=type(exc).__name__+':'+str(exc)))
        worst=max(range(len(comparisons)),key=lambda i:comparisons[i]['max_abs_difference'])
        repeated=diagnostic_compare(native_outputs[worst])
        atomic_json(root/'probability_diagnostics.json',dict(tolerance_unchanged=tolerance,
            native_vs_teacherforced=comparisons,hf_sampled_vs_teacherforced=self_comparisons,
            bf16_autocast_diagnostic_only=amp_comparisons,historical_full64=historical,
            repeated_worst_diagnostic_only=repeated,diagnostic_errors=diagnostic_errors,
            first_result_retained=True,autocast_does_not_change_primary_gate=True))
        original=data['original_receipts'][0]
        continuation=original['generated_token_ids']
        # Teacher-force a complete original assistant output, independently of
        # backend RNG. One unused generated token per probe is not an action.
        probe=process.rpc('probe_logprobs',dict(behavior_version=version,
            prompt_token_ids=original['prompt_token_ids'],continuation_token_ids=continuation)).result(
                timeout=process.timeout)
        tolerance=manifest['logprob_max_abs_tolerance']
        validate_probe(probe,version,len(continuation),tolerance)
        shift=max(abs(a-b) for a,b in zip(probe['base'],probe['adapter']))
        if not probe['probe_only'] or shift<1e-3:raise ValueError('VLLM_ADAPTER_FUNCTIONAL_EFFECT_MISSING')
        with torch.no_grad():
            expected=token_logps_batch(actor,[(original['prompt_token_ids'],continuation)],tokenizer.pad_token_id)[0]
            with actor.disable_adapter():
                base=token_logps_batch(actor,[(original['prompt_token_ids'],continuation)],tokenizer.pad_token_id)[0]
        validate_probe(dict(probe_only=True,behavior_version=version,base=base.tolist(),
                            adapter=expected.tolist()),version,len(continuation),tolerance)
        probe['hf_adapter_max_abs_difference']=max(abs(a-b) for a,b in zip(expected.tolist(),probe['adapter']))
        probe['hf_base_max_abs_difference']=max(abs(a-b) for a,b in zip(base.tolist(),probe['base']))
        atomic_json(root/'functional_probe.json',probe)
        probability_failed=max(max(differences),probe['hf_adapter_max_abs_difference'],
                               probe['hf_base_max_abs_difference'])>tolerance
        if probability_failed:
            atomic_json(root/'probability_parity_failure.json',dict(tolerance=tolerance,
                max_native_difference=max(differences),probe=probe))
            event('probability-gate-failed-continuing-independent-memory-checks',
                  max_abs_difference=max(differences),tolerance=tolerance)
        # Combined residency: original longest actor inputs + reference + engine
        # remain resident. This performs no optimizer.step and changes no weights.
        memory_inputs=json.loads(Path(manifest['training_inputs']).read_text())
        entries=memory_inputs['entries']
        for path,digest in memory_inputs['source_files_sha256'].items():
            if sha256(path)!=digest:raise ValueError('ORIGINAL_TRAINING_RECEIPT_CHANGED')
        if (memory_inputs['scope']!='original_optimizer_tensor_path_only_no_policy_update'
                or len(entries)<4 or not any(r['advantage']!=0 for r in entries)):
            raise ValueError('LONG_INPUT_AND_ACTUAL_POLICY_SIGNAL_REQUIRED')
        event('combined-residency-check',device_free_bytes=torch.cuda.mem_get_info()[0])
        from mechet.route_training_batches import training_batches
        from mechet.route_device_monitor import DeviceMemoryPeak
        import pynvml
        handle=torch.cuda._get_pynvml_handler(0)
        def device_memory():
            value=pynvml.nvmlDeviceGetMemoryInfo(handle)
            return value.used,value.free,value.total
        from collections import OrderedDict
        compact=OrderedDict()
        for row in entries:
            key=(tuple(row['prompt_token_ids']),tuple(row['generated_token_ids']),
                 tuple(row['behavior_logprobs']),row['advantage'],row['candidates'])
            compact[key]=compact.get(key,0)+row['multiplicity']
        physical_entries=list(compact.items())
        trainable=[p for p in actor.parameters() if p.requires_grad]
        def backward_original_inputs(size):
            actor.zero_grad(set_to_none=True);sizes=[]
            with checkpointed_policy_forward(actor,cfg):
                for batch in training_batches(physical_entries,size,131072):
                    pairs=[(list(key[0]),list(key[1])) for key,_ in batch]
                    with torch.no_grad():
                        refs=token_logps_batch(reference,pairs,tokenizer.pad_token_id)
                    values=token_logps_batch(actor,pairs,tokenizer.pad_token_id)
                    loss=None
                    for new,ref,(key,multiplicity) in zip(values,refs,batch):
                        _,_,old,advantage,k=key
                        behavior=torch.tensor(old,device=new.device,dtype=new.dtype)
                        part=action_loss(new,behavior,ref,advantage,clip=cfg['clip_epsilon'],
                            beta=cfg['kl_beta'],normalizer=cfg['loss_token_normalizer']*
                            memory_inputs['global_policy_groups']*k)['total']*multiplicity
                        loss=part if loss is None else loss+part
                    if not torch.isfinite(loss):raise ValueError('NONFINITE_REAL_OBJECTIVE_PROBE')
                    loss.backward();sizes.append(len(batch))
            gradients=[p.grad for p in trainable]
            if any(g is None or not torch.isfinite(g).all() for g in gradients):
                raise ValueError('COMBINED_RESIDENCY_NONFINITE_GRADIENT')
            flat=torch.cat([g.detach().reshape(-1).float() for g in gradients]).cpu()
            return flat,sizes
        baseline=None;matrix=[]
        for size in (1,2,4):
            current_batch_size=size
            try:
                torch.cuda.reset_peak_memory_stats()
                with DeviceMemoryPeak(device_memory) as device_peak:
                    # Memory includes warmup; steady-state timing excludes it.
                    warm,_=backward_original_inputs(size);del warm
                    torch.cuda.synchronize();began=time.monotonic()
                    flat,batch_sizes=backward_original_inputs(size);torch.cuda.synchronize()
                    seconds=time.monotonic()-began
                if baseline is None:baseline=flat.clone()
                relative=float((flat-baseline).norm()/baseline.norm().clamp_min(1e-12))
                free,total=torch.cuda.mem_get_info()
                candidate=dict(loss_batch_size=size,batch_sizes=batch_sizes,seconds=seconds,
                    gradient_relative_difference=relative,learner_peak_allocated=torch.cuda.max_memory_allocated(),
                    learner_peak_reserved=torch.cuda.max_memory_reserved(),device_free_after_bytes=free,
                    cuda_device_total_bytes=total,nvml_device_total_bytes=device_peak.total,
                    sampled_device_peak_used_bytes=device_peak.max_used,
                    sampled_device_min_free_bytes=device_peak.min_free,
                    device_memory_samples=device_peak.samples,device_poll_interval_seconds=device_peak.interval,
                    eligible=relative<=manifest['gradient_relative_tolerance']
                        and device_peak.min_free>.15*device_peak.total)
                matrix.append(candidate);del flat
                event('combined-residency-batch-complete',candidate=candidate)
            except torch.OutOfMemoryError:
                if size==1:raise
                actor.zero_grad(set_to_none=True);torch.cuda.empty_cache()
                matrix.append(dict(loss_batch_size=size,eligible=False,error='CUDA_OOM'))
            finally:
                actor.zero_grad(set_to_none=True)
                atomic_json(root/'physical_batch_matrix.json',dict(cases=matrix,
                    probability_failed=probability_failed,current_batch_size=size))
        eligible=[v for v in matrix if v['eligible']]
        if not eligible:raise ValueError('NO_VERIFIED_COLOCATED_LEARNER_BATCH')
        memory=min(eligible,key=lambda v:v['seconds'])
        sorted_diff=sorted(differences)
        report=dict(status='FAIL' if probability_failed or diagnostic_errors else 'PASS',
            failed_gates=(['VLLM_HF_PROBABILITY_PARITY_GATE'] if probability_failed else [])+(['DIAGNOSTIC_EVIDENCE_INCOMPLETE'] if diagnostic_errors else []),
            diagnostic_errors=diagnostic_errors,
            scope=manifest['scope'],manifest_sha256=sha256(manifest_path),
            actor_sha256=cfg['parent_sha256'],requests_per_backend=64,chemistry_executions=0,
            optimizer_updates=0,engine_start_seconds=engine_start_seconds,hf_wall_seconds=hf_seconds,
            hf_warm_seconds=hf_warm_seconds,vllm_warm_seconds=vllm_warm_seconds,
            adapter_rebind_seconds=rebind_seconds,timing_scope='both_backends_after_full_saved_dispatch_warmup',
            vllm_wall_seconds=vllm_seconds,observed_dispatch_wall_ratio=hf_seconds/vllm_seconds,
            logprob_max_abs_difference=max(differences),logprob_mean_abs_difference=sum(differences)/len(differences),
            logprob_p95_abs_difference=sorted_diff[int(.95*(len(sorted_diff)-1))],
            logprob_max_abs_tolerance=tolerance,
            functional_adapter_logprob_effect=shift,adapter_audit=audit,combined_residency=memory,
            physical_batch_matrix=matrix,selected_loss_batch_size=memory['loss_batch_size'],
            interpretation='Paired saved requests with different backend RNG kernels; no chemical score or whole-training speedup claim')
        atomic_json(root/'report.json',report);event('software-runtime-check-complete',report=report)
    except Exception as exc:
        atomic_json(root/'report.json',dict(status='FAIL',scope=manifest['scope'],
            error=type(exc).__name__+':'+str(exc),error_stage=stage[0],
            failed_gates=(['VLLM_HF_PROBABILITY_PARITY_GATE'] if probability_failed else [])+['INDEPENDENT_CHECK_ERROR'],
            physical_batch_matrix=matrix,current_batch_size=current_batch_size,diagnostic_errors=diagnostic_errors,
            optimizer_updates=0,chemistry_executions=0))
        raise
    finally:
        if process is not None:process.close(force=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
