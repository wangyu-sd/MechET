"""One-shot original-input forward/backward diagnosis; never optimizer.step()."""
import argparse
import json
from pathlib import Path
import time
import traceback


def run(manifest_path):
    import hashlib
    manifest=json.loads(Path(manifest_path).read_text())
    output=Path(manifest['output_dir']).resolve()
    if not output.is_relative_to('/aaa/fionafyang/buddy1'):
        raise ValueError('SHARED_STORAGE_REQUIRED')
    output.mkdir(parents=True,exist_ok=True)
    try:
        with (output/'attempt_started.json').open('x') as writer:
            json.dump(dict(started_unix=time.time()),writer)
    except FileExistsError:
        print('DIAGNOSTIC_ALREADY_ATTEMPTED_NO_AUTOMATIC_REPLAY',flush=True)
        return
    report=dict(scope='original_route_update_memory_software_check_v1',
                optimizer_updates=0,new_policy_rollouts=0,status='RUNNING')
    def save(event,**values):
        report.update(event=event,updated_unix=time.time(),**values)
        path=output/'report.json';temporary=output/'report.json.writing'
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(path)
        print(json.dumps(dict(event=event,**values)),flush=True)
    def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    save('input-verification')
    try:
        if manifest.get('scope')!='original_route_update_memory_software_check_v1':
            raise ValueError('UPDATE_MEMORY_SOFTWARE_SCOPE_REQUIRED')
        for key in ('contract','pairs'):
            if digest(manifest[key])!=manifest[key+'_sha256']:
                raise ValueError('UPDATE_MEMORY_INPUT_HASH_CHANGED:'+key)
        cfg=json.loads(Path(manifest['contract']).read_text())
        if Path(__file__).resolve().parents[1]!=Path(cfg['code_root']).resolve():
            raise ValueError('UPDATE_MEMORY_SOURCE_ORIGIN_MISMATCH')
        from mechet.route_runtime_efficiency import configure_profile,require_kernel_unit
        configure_profile(cfg,Path(cfg['code_root']))
        require_kernel_unit(cfg,manifest['contract_sha256'])
        from mechet.route_transformers_import import import_transformers_indexed
        import_transformers_indexed(cfg)
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer
        from scripts.prepare_external_route_rl import verify_contract
        from mechet.qwen35_protocol import load_language_model,OFFICIAL_REVISION
        from mechet.route_training_memory import checkpointed_policy_forward
        from scripts.pr96_earho_contract import token_logps_batch
        verify_contract(manifest['contract'])
        pairs=json.loads(Path(manifest['pairs']).read_text())
        if pairs['actor_sha256']!=cfg['parent_sha256']:
            raise ValueError('UPDATE_MEMORY_ACTOR_MISMATCH')
        if len(pairs['long_cases'])!=cfg['world_size'] or not pairs['control']:
            raise ValueError('ORIGINAL_RANK_INPUTS_REQUIRED')
        if not cfg['training_gradient_checkpointing'] or cfg['loss_batch_size']!=1:
            raise ValueError('UPDATE_MEMORY_REPAIR_REQUIRED')
        if not torch.cuda.is_available() or 'H20' not in torch.cuda.get_device_name(0):
            raise ValueError('REAL_H20_REQUIRED')
        torch.cuda.set_device(0);torch.set_num_threads(cfg['cpu_threads_per_rank'])
        save('model-loading',gpu=torch.cuda.get_device_name(0),actor_sha256=cfg['parent_sha256'])
        tokenizer=AutoTokenizer.from_pretrained(cfg['base_path'],revision=OFFICIAL_REVISION,local_files_only=True)
        pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        base,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        actor=PeftModel.from_pretrained(base,cfg['parent'],is_trainable=True).to(0).eval()
        base,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        reference=PeftModel.from_pretrained(base,cfg['parent'],is_trainable=False).to(0).eval()
        for p in reference.parameters():p.requires_grad_(False)
        for m in actor.modules():
            if isinstance(m,torch.nn.Dropout):m.p=0.
        trainable={n:p for n,p in actor.named_parameters() if p.requires_grad}
        def score_backward(record,checkpointed):
            actor.zero_grad(set_to_none=True)
            seq=[(record['prompt_token_ids'],record['generated_token_ids'])]
            if sum(map(len,seq[0]))>cfg['max_context']:
                raise ValueError('UPDATE_MEMORY_CONTEXT_MISMATCH')
            with torch.no_grad():
                ref=torch.cat(token_logps_batch(reference,seq,pad))
                if not torch.isfinite(ref).all():raise ValueError('NONFINITE_REFERENCE_LOGPS')
            with checkpointed_policy_forward(actor,dict(training_gradient_checkpointing=checkpointed)):
                values=torch.cat(token_logps_batch(actor,seq,pad))
                if not torch.isfinite(values).all():raise ValueError('NONFINITE_ACTOR_LOGPS')
                (-values.mean()).backward()
            grads={n:p.grad.detach().cpu().clone() for n,p in trainable.items() if p.grad is not None}
            if not grads or any(not torch.isfinite(g).all() for g in grads.values()):
                raise ValueError('MISSING_OR_NONFINITE_LORA_GRADIENT')
            if not any(torch.count_nonzero(g).item() for g in grads.values()):
                raise ValueError('ZERO_LORA_GRADIENT')
            if actor.training:raise ValueError('SAMPLING_EVAL_MODE_NOT_RESTORED')
            return values.detach().cpu(),grads
        save('mixed-model-gradient-parity')
        control=pairs['control']
        plain,plain_grads=score_backward(control,False)
        checked,checked_grads=score_backward(control,True)
        torch.testing.assert_close(plain,checked,rtol=1e-3,atol=1e-3)
        if plain_grads.keys()!=checked_grads.keys():raise ValueError('LORA_GRADIENT_KEYS_CHANGED')
        difference=sum((plain_grads[n].float()-checked_grads[n].float()).square().sum().item() for n in plain_grads)**.5
        norm=sum(g.float().square().sum().item() for g in plain_grads.values())**.5
        if difference/max(norm,1e-12)>.02:raise ValueError('MIXED_MODEL_GRADIENT_PARITY_FAILED')
        save('mixed-model-gradient-parity-pass',relative_gradient_error=difference/max(norm,1e-12),
             control_tokens=len(control['prompt_token_ids'])+len(control['generated_token_ids']))
        del plain,checked,plain_grads,checked_grads
        outcomes=[]
        for record in pairs['long_cases']:
            actor.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            began=time.monotonic()
            save('original-long-input-forward-backward',request_id=record['request_id'],
                 total_tokens=len(record['prompt_token_ids'])+len(record['generated_token_ids']))
            values,grads=score_backward(record,True)
            torch.cuda.synchronize()
            outcomes.append(dict(request_id=record['request_id'],
                total_tokens=len(record['prompt_token_ids'])+len(record['generated_token_ids']),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-began))
            del values,grads
            save('original-long-input-pass',cases=outcomes)
        actor.zero_grad(set_to_none=True)
        save('complete',status='PASS',cases=outcomes,
             meaning='Original-input numerical/gradient check only; no optimizer step or new chemistry evaluation.')
    except Exception:
        save('failed',status='FAIL',traceback=traceback.format_exc())
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    run(parser.parse_args().manifest)
