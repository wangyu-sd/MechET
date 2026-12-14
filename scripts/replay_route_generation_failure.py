"""One-shot software reproduction of an existing failed GPU request batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

REQUIRED_CODE=('scripts/replay_route_generation_failure.py',
    'src/mechet/route_policy_sampling.py','src/mechet/route_sampling_diagnostics.py',
    'src/mechet/route_transformers_import.py','src/mechet/route_runtime_efficiency.py',
    'src/mechet/qwen35_protocol.py','src/mechet/external_route_actor.py')


def digest(path):
    hasher=hashlib.sha256()
    with Path(path).open('rb') as reader:
        for block in iter(lambda:reader.read(8*1024*1024),b''):hasher.update(block)
    return hasher.hexdigest()


def verify_replay_files(manifest):
    if manifest.get('scope')!='route_generation_failure_replay_v1':
        raise ValueError('REPLAY_SCOPE_REQUIRED')
    bindings=manifest['files_sha256']
    for key in ('source_contract','batch_path'):
        if manifest[key] not in bindings:raise ValueError('REPLAY_BINDING_REQUIRED:'+key)
    def check(item):
        name,expected=item
        if digest(name)!=expected:raise ValueError('REPLAY_INPUT_HASH_CHANGED:'+name)
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(check,bindings.items()))
    cfg=json.loads(Path(manifest['source_contract']).read_text())
    code=Path(manifest['code_root']);code_hashes=manifest['code_files_sha256']
    if not set(REQUIRED_CODE).issubset(code_hashes):raise ValueError('REPLAY_BINDING_REQUIRED:code')
    inventory={str(p.relative_to(code)) for folder in ('scripts','src/mechet')
               for p in (code/folder).rglob('*.py')}
    if inventory!={name for name in code_hashes if name.endswith('.py')}:
        raise ValueError('REPLAY_CODE_INVENTORY_CHANGED')
    for name,expected in code_hashes.items():
        if bindings.get(str(code/name))!=expected:raise ValueError('REPLAY_BINDING_REQUIRED:code:'+name)
    for key in ('runtime_root','base_path','parent'):
        prefix=str(Path(cfg[key]))+'/'
        loaded={p:h for p,h in cfg['files_sha256'].items() if p.startswith(prefix)}
        if not loaded or any(bindings.get(p)!=h for p,h in loaded.items()):
            raise ValueError('REPLAY_BINDING_REQUIRED:'+key)
    batch=json.loads(Path(manifest['batch_path']).read_text())
    requests=batch['requests'];prompts=batch['prompt_token_ids']
    if (batch.get('event')!='gpu-requested' or not requests or len(requests)!=len(prompts)
            or len({r['request_id'] for r in requests})!=len(requests)
            or len({r['behavior_version'] for r in requests})!=1):
        raise ValueError('REPLAY_REQUEST_BINDING')
    if any(r['behavior_version'].rsplit(':',1)[-1]!=cfg['parent_sha256'] for r in requests):
        raise ValueError('REPLAY_BEHAVIOR_ACTOR_MISMATCH')
    if (type(batch['room']) is not int or batch['room']<1 or not all(prompts)
            or max(map(len,prompts))+batch['room']>cfg['max_context']):
        raise ValueError('REPLAY_CONTEXT_BINDING')
    return cfg,batch


def replay_groups(manifest,batch):
    size=len(batch['requests'])
    if not manifest.get('capacity_partitioned',False):return [list(range(size))]
    from mechet.route_generation_capacity import generation_batches,capacity_kwargs
    # Retain the original padded width as well as the original unpadded tokens:
    # the controlled difference in this reproduction is batch partitioning only.
    width=max(map(len,batch['prompt_token_ids']))
    return generation_batches([width]*size,max_batch_size=size,
        **capacity_kwargs(manifest.get('generation_capacity',{})))


def report_failure(error,writer,event,**values):
    """A storage failure must never replace the original GPU/numeric exception."""
    try:return writer(event,**values)
    except Exception as write_error:
        error.add_note('Failed to persist replay failure: '+str(write_error))
        traceback.print_exception(error)
        raise error from None


def run(manifest_path):
    manifest=json.loads(Path(manifest_path).read_text())
    output=Path(manifest['output_dir']).resolve()
    if not output.is_relative_to('/aaa/fionafyang/buddy1'):
        raise ValueError('REPLAY_SHARED_STORAGE_REQUIRED')
    if Path(__file__).resolve().parents[1]!=Path(manifest['code_root']).resolve():
        raise ValueError('REPLAY_CODE_ORIGIN_MISMATCH')
    output.mkdir(parents=True,exist_ok=True)
    # A diagnostic is run exactly once, even if the platform retries its process.
    try:
        with (output/'attempt_started.json').open('x') as f:
            json.dump(dict(pid=os.getpid(),started_unix=time.time()),f)
    except FileExistsError:
        print('DIAGNOSTIC_ALREADY_ATTEMPTED_NO_AUTOMATIC_REPLAY',flush=True)
        return
    report=dict(scope=manifest['scope'],optimizer_updates=0,not_training_or_evaluation=True,
                manifest_sha256=digest(manifest_path),started_unix=time.time())
    def save(event,**values):
        report.update(values,event=event,updated_unix=time.time())
        path=output/'report.json';temporary=output/'report.json.writing'
        temporary.write_text(json.dumps(report,indent=2)+'\n');os.replace(temporary,path)
        print(json.dumps(dict(event=event,**values)),flush=True)
    save('diagnostic-input-verification')
    primary_error=None
    try:
        cfg,batch=verify_replay_files(manifest)
        from mechet.route_runtime_efficiency import configure_profile,require_kernel_unit
        configure_profile(cfg,Path(cfg['code_root']))
        require_kernel_unit(cfg,digest(manifest['source_contract']))
        save('diagnostic-runtime-import',requests=len(batch['requests']),
             max_prompt=max(map(len,batch['prompt_token_ids'])),completion_room=batch['room'])
        from mechet.route_transformers_import import import_transformers_indexed
        import_transformers_indexed(cfg)
        import torch
        import triton
        import numpy as np
        from peft import PeftModel
        from transformers import AutoTokenizer,GenerationConfig,LogitsProcessorList
        from mechet.qwen35_protocol import load_language_model,validate_runtime_versions,OFFICIAL_REVISION
        from mechet.external_route_actor import verify_stage2_actor
        from mechet.route_policy_sampling import PrivateSampling,TokenLogprobs
        from mechet.route_sampling_diagnostics import InvalidPolicyDistribution
        validate_runtime_versions(torch_version=torch.__version__,cuda_version=torch.version.cuda,
                                  triton_version=triton.__version__)
        verify_stage2_actor(cfg['parent'])
        if not torch.cuda.is_available() or 'H20' not in torch.cuda.get_device_name(0):
            raise ValueError('REPLAY_REAL_H20_REQUIRED')
        torch.cuda.set_device(0);torch.set_num_threads(cfg['cpu_threads_per_rank'])
        tokenizer=AutoTokenizer.from_pretrained(cfg['base_path'],revision=OFFICIAL_REVISION,
                                                local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        save('diagnostic-model-loading',gpu=torch.cuda.get_device_name(0),actor_sha256=cfg['parent_sha256'])
        base,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        actor=PeftModel.from_pretrained(base,cfg['parent'],is_trainable=True).to(0).eval()
        # Preserve the original learner's resident actor/reference model layout.
        ref_base,_=load_language_model(cfg['base_path'],dtype=torch.bfloat16)
        reference=PeftModel.from_pretrained(ref_base,cfg['parent'],is_trainable=False).to(0).eval()
        for model in (actor,reference):
            for module in model.modules():
                if isinstance(module,torch.nn.Dropout):module.p=0.
        if manifest.get('capacity_partitioned'):
            from mechet.route_generation_capacity import validate_model_capacity
            validate_model_capacity(actor,manifest.get('generation_capacity',{}))
        torch.manual_seed(cfg['seed']+manifest['original_rank'])
        random.seed(cfg['seed']+manifest['original_rank']);np.random.seed(cfg['seed']+manifest['original_rank'])
        prompts=batch['prompt_token_ids'];width=max(map(len,prompts));size=len(prompts)
        ids=torch.full((size,width),tokenizer.pad_token_id,dtype=torch.long,device='cuda')
        mask=torch.zeros_like(ids)
        for i,prompt in enumerate(prompts):
            ids[i,-len(prompt):]=torch.tensor(prompt,dtype=torch.long,device='cuda')
            mask[i,-len(prompt):]=1
        generation=GenerationConfig(do_sample=True,top_k=0,top_p=1.,temperature=1.,
            repetition_penalty=1.,num_beams=1,renormalize_logits=False,
            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,use_cache=True)
        torch.cuda.reset_peak_memory_stats();began=time.monotonic()
        groups=replay_groups(manifest,batch)
        save('diagnostic-original-batch-generate',prompt_lengths=list(map(len,prompts)),
             resident_allocated_bytes=torch.cuda.memory_allocated(),physical_batch_sizes=list(map(len,groups)))
        returned=ended=maximum_steps=0
        try:
            for group_index,indices in enumerate(groups):
                capture=TokenLogprobs(tokenizer.eos_token_id)
                def failure(event):
                    event=dict(event,global_invalid_rows=[indices[i] for i in event['invalid_rows']])
                    (output/'first_bad_distribution.json').write_text(json.dumps(event,indent=2)+'\n')
                    save('diagnostic-first-bad-distribution',diagnostics=event)
                private=PrivateSampling([batch['requests'][i]['request_id'] for i in indices],
                    cfg['seed'],'cuda',finished=lambda:capture.done,on_failure=failure,prompt_width=width)
                selected_ids=ids if len(indices)==size else ids[indices]
                selected_mask=mask if len(indices)==size else mask[indices]
                with torch.inference_mode():
                    sequences=actor.generate(input_ids=selected_ids,attention_mask=selected_mask,
                        generation_config=generation,max_new_tokens=batch['room'],
                        logits_processor=LogitsProcessorList([capture,private]))
                response=sequences[:,width:]
                returned+=len(indices);ended+=int((response==tokenizer.eos_token_id).any(-1).sum())
                maximum_steps=max(maximum_steps,response.shape[1])
                save('diagnostic-microbatch-complete',completed_physical_batches=group_index+1,
                     returned_sequences=returned,eos_completed_sequences=ended)
                del sequences,response,selected_ids,selected_mask,private,capture
            outcome=('CAPACITY_PARTITIONED_REPLAY_FINITE' if manifest.get('capacity_partitioned')
                     else 'NOT_REPRODUCED')
            save('diagnostic-complete',outcome=outcome,returned_sequences=returned,
                 eos_completed_sequences=ended,generated_steps=maximum_steps)
        except InvalidPolicyDistribution as error:
            primary_error=error
            report_failure(error,save,'diagnostic-complete',outcome='REPRODUCED_INVALID_DISTRIBUTION',
                 diagnostics=dict(error.diagnostics,global_invalid_rows=[indices[i]
                     for i in error.diagnostics['invalid_rows']]),exception=str(error))
        except torch.OutOfMemoryError as error:
            primary_error=error
            report_failure(error,save,'diagnostic-complete',outcome='REPRODUCED_OOM',exception=str(error),
                 traceback=traceback.format_exc())
        report.update(elapsed_generate_seconds=time.monotonic()-began,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      final_allocated_bytes=torch.cuda.memory_allocated())
        if primary_error is not None:
            report_failure(primary_error,save,'diagnostic-finished',outcome=report['outcome'])
        else:save('diagnostic-finished',outcome=report['outcome'])
    except Exception as error:
        original=primary_error if primary_error is not None else error
        if original is not error:original.add_note('Secondary cleanup error: '+str(error))
        report_failure(original,save,'diagnostic-infrastructure-failure',outcome='REPLAY_DID_NOT_COMPLETE',
             exception_type=type(original).__name__,exception=str(original),
             traceback=''.join(traceback.format_exception(original)))
        raise original


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
