"""Complete saved64 HF precision software gate; no chemistry or policy update."""
import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace


SCOPE = 'full_saved64_hf_precision_software_v1'
ACTOR_SHA = '2c98a9bff3afeaffbf2ee2733885cccc68e936f9310fd9f46ba4ee2211e5f453'
LONG_LENGTHS = [28889, 30646, 32614, 32714]


def validate_manifest(manifest):
    if manifest.get('scope') != SCOPE:
        raise ValueError('HF_PRECISION_REPLAY_SCOPE')
    for key, expected in (('logprob_max_abs_tolerance', .25), ('gradient_relative_tolerance', .02)):
        value = manifest.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value != expected:
            raise ValueError('STRICT_REPLAY_TOLERANCE_REQUIRED:' + key)
    if (manifest.get('candidate_policy_precision') != 'bf16_autocast'
            or manifest.get('candidate_allow_tf32') is not True):
        raise ValueError('EXPLICIT_BF16_TF32_CANDIDATE_REQUIRED')
    bindings = manifest.get('files_sha256')
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError('REPLAY_FILE_BINDING_REQUIRED')
    for key in ('learner_contract', 'original_requests', 'training_inputs'):
        if manifest.get(key) not in bindings:
            raise ValueError('REPLAY_FILE_BINDING_REQUIRED:' + key)
    for key in ('learner_code_root', 'output_dir'):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError('REPLAY_PATH_REQUIRED:' + key)


def _tokens(value):
    return isinstance(value, list) and bool(value) and all(type(v) is int and v >= 0 for v in value)


def validate_learner_bindings(learner_cfg, manifest):
    for path, digest in learner_cfg.get('files_sha256', {}).items():
        if manifest['files_sha256'].get(path) != digest:
            raise ValueError('LEARNER_FILE_BINDING_REQUIRED:' + path)


def _valid_receipt(row):
    ids, logps = row.get('generated_token_ids'), row.get('behavior_logprobs')
    return (_tokens(row.get('prompt_token_ids')) and _tokens(ids)
            and isinstance(logps, list) and len(ids) == len(logps)
            and all(type(v) in (float, int) and math.isfinite(v) and v <= 0 for v in logps)
            and not row.get('resource_error'))


def validate_dispatch_outputs(data, outputs):
    if not isinstance(outputs, list) or len(outputs) != 64:
        raise ValueError('FULL64_COMPLETED_OUTPUTS_REQUIRED')
    for request, prompt, value in zip(data['requests'], data['prompt_token_ids'], outputs):
        if (not isinstance(value, dict) or value.get('request_id') != request['request_id']
                or value.get('behavior_version') != request['behavior_version']
                or value.get('prompt_token_ids') != prompt or not _valid_receipt(value)):
            raise ValueError('ORIGINAL_DISPATCH_RECEIPT_MISMATCH:' + request['request_id'])


def validate_saved_inputs(data, training):
    requests, prompts = data.get('requests'), data.get('prompt_token_ids')
    if (data.get('scope') != 'software_runtime_replay_original_inputs_no_chemistry_evaluation'
            or not isinstance(requests, list) or len(requests) != 64
            or not isinstance(prompts, list) or len(prompts) != 64
            or not all(_tokens(p) for p in prompts)):
        raise ValueError('ORIGINAL_FULL64_DISPATCH_REQUIRED')
    if (len({r['request_id'] for r in requests}) != 64
            or len({r['behavior_version'] for r in requests}) != 1
            or not requests[0]['behavior_version']
            or any(not r.get('messages') or type(r.get('remaining_tokens')) is not int
                   or r['remaining_tokens'] <= 0 for r in requests)):
        raise ValueError('ORIGINAL_REQUEST_ID_VERSION_BUDGET_REQUIRED')
    validate_dispatch_outputs(data, data.get('original_receipts'))
    entries = training.get('entries')
    sources = training.get('source_files_sha256')
    if (training.get('scope') != 'original_optimizer_tensor_path_only_no_policy_update'
            or not isinstance(entries, list) or len(entries) != 8
            or not isinstance(sources, dict) or not sources
            or type(training.get('global_policy_groups')) is not int
            or training['global_policy_groups'] <= 0):
        raise ValueError('ORIGINAL_EIGHT_TRAINING_ROWS_REQUIRED')
    groups = {}
    for row in entries:
        if (not _valid_receipt(row) or row.get('source') not in sources
                or row.get('candidates') != 4 or type(row.get('candidates')) is not int
                or type(row.get('multiplicity')) is not int or row['multiplicity'] <= 0
                or type(row.get('advantage')) not in (int, float)
                or not math.isfinite(row['advantage'])):
            raise ValueError('ORIGINAL_TRAINING_TENSOR_ROW_REQUIRED:' + str(row.get('request_id')))
        parts = row['request_id'].rsplit('/', 3)
        if len(parts) != 4:
            raise ValueError('ORIGINAL_TRAINING_REQUEST_ID_REQUIRED')
        groups.setdefault(parts[0], []).append((parts[1], row['advantage']))
    if len({r['request_id'] for r in entries}) != 8:
        raise ValueError('ORIGINAL_EIGHT_DISTINCT_TRAINING_ROWS_REQUIRED')
    lengths = sorted(len(r['prompt_token_ids']) + len(r['generated_token_ids']) for r in entries)
    if lengths[-4:] != LONG_LENGTHS:
        raise ValueError('ORIGINAL_FOUR_LONG_32K_INPUTS_REQUIRED')
    signal = [g for g in groups.values() if len(g) == 4 and {c for c, _ in g} == {'0', '1', '2', '3'}
              and len({adv for _, adv in g}) > 1 and any(adv != 0 for _, adv in g)]
    if not signal:
        raise ValueError('ACTUAL_NONCONSTANT_G4_POLICY_SIGNAL_REQUIRED')
    return dict(requests=64, training_rows=8, long_input_lengths=LONG_LENGTHS,
                nonconstant_g4_groups=len(signal), global_policy_groups=training['global_policy_groups'])


class Evidence:
    """Persist the cumulative verdict on every stage, including later failures."""
    def __init__(self, root, report):
        self.root = Path(root)
        self.report = dict(report, status='RUNNING', failed_gates=[], failures=[],
                           physical_batch_matrix=[], optimizer_updates=0, chemistry_executions=0)
        self.stage = 'initializing'

    def save(self):
        from mechet.route_training_contract import atomic_json
        self.report['updated_unix'] = time.time()
        atomic_json(self.root/'report.json', self.report)
        atomic_json(self.root/'progress.json', dict(self.report, event=self.stage))

    def event(self, name, **values):
        self.stage = name
        self.report.update(values)
        self.save()
        print(json.dumps(dict(event=name, updated_unix=self.report['updated_unix'], **values)), flush=True)

    def fail(self, gate, **values):
        if gate not in self.report['failed_gates']:
            self.report['failed_gates'].append(gate)
        self.report['failures'].append(dict(gate=gate, stage=self.stage, **values))
        self.report['status'] = 'FAIL'
        self.save()


def finish_report(report):
    eligible = [v for v in report['physical_batch_matrix'] if v['eligible']]
    if not eligible and 'NO_VERIFIED_HF_LEARNER_BATCH' not in report['failed_gates']:
        report['failed_gates'].append('NO_VERIFIED_HF_LEARNER_BATCH')
    if eligible:
        selected = min(eligible, key=lambda v: v['seconds'])
        report['selected_loss_batch_size'] = selected['loss_batch_size']
        report['selected_memory_case'] = selected
        report['candidate_selected_loss_seconds'] = selected['seconds']
    legacy, candidate = report['legacy_wall_seconds'], report['candidate_wall_seconds']
    valid = all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (legacy, candidate))
    ratio = legacy/candidate if valid else None
    if ratio is not None and not math.isfinite(ratio): ratio = None
    report['observed_dispatch_wall_ratio'] = ratio
    if ratio is None and 'INVALID_DISPATCH_TIMING' not in report['failed_gates']:
        report['failed_gates'].append('INVALID_DISPATCH_TIMING')
    loss_seconds = (report.get('legacy_loss_b1_seconds'), report.get('candidate_selected_loss_seconds'))
    valid_loss = all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in loss_seconds)
    workload_ratio = None
    if valid and valid_loss:
        legacy_work = legacy + loss_seconds[0]
        candidate_work = candidate + loss_seconds[1]
        if math.isfinite(legacy_work) and math.isfinite(candidate_work):
            workload_ratio = legacy_work/candidate_work
            if not math.isfinite(workload_ratio): workload_ratio = None
            report['legacy_saved_workload_seconds'] = legacy_work
            report['candidate_saved_workload_seconds'] = candidate_work
    report['observed_saved_workload_wall_ratio'] = workload_ratio
    if workload_ratio is None and 'INVALID_SAVED_WORKLOAD_TIMING' not in report['failed_gates']:
        report['failed_gates'].append('INVALID_SAVED_WORKLOAD_TIMING')
    report['status'] = 'FAIL' if report['failed_gates'] else ('PASS' if workload_ratio > 1 else 'NO_GAIN')
    return report


def source_master_names(tensors):
    import torch
    if len(tensors) != 372:
        raise ValueError('EXACT_372_FP32_SOURCE_MASTERS_REQUIRED')
    names, modules = {}, set()
    for name, tensor in tensors.items():
        if (not name.startswith('base_model.model.model.layers.')
                or not name.endswith(('.lora_A.weight', '.lora_B.weight'))):
            raise ValueError('UNEXPECTED_ADAPTER_MASTER_NAME:' + name)
        if tensor.dtype != torch.float32:
            raise ValueError('SOURCE_ADAPTER_MASTER_NOT_FP32:' + name)
        mapped = name.replace('.lora_A.weight', '.lora_A.default.weight').replace(
            '.lora_B.weight', '.lora_B.default.weight')
        names[name] = mapped
        modules.add(name.rsplit('.lora_', 1)[0])
    if len(modules) != 186:
        raise ValueError('EXACT_186_ADAPTER_MODULES_REQUIRED')
    return names


def audit_adapter_masters(actor, reference, source_path):
    import torch
    from safetensors.torch import load_file
    from mechet.route_vllm_adapter import sha256
    if sha256(source_path) != ACTOR_SHA:
        raise ValueError('HISTORY89442_ADAPTER_SOURCE_CHANGED')
    tensors = load_file(str(source_path), device='cpu')
    mapping = source_master_names(tensors)
    audit = {}
    for label, model, trainable in (('actor', actor, True), ('reference', reference, False)):
        parameters = dict(model.named_parameters())
        if {n for n in parameters if '.lora_' in n} != set(mapping.values()):
            unexpected = sorted({n for n in parameters if '.lora_' in n} ^ set(mapping.values()))
            raise ValueError('UNEXPECTED_GPU_ADAPTER_MASTER_MAPPING:' + label + ':' + repr(unexpected))
        for name, mapped in mapping.items():
            actual, source = parameters[mapped], tensors[name]
            if (actual.device.type != 'cuda' or actual.dtype != torch.float32
                    or actual.shape != source.shape or actual.requires_grad is not trainable
                    or not torch.equal(actual.detach().cpu(), source)):
                raise ValueError('EXACT_FP32_CUDA_ADAPTER_MASTER_REQUIRED:' + label + ':' + mapped)
        if {n for n, p in parameters.items() if p.requires_grad} != (set(mapping.values()) if trainable else set()):
            raise ValueError('ADAPTER_ONLY_TRAINABILITY_REQUIRED:' + label)
        audit[label] = dict(tensor_count=372, module_count=186, device='cuda', dtype='torch.float32',
                            requires_grad=trainable, exact_source_equality=True, source_sha256=ACTOR_SHA)
    return audit


def _memory_matrix(actor, reference, tokenizer, cfg, training, evidence, *, sizes=(1, 2, 4),
                   matrix_key='physical_batch_matrix'):
    import torch
    import pynvml
    from mechet.route_device_monitor import DeviceMemoryPeak
    from mechet.route_policy_objective import action_loss
    from mechet.route_training_batches import training_batches
    from mechet.route_training_contract import atomic_json
    from mechet.route_training_memory import checkpointed_policy_forward
    from scripts.pr96_earho_contract import token_logps_batch
    precision = cfg['policy_precision']
    matrix = evidence.report.setdefault(matrix_key, [])
    handle = torch.cuda._get_pynvml_handler(0)

    def query():
        value = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return value.used, value.free, value.total

    compact = OrderedDict()
    for row in training['entries']:
        key = (tuple(row['prompt_token_ids']), tuple(row['generated_token_ids']),
               tuple(row['behavior_logprobs']), row['advantage'], row['candidates'])
        compact[key] = compact.get(key, 0) + row['multiplicity']
    physical = list(compact.items())
    trainable = [p for p in actor.parameters() if p.requires_grad]

    def backward(size):
        actor.zero_grad(set_to_none=True)
        sizes = []
        with checkpointed_policy_forward(actor, cfg):
            for batch in training_batches(physical, size, 131072):
                pairs = [(list(key[0]), list(key[1])) for key, _ in batch]
                with torch.no_grad():
                    refs = token_logps_batch(reference, pairs, tokenizer.pad_token_id, precision=precision)
                values = token_logps_batch(actor, pairs, tokenizer.pad_token_id, precision=precision)
                loss = None
                for new, ref, (key, multiplicity) in zip(values, refs, batch):
                    _, _, old, advantage, k = key
                    behavior = torch.tensor(old, device=new.device, dtype=new.dtype)
                    part = action_loss(new, behavior, ref, advantage, clip=cfg['clip_epsilon'],
                                       beta=cfg['kl_beta'], normalizer=cfg['loss_token_normalizer'] *
                                       training['global_policy_groups'] * k)['total'] * multiplicity
                    loss = part if loss is None else loss + part
                if loss is None or not torch.isfinite(loss):
                    raise ValueError('NONFINITE_REAL_OBJECTIVE_PROBE')
                loss.backward()
                sizes.append(len(batch))
        gradients = [p.grad for p in trainable]
        if not gradients or any(g is None or g.dtype != torch.float32 or not torch.isfinite(g).all()
                                for g in gradients):
            raise ValueError('NONFINITE_OR_NON_FP32_MASTER_GRADIENT')
        flat = torch.cat([g.detach().reshape(-1) for g in gradients]).cpu()
        if float(flat.norm()) <= 0:
            raise ValueError('NONZERO_REAL_POLICY_GRADIENT_REQUIRED')
        return flat, sizes

    baseline = None
    for size in sizes:
        evidence.event('hf-memory-gradient-batch', current_batch_size=size, current_precision=precision)
        case = dict(loss_batch_size=size, policy_precision=precision, eligible=False)
        try:
            torch.cuda.reset_peak_memory_stats()
            with DeviceMemoryPeak(query) as peak:
                warm, _ = backward(size)
                del warm
                torch.cuda.synchronize()
                began = time.monotonic()
                flat, sizes = backward(size)
                torch.cuda.synchronize()
                seconds = time.monotonic() - began
            if baseline is None: baseline = flat.clone()
            relative = float((flat-baseline).norm()/baseline.norm().clamp_min(1e-12))
            free, total = torch.cuda.mem_get_info()
            case.update(batch_sizes=sizes, seconds=seconds, gradient_relative_difference=relative,
                        gradient_dtype='torch.float32', finite_nonzero_gradients=True,
                        learner_peak_allocated=torch.cuda.max_memory_allocated(),
                        learner_peak_reserved=torch.cuda.max_memory_reserved(), device_free_after_bytes=free,
                        cuda_device_total_bytes=total, nvml_device_total_bytes=peak.total,
                        sampled_device_peak_used_bytes=peak.max_used, sampled_device_min_free_bytes=peak.min_free,
                        device_memory_samples=peak.samples, device_poll_interval_seconds=peak.interval,
                        eligible=math.isfinite(relative) and relative <= .02 and seconds > 0
                                 and math.isfinite(seconds) and peak.min_free > .15*peak.total)
            del flat
        except torch.OutOfMemoryError as exc:
            case.update(error='CUDA_OOM', error_detail=str(exc))
            if size == 1: raise
            actor.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        except Exception as exc:
            case.update(error=type(exc).__name__ + ':' + str(exc))
            raise
        finally:
            actor.zero_grad(set_to_none=True)
            matrix.append(case)
            atomic_json(evidence.root/(matrix_key+'.json'), dict(
                cases=matrix, failed_gates=evidence.report['failed_gates'],
                current_batch_size=size, inference_backend='hf', policy_precision=precision))
            evidence.save()


def run(manifest_path):
    from mechet.route_training_contract import atomic_json
    from mechet.route_vllm_adapter import sha256, verify_hashes
    manifest = json.loads(Path(manifest_path).read_text())
    root = Path(manifest['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if (root/'attempt_started.json').exists():
        raise ValueError('HF_PRECISION_REPLAY_ALREADY_ATTEMPTED')
    digest = sha256(manifest_path)
    atomic_json(root/'attempt_started.json', dict(manifest_sha256=digest, started_unix=time.time()))
    evidence = Evidence(root, dict(scope=manifest.get('scope'), manifest_sha256=digest,
                                  actor_sha256=ACTOR_SHA, inference_backend='hf',
                                  policy_precision='bf16_autocast', requests_per_backend=64,
                                  logprob_max_abs_tolerance=.25, gradient_relative_tolerance=.02,
                                  interpretation='HF backend software gate; no native vLLM co-residency or whole-training acceleration claim'))
    try:
        evidence.event('validating-manifest')
        validate_manifest(manifest)
        verify_hashes(manifest['files_sha256'])
        learner_cfg = json.loads(Path(manifest['learner_contract']).read_text())
        validate_learner_bindings(learner_cfg, manifest)
        if learner_cfg.get('parent_sha256') != ACTOR_SHA:
            raise ValueError('CORRECT_HISTORY89442_PARENT_REQUIRED')
        data = json.loads(Path(manifest['original_requests']).read_text())
        training = json.loads(Path(manifest['training_inputs']).read_text())
        summary = validate_saved_inputs(data, training)
        verify_hashes(training['source_files_sha256'])
        if 'source' in data:
            verify_hashes({data['source']: data['source_sha256']})
        evidence.event('saved-inputs-verified', input_audit=summary)
        cfg = dict(learner_cfg)
        cfg.pop('vllm_runtime', None)
        cfg.update(inference_backend='hf', policy_precision='bf16_autocast', policy_allow_tf32=True,
                   output_dir=str(root), _sha=digest, _rollout_adapter_path=cfg['parent'])
        from mechet.route_runtime_efficiency import configure_profile, require_kernel_unit
        configure_profile(learner_cfg, Path(manifest['learner_code_root']))
        require_kernel_unit(learner_cfg, sha256(manifest['learner_contract']))
        from mechet.route_transformers_import import import_transformers_indexed
        import_transformers_indexed(cfg)
        import torch
        import peft
        import transformers
        from peft import PeftModel
        from transformers import AutoTokenizer
        from mechet.qwen35_protocol import load_language_model, OFFICIAL_REVISION
        from mechet.external_route_actor import verify_actor_binding
        from mechet.external_route_io import BatchedNativeRouteSampler, ReceiptBatch
        from mechet.route_precision import configure_precision
        from mechet.route_probability_audit import compare_receipt
        from scripts.pr96_earho_contract import token_logps_batch
        if (torch.__version__.split('+')[0] != '2.6.0' or torch.version.cuda != '11.8'
                or transformers.__version__ != '5.5.0' or peft.__version__ != '0.18.1'):
            raise ValueError('PINNED_HF_LEARNER_RUNTIME_REQUIRED')
        verify_actor_binding(cfg)
        torch.cuda.set_device(0)
        torch.set_num_threads(cfg['cpu_threads_per_rank'])
        if 'H20' not in torch.cuda.get_device_name(0):
            raise ValueError('ACTUAL_H20_REQUIRED')
        precision_metadata = configure_precision(cfg)
        evidence.event('loading-learner-reference', **precision_metadata)
        tokenizer = AutoTokenizer.from_pretrained(cfg['base_path'], revision=OFFICIAL_REVISION, local_files_only=True)
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
        actor, _ = load_language_model(cfg['base_path'], dtype=torch.bfloat16)
        actor = PeftModel.from_pretrained(actor, cfg['parent'], is_trainable=True).cuda().eval()
        reference, _ = load_language_model(cfg['base_path'], dtype=torch.bfloat16)
        reference = PeftModel.from_pretrained(reference, cfg['parent'], is_trainable=False).cuda().eval()
        for p in reference.parameters(): p.requires_grad_(False)
        for model in (actor, reference):
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout): module.p = 0.
        cfg['pad_token_id'] = tokenizer.pad_token_id
        source_path = Path(cfg['parent'])/'adapter_model.safetensors'
        evidence.event('fp32-gpu-masters-verified-before', gpu_master_audit_before=
                       audit_adapter_masters(actor, reference, source_path))
        requests = [SimpleNamespace(**r) for r in data['requests']]
        writer = ReceiptBatch(root/'hf_executions.jsonl')
        timed_outputs = {}
        for label, mode, tf32 in (('legacy', 'legacy_fp32_lora', False), ('candidate', 'bf16_autocast', True)):
            mode_cfg = dict(cfg, policy_precision=mode, policy_allow_tf32=tf32)
            metadata = configure_precision(mode_cfg)
            evidence.report[label + '_precision_metadata'] = metadata
            for phase in ('warm', 'timed'):
                evidence.event('hf-' + label + '-' + phase)
                sampler = BatchedNativeRouteSampler(actor, tokenizer, mode_cfg,
                                                    root/(label + '_' + phase + '_generation.jsonl'), writer)
                torch.cuda.synchronize()
                began = time.monotonic()
                outputs = sampler.generate(requests)
                torch.cuda.synchronize()
                seconds = time.monotonic() - began
                atomic_json(root/(label + '_' + phase + '_outputs.json'), outputs)
                validate_dispatch_outputs(data, outputs)
                evidence.report[label + ('_warm_seconds' if phase == 'warm' else '_wall_seconds')] = seconds
                evidence.report[label + '_' + phase + '_completed_requests'] = len(outputs)
                if phase == 'timed': timed_outputs[label] = outputs
                evidence.save()
        configure_precision(cfg)
        evidence.event('candidate-sampled-teacherforced-probability')
        comparisons = []
        differences = []
        for receipt in timed_outputs['candidate']:
            with torch.no_grad():
                expected = token_logps_batch(actor, [(receipt['prompt_token_ids'], receipt['generated_token_ids'])],
                                            tokenizer.pad_token_id, precision='bf16_autocast')[0]
            comparison = compare_receipt(receipt, expected.tolist(), .25)
            comparisons.append(comparison)
            differences.extend(p['abs_difference'] for p in comparison['positions'])
            atomic_json(root/'probability_diagnostics.json', dict(
                candidate_sampled_vs_teacherforced=comparisons, primary_tolerance=.25,
                first_result_retained=True, completed_requests=len(comparisons)))
            if not comparison['within_tolerance']:
                evidence.fail('HF_SAMPLED_TEACHERFORCED_PARITY', request_id=receipt['request_id'],
                              max_abs_difference=comparison['max_abs_difference'])
        ordered = sorted(differences)
        evidence.report.update(logprob_max_abs_difference=max(differences),
                               logprob_mean_abs_difference=sum(differences)/len(differences),
                               logprob_p95_abs_difference=ordered[int(.95*(len(ordered)-1))])
        evidence.event('complete-original-assistant-functional-probe')
        original = data['original_receipts'][0]
        pair = [(original['prompt_token_ids'], original['generated_token_ids'])]
        with torch.no_grad():
            adapted = token_logps_batch(actor, pair, tokenizer.pad_token_id, precision='bf16_autocast')[0]
            with actor.disable_adapter():
                base = token_logps_batch(actor, pair, tokenizer.pad_token_id, precision='bf16_autocast')[0]
        finite = bool(torch.isfinite(base).all() and torch.isfinite(adapted).all())
        if len(base) != len(original['generated_token_ids']) or len(adapted) != len(base):
            raise ValueError('FULL_ORIGINAL_CONTINUATION_PROBE_REQUIRED')
        shift = float((adapted-base).abs().max())
        atomic_json(root/'functional_probe.json', dict(probe_only=True, inference_backend='hf',
                    policy_precision='bf16_autocast', request_id=original['request_id'],
                    prompt_token_ids=original['prompt_token_ids'], continuation_token_ids=original['generated_token_ids'],
                    base=base.tolist(), adapter=adapted.tolist(), all_finite=finite, adapter_max_abs_effect=shift))
        evidence.report['functional_adapter_logprob_effect'] = shift
        if not finite or not math.isfinite(shift) or shift <= 1e-3:
            evidence.fail('HF_ADAPTER_FUNCTIONAL_EFFECT_REQUIRED', all_finite=finite, effect=shift)
        evidence.event('independent-legacy-full8-b1-backward-baseline')
        legacy_cfg = dict(cfg, policy_precision='legacy_fp32_lora', policy_allow_tf32=False)
        configure_precision(legacy_cfg)
        try:
            _memory_matrix(actor, reference, tokenizer, legacy_cfg, training, evidence, sizes=(1,),
                           matrix_key='legacy_physical_batch_matrix')
        finally:
            configure_precision(cfg)
        legacy_case = evidence.report['legacy_physical_batch_matrix'][0]
        evidence.report['legacy_loss_b1_seconds'] = legacy_case['seconds']
        if not legacy_case['eligible']:
            evidence.fail('LEGACY_B1_MEMORY_GRADIENT_GATE')
        evidence.event('independent-candidate-hf-memory-gradient-matrix')
        _memory_matrix(actor, reference, tokenizer, cfg, training, evidence)
        evidence.event('fp32-gpu-masters-verified-after', gpu_master_audit_after=
                       audit_adapter_masters(actor, reference, source_path))
        evidence.report['timing_scope'] = 'paired_saved64_plus_original8_backward_after_mode_specific_warmups'
        evidence.report['speed_gate'] = 'finite_observed_saved_workload_wall_ratio_gt_1'
        finish_report(evidence.report)
        evidence.event('hf-precision-software-check-complete', status=evidence.report['status'])
        return evidence.report
    except Exception as exc:
        evidence.report.update(error=type(exc).__name__ + ':' + str(exc), error_stage=evidence.stage)
        evidence.fail('INDEPENDENT_CHECK_ERROR', error=evidence.report['error'])
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
