from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace


def test_policy_backward_warmup_compiles_backward_without_changing_training_state():
    import torch
    from mechet.route_training_memory import warm_policy_backward

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(vocab_size=19)
            self.emb = torch.nn.Embedding(19, 5)
            self.head = torch.nn.Linear(5, 19)
            self.enabled = False

        @property
        def is_gradient_checkpointing(self):
            return self.enabled

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs):
            assert gradient_checkpointing_kwargs == {'use_reentrant': False}
            self.enabled = True

        def forward(self, input_ids, attention_mask, position_ids, logits_to_keep, use_cache):
            assert not use_cache
            hidden = self.emb(input_ids) * attention_mask[..., None]
            return SimpleNamespace(logits=self.head(hidden[:, logits_to_keep]))

    torch.manual_seed(29)
    actor = Tiny().eval()
    before = deepcopy(actor.state_dict())
    rng = torch.get_rng_state().clone()
    stats = warm_policy_backward(actor, dict(
        training_gradient_checkpointing=True,
        policy_backward_warmup_tokens=7,
    ))

    assert stats['tokens'] == 7
    assert stats['optimizer_updates'] == 0
    assert stats['backward_completed'] is True
    assert actor.training is False
    assert actor.enabled is True
    assert all(parameter.grad is None for parameter in actor.parameters())
    assert all(torch.equal(before[name], value) for name, value in actor.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())


def test_pr116_streaming_launch_prewarms_backward_before_collection_and_isolates_cache():
    root=Path(__file__).resolve().parents[1]
    trainer=(root/'scripts/train_external_route_rl.py').read_text()
    warm=trainer.index('warm_policy_backward(actor,cfg)')
    collection=trainer.index('for index in range(start,len(schedule)):')
    assert warm < collection

    prepare=(root/'scripts/prepare_pr116_streaming_continuation.py').read_text()
    assert 'policy_backward_warmup=True' in prepare
    assert 'policy_backward_warmup_tokens=16' in prepare

    bootstrap=(root/'scripts/taiji_external_route_bootstrap.sh').read_text()
    assert 'runtime_cache/triton' in bootstrap
    assert 'runtime_cache/torchinductor' in bootstrap


def test_fused_gated_norm_forward_and_backward_use_pinned_configs_and_rank_local_compiler_cache(tmp_path,monkeypatch):
    import json
    from mechet.route_runtime_efficiency import (POLICY_BACKWARD_CONFIG,
        POLICY_FORWARD_CONFIG,isolate_rank_compiler_cache)

    expected={
        POLICY_FORWARD_CONFIG:'layer_norm_gated_fwd_kernel',
        POLICY_BACKWARD_CONFIG:'layer_norm_gated_bwd_kernel',
    }
    for name,kernel in expected.items():
        value=json.loads((Path(__file__).resolve().parents[1]/name).read_text())
        assert value['kernel_name']==kernel
        assert value['default_config']==dict(kwargs={'BT':64},num_warps=4,num_stages=2)

    for key in ('TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH'):
        monkeypatch.setenv(key,str(tmp_path/key.lower()))
    paths=isolate_rank_compiler_cache(3)
    assert all(Path(value).name=='rank03' and Path(value).is_dir() for value in paths.values())

    runtime=(Path(__file__).resolve().parents[1]/'src/mechet/route_runtime_efficiency.py').read_text()
    assert 'configure_fla_cache_autotune()' in runtime
    assert "install_fla_no_search_fallback(importlib.import_module('fla.ops.utils.cache'))" in runtime
    trainer=(Path(__file__).resolve().parents[1]/'scripts/train_external_route_rl.py').read_text()
    assert 'verify_policy_backward_autotuner(cfg,require_cache=True)' in trainer

    prepare=(Path(__file__).resolve().parents[1]/'scripts/prepare_pr116_streaming_continuation.py').read_text()
    assert 'policy_kernel_config_sha256={name:frozen[name] for name in' in prepare
    assert '(POLICY_FORWARD_CONFIG,POLICY_BACKWARD_CONFIG)' in prepare
    assert 'list(POLICY_KERNEL_CONFIGS.values())' in prepare


def test_policy_autotuner_verification_unwraps_outer_triton_heuristics():
    from mechet.route_runtime_efficiency import unwrap_autotuner
    class Cached:pass
    class Wrapper:
        def __init__(self,fn):self.fn=fn
    expected=Cached()
    assert unwrap_autotuner(Wrapper(Wrapper(expected)),Cached) is expected


def test_policy_runtime_installs_a_deterministic_no_search_fallback():
    from types import SimpleNamespace
    from mechet.route_runtime_efficiency import install_fla_no_search_fallback

    class Config:
        def __init__(self,num_warps,num_stages):
            self.num_warps=num_warps;self.num_stages=num_stages
    class Cached:
        def __init__(self):
            self.cache={}
            self.configs=[Config(2,2),Config(4,3),Config(4,2),Config(8,2)]
        def maybe_load_cached_config(self,key):
            pass
    module=SimpleNamespace(CachedAutotuner=Cached)
    install_fla_no_search_fallback(module)
    value=Cached();key=SimpleNamespace(autotune_key=('shape',))
    value.maybe_load_cached_config(key)
    assert value.cache[key.autotune_key] is value.configs[2]
    assert Cached._mechet_runtime_autotune_search_forbidden is True


def test_policy_backward_warmup_is_a_supported_startup_profile_phase():
    from mechet.route_phase_profile import RoutePhaseProfile
    profiler=RoutePhaseProfile(0,'a'*64)
    with profiler.measure('startup.policy_backward_warmup'):
        pass
    assert profiler._phases['startup.policy_backward_warmup']['count']==1
