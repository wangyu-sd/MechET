"""Explicit policy forward precision without changing parameter storage."""
from contextlib import nullcontext


_PRECISION_MODES = ('legacy_fp32_lora', 'bf16_autocast')


def precision_mode(cfg) -> str:
    """Validate the opt-in policy compute mode, preserving the legacy default."""
    mode = cfg.get('policy_precision', 'legacy_fp32_lora')
    if mode not in _PRECISION_MODES:
        raise ValueError('Invalid policy_precision: ' + repr(mode))
    return mode


def policy_autocast(model, precision='legacy_fp32_lora'):
    """Scope forward compute to BF16 while leaving FP32 masters untouched."""
    mode = precision_mode({'policy_precision': precision})
    if mode == 'legacy_fp32_lora':
        return nullcontext()
    import torch
    device_type = next(model.parameters()).device.type
    if device_type not in ('cpu', 'cuda'):
        raise ValueError('Unsupported policy autocast device: ' + device_type)
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16)


def configure_precision(cfg):
    """Apply explicit TF32 flags and report the effective precision settings."""
    mode = precision_mode(cfg)
    if 'policy_allow_tf32' in cfg and type(cfg['policy_allow_tf32']) is not bool:
        raise ValueError('policy_allow_tf32 must be a bool')
    import torch
    if 'policy_allow_tf32' in cfg:
        torch.backends.cuda.matmul.allow_tf32 = cfg['policy_allow_tf32']
        torch.backends.cudnn.allow_tf32 = cfg['policy_allow_tf32']
    return dict(policy_precision=mode,
                policy_allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                policy_allow_tf32_cudnn=torch.backends.cudnn.allow_tf32)
