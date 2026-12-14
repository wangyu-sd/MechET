"""Standard HF layer checkpointing for deterministic policy-update forwards."""
from contextlib import contextmanager
import time


@contextmanager
def checkpointed_policy_forward(actor,cfg):
    if not cfg.get('training_gradient_checkpointing',False):
        yield
        return
    import torch
    for module in actor.modules():
        if isinstance(module,torch.nn.Dropout) and module.p:
            raise ValueError('POLICY_CHECKPOINT_REQUIRES_ZERO_DROPOUT')
        if getattr(module,'attention_dropout',0):
            raise ValueError('POLICY_CHECKPOINT_REQUIRES_ZERO_ATTENTION_DROPOUT')
    # Non-reentrant checkpointing supports frozen embeddings/LoRA-only gradients.
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if not actor.is_gradient_checkpointing:
        raise ValueError('POLICY_ACTIVATION_CHECKPOINTING_NOT_ENABLED')
    previous=actor.training
    try:
        actor.train()  # HF GradientCheckpointingLayer gates on this flag.
        yield
    finally:
        actor.train(previous)  # Sampling stays eval and can retain its KV cache.


def warm_policy_backward(actor,cfg):
    """Compile the learner's real backward kernels before actors start sampling.

    Qwen3.5's FLA kernels are JIT/autotuned on their first backward, not on
    model load or inference.  A one-position language-model loss traverses the
    same trainable LoRA path and the same hidden-width FLA backward kernels as
    a full policy batch.  No optimizer step is performed, gradients are
    discarded, and RNG state is restored so continuation identity is intact.
    """
    import torch

    device=next(actor.parameters()).device
    tokens=int(cfg.get('policy_backward_warmup_tokens',16))
    if tokens < 2:
        raise ValueError('POLICY_BACKWARD_WARMUP_REQUIRES_AT_LEAST_TWO_TOKENS')
    vocab=int(actor.config.vocab_size)
    if vocab < 3:
        raise ValueError('POLICY_BACKWARD_WARMUP_VOCAB_TOO_SMALL')
    cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None
    began=time.monotonic()
    actor.zero_grad(set_to_none=True)
    try:
        ids=(torch.arange(1,tokens+1,device=device,dtype=torch.long) % (vocab-1))[None]
        attention=torch.ones_like(ids)
        positions=torch.arange(tokens,device=device,dtype=torch.long)[None]
        keep=torch.tensor([tokens-1],device=device,dtype=torch.long)
        with checkpointed_policy_forward(actor,cfg):
            output=actor(input_ids=ids,attention_mask=attention,position_ids=positions,
                         logits_to_keep=keep,use_cache=False)
            output.logits.float().square().mean().backward()
        if device.type=='cuda':
            torch.cuda.synchronize(device)
    finally:
        actor.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng,device)
    return dict(tokens=tokens,optimizer_updates=0,backward_completed=True,
                seconds=time.monotonic()-began)
