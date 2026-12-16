#!/usr/bin/env python3
"""Fast 4xH20 DDP LoRA SFT Warmup + Strict Held-Out Evaluation for Retro-E Unified 1e-/2e- & Chiral Frontier.

Warm-starts directly from Stage-2h v8 (`round-000072`), trains 2 epochs of assistant-only masked CE
with gentle KL regularization (beta=0.02) to preserve 2e- multi-step tree mastery, saves `best_lora`,
and immediately evaluates all 4 GPUs on the strictly held-out 10% frontier test set (`1e-`, `AHO`, `Rhea`).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import PeftModel
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer

from retro_e.chemistry import ElectronMode
from retro_e.rewards import EndpointOutcomeReward
from retro_e.search import rollout_endpoint_batch


def _encode_chat_example(tokenizer, messages: List[Dict[str, str]], max_len: int = 896) -> tuple[List[int], List[int]]:
    try:
        prompt_str = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[min(len(p_ids), len(f_ids)) :]
    return f_ids, labels


def _collate(batch: List[tuple[List[int], List[int]]], pad_id: int, device: torch.device):
    max_l = max(len(x[0]) for x in batch)
    ids, attn, lbls = [], [], []
    for inp, lab in batch:
        pad = max_l - len(inp)
        ids.append(inp + [pad_id] * pad)
        attn.append([1] * len(inp) + [0] * pad)
        lbls.append(lab + [-100] * pad)
    return (
        torch.tensor(ids, dtype=torch.long, device=device),
        torch.tensor(attn, dtype=torch.long, device=device),
        torch.tensor(lbls, dtype=torch.long, device=device),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--init-lora", type=Path, required=True)
    ap.add_argument("--sft-train-jsonl", type=Path, required=True)
    ap.add_argument("--heldout-test-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--max-len", type=int, default=896)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        str(args.base_model),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model = PeftModel.from_pretrained(base, str(args.init_lora), is_trainable=True)
    if args.kl_beta > 0.0:
        model.load_adapter(str(args.init_lora), adapter_name="kl_ref", is_trainable=False)
        model.set_adapter("default")

    ddp = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    raw_rows = [json.loads(l) for l in args.sft_train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    encoded = [
        ex for ex in (_encode_chat_example(tokenizer, r["messages"], max_len=args.max_len) for r in raw_rows)
        if any(y != -100 for y in ex[1])
    ]
    if rank == 0:
        print(f"[Frontier SFT] Loaded {len(encoded)} examples | epochs={args.epochs} | mbs={args.micro_batch_size}x{world} | lr={args.lr} | kl={args.kl_beta}", flush=True)

    trainable = [p for p in ddp.module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, math.ceil(len(encoded) / (args.micro_batch_size * world)))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.time()
    g_step = 0
    for ep in range(1, args.epochs + 1):
        rng = random.Random(args.seed + ep * 101)
        idxs = list(range(len(encoded)))
        rng.shuffle(idxs)
        my_idxs = idxs[rank::world]
        # Pad equally across ranks so DDP stays 100% synchronized
        min_len = len(encoded) // world
        my_idxs = my_idxs[:min_len]
        ddp.train()
        ep_loss_sum, ep_kl_sum, ep_steps = 0.0, 0.0, 0

        for i in range(0, len(my_idxs), args.micro_batch_size):
            batch_ids = my_idxs[i : i + args.micro_batch_size]
            if not batch_ids:
                continue
            inp, attn, lbl = _collate([encoded[j] for j in batch_ids], int(tokenizer.pad_token_id), device)
            opt.zero_grad(set_to_none=True)

            # Compute frozen kl_ref logits BEFORE ddp(...) forward so set_adapter NEVER mutates requires_grad mid-graph!
            shift_lbl = lbl[:, 1:]
            mask = (shift_lbl != -100)
            ref_logits = None
            if args.kl_beta > 0.0 and mask.any():
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    try:
                        ddp.module.set_adapter("kl_ref")
                        ref_logits = ddp.module(input_ids=inp, attention_mask=attn, use_cache=False).logits[:, :-1, :].detach()
                    finally:
                        ddp.module.set_adapter("default")

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp(input_ids=inp, attention_mask=attn, use_cache=False)
                logits = out.logits[:, :-1, :]
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), shift_lbl.reshape(-1), ignore_index=-100)

            kl_val = 0.0
            total_loss = ce_loss
            if ref_logits is not None and mask.any():
                log_p = F.log_softmax(logits[mask].float(), dim=-1)
                log_q = F.log_softmax(ref_logits[mask].float(), dim=-1)
                kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
                if torch.isfinite(kl):
                    total_loss = ce_loss + float(args.kl_beta) * kl
                    kl_val = float(kl.detach().item())

            finite_flag = torch.tensor([1 if torch.isfinite(total_loss) else 0], dtype=torch.int32, device=device)
            dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
            if int(finite_flag.item()) == 0:
                continue

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            lr_now = args.lr * _lr_mult(g_step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.step()

            g_step += 1
            ep_steps += 1
            ep_loss_sum += float(ce_loss.detach().item())
            ep_kl_sum += kl_val
            if rank == 0 and (g_step % 50 == 0 or g_step == 1):
                print(
                    f"[SFT ep {ep}/{args.epochs} step {g_step}/{total_steps}] "
                    f"ce={ep_loss_sum/ep_steps:.4f} kl={ep_kl_sum/ep_steps:.4f} lr={lr_now:.2e} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

        if rank == 0:
            ckpt_ep = args.out_dir / f"epoch-{ep}"
            ddp.module.set_adapter("default")
            ddp.module.save_pretrained(str(ckpt_ep), selected_adapters=["default"])
            print(f"[SFT] Saved {ckpt_ep} | ep_ce={ep_loss_sum/max(1,ep_steps):.4f} | elapsed={time.time()-t0:.0f}s", flush=True)
        dist.barrier()

    if rank == 0:
        best_dir = args.out_dir / "best_lora"
        ddp.module.set_adapter("default")
        ddp.module.save_pretrained(str(best_dir), selected_adapters=["default"])
        print(f"[SFT] Saved final warmed LoRA to {best_dir}", flush=True)
    dist.barrier()

    # Instant 4-GPU sharded evaluation on strictly held-out 10% frontier test set!
    test_rows = [json.loads(l) for l in args.heldout_test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    my_test = test_rows[rank::world]
    ddp.module.set_adapter("default")
    ddp.module.eval()
    eval_rollouts = rollout_endpoint_batch(
        ddp.module,
        tokenizer,
        my_test,
        group_size=1,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=256,
        rollout_chunk_size=32,
        device=device,
    )
    scorer = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)
    local_res = []
    for rec, _msgs, precs, _raw in eval_rollouts:
        scorer.allow_external_set = bool(rec.get("allow_external_set", False))
        r = scorer.score_precursor_set(
            predicted_precursors=precs,
            target_reactants_smiles=str(rec.get("reactants_smiles") or ""),
        )
        local_res.append({
            "domain": str(rec.get("domain") or "unknown"),
            "source": str(rec.get("source") or "unknown"),
            "solved": bool(r.topology_match and r.stereo_match),
            "topo_exact": bool(r.topology_match),
            "reward": float(r.total_reward),
            "f1": float(r.topology_f1),
        })

    gathered: List[List[Dict[str, Any]]] = [None for _ in range(world)]
    dist.all_gather_object(gathered, local_res)
    if rank == 0:
        flat = [x for sub in gathered for x in (sub or [])]
        by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for x in flat:
            by_dom[x["domain"]].append(x)
            by_src[x["source"]].append(x)

        def _agg(items):
            n = max(1, len(items))
            return {
                "n": len(items),
                "exact_solve_pct": round(100.0 * sum(1 for x in items if x["solved"]) / n, 2),
                "topo_exact_pct": round(100.0 * sum(1 for x in items if x["topo_exact"]) / n, 2),
                "mean_f1": round(sum(x["f1"] for x in items) / n, 4),
                "mean_reward": round(sum(x["reward"] for x in items) / n, 4),
            }

        summary = {
            "overall": _agg(flat),
            "by_domain": {k: _agg(v) for k, v in sorted(by_dom.items())},
            "by_source": {k: _agg(v) for k, v in sorted(by_src.items())},
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        (args.out_dir / "heldout_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[HELD-OUT EVAL SUMMARY]", json.dumps(summary, indent=2), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
