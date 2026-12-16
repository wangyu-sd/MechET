"""Multi-Objective ReFIT-PO RL v3 Trainer for Qwen3-8B Compact Mechanistic Protocol (8xH20, 4-5h).

Architecture:
  - Alternating On-Policy Multi-Step Rollout (8/8 GPUs) -> Multi-Objective ReFIT-PO LoRA Update (DDP).
  - Samples G=8 diverse multi-step trajectories per hard target (stratum >= 2, non-stock) using our
    compact [C:1] + import/flow/finish + <think> protocol with anti-overconfidence temperature ladder.
  - Optimizes 5 synthesis objectives via multi_objective_reward_v3.py:
      Closure + Convergent LLS Compression + Atom Economy + Stereo Retention + Chemoselectivity Guard.
  - Anti-Entropy-Collapse objective: group-centered advantages + KL penalty (beta=0.02) to SFT ref +
    light entropy bonus (alpha_ent=0.005) to prevent 77.9% duplicate-action collapse.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import transformers as _tf
if not hasattr(_tf, "HybridCache"):
    _tf.HybridCache = getattr(_tf, "DynamicCache", object)
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from mechet.multi_objective_reward_v3 import compute_tree_node_credits, score_multi_objective_route
from mechet.qwen3_compact_protocol import COMPACT_TOOLS
from retro_e.rewards import EndpointOutcomeReward
from retro_e.search import build_endpoint_teacher_messages, rollout_endpoint_batch
from scripts.retroe_v3_compact_harness_8h20 import CompactRouteState, _canon


def _load_crn_jepa_policy(ckpt_path: Path | None, device: torch.device):
    """Load frozen CRN-JEPA PR18 forward electron-flow critic on GPU (zero ChemCensor leakage)."""
    if ckpt_path is None or not ckpt_path.exists():
        return None
    jepa_src = "/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
    if jepa_src not in sys.path:
        sys.path.insert(0, jepa_src)
    from scripts.pr116_jepa_teacher import load_teacher
    model = load_teacher({"checkpoint": str(ckpt_path)})
    policy = model.policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy


def _score_rollouts_with_jepa(
    raw_rollouts: list[tuple[dict, list[tuple[str, str, list[dict]]], list[list[dict]]]],
    jepa_policy,
    batch_size: int = 16,
) -> tuple[list[dict[str, float | None]], list[dict[str, dict[int, float]]]]:
    """Batch-score every elementary flow event with frozen CRN-JEPA PR18 (single batched pass).

    Returns:
      - rxn_maps: per-rollout {occ -> reaction geometric mean score in (0, 1]} (Outer AND gate)
      - turn_maps: per-rollout {occ -> {assistant_turn_idx -> elementary flow score}} (Inner Micro-AND attribution)
    """
    import math
    rxn_maps: list[dict[str, float | None]] = [{} for _ in raw_rollouts]
    turn_maps: list[dict[str, dict[int, float]]] = [{} for _ in raw_rollouts]
    if jepa_policy is None:
        return rxn_maps, turn_maps
    from scripts.pr116_jepa_teacher import predict as jepa_predict
    # Score each individual elementary flow event as a 1-event query so we get BOTH per-turn scores AND reaction geo-mean!
    queries = []
    owners: list[tuple[int, str, int | None]] = []
    for r_idx, (rep, _, _) in enumerate(raw_rollouts):
        for i_rxn, rxn in enumerate(rep.get("reactions") or []):
            evs = rxn.get("electron_events") or []
            if not evs:
                continue
            occ = str(rxn.get("occurrence", str(i_rxn)))
            for ev in evs:
                queries.append({"electron_events": [ev]})
                owners.append((r_idx, occ, ev.get("assistant_turn_idx")))
    if not queries:
        return rxn_maps, turn_maps
    scores = jepa_predict({"batch_size": batch_size, "threads": 2}, queries, policy=jepa_policy)
    grouped: dict[tuple[int, str], list[float]] = {}
    for (r_idx, occ, t_idx), sc in zip(owners, scores):
        if sc is not None and math.isfinite(float(sc)) and float(sc) > 0.0:
            s_val = float(sc)
            grouped.setdefault((r_idx, occ), []).append(s_val)
            if t_idx is not None:
                turn_maps[r_idx].setdefault(occ, {})[int(t_idx)] = s_val
    for (r_idx, occ), vals in grouped.items():
        # Geometric mean across all elementary flow events in the reaction
        rxn_maps[r_idx][occ] = math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))
    return rxn_maps, turn_maps


def _load_multistep_roots(path: Path, stock: set[str], min_stratum: int = 2) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        smi = _canon(r.get("target") or r.get("smiles") or "")
        if not smi or smi in stock:
            continue
        if int(r.get("stratum", 2)) < min_stratum:
            continue
        rows.append({"task_id": str(r.get("task_id") or f"root_{len(rows)}"), "target": smi})
    return rows


def collect_group_rollouts_vllm(
    llm,
    lora_req,
    tokenizer,
    targets: list[dict],
    stock: set[str],
    *,
    group_size: int = 8,
    max_macro_reactions: int = 8,
    max_cot_steps: int = 40,
    prune_errors: bool = True,
    seed: int = 17,
) -> list[tuple[dict, list[tuple[str, str, list[dict]]], list[list[dict]]]]:
    """Collect G diverse rollouts per target using co-located vLLM + LoRA hot-reload (12x faster!)."""
    from vllm import SamplingParams

    temp_ladder = [0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 0.90, 1.10]
    states = []
    for t_idx, row in enumerate(targets):
        for g in range(group_size):
            tid = f"{row['task_id']}__s{t_idx:02d}__g{g:02d}"
            states.append(CompactRouteState(tid, row["target"], stock, temp_ladder[g % len(temp_ladder)], seed + t_idx * 31 + g, prune_errors=prune_errors))

    ep_conversations: dict[str, list[tuple[str, str, list[dict]]]] = {st.task_id: [] for st in states}

    while True:
        live_all = [st for st in states if st.ensure_active_reaction(max_macro_reactions, max_cot_steps)]
        if not live_all:
            break
        live = []
        prompts = []
        for st in live_all:
            pr = tokenizer.apply_chat_template(
                st.cur_messages, tools=COMPACT_TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            if len(pr) > 22000 or len(tokenizer.encode(pr, add_special_tokens=False)) > 7400:
                st.status = "resource_censored"
                st.error = "MAX_CONTEXT_LEN"
                continue
            live.append(st)
            prompts.append(pr)
        if not live:
            break
        params = [
            SamplingParams(
                temperature=st.current_temperature(),
                top_p=0.95,
                max_tokens=512,
                seed=int((st.seed * 31 + st.cot_steps * 131) & 0x7FFFFFFF),
            )
            for st in live
        ]
        outputs = llm.generate(prompts, params, lora_request=lora_req, use_tqdm=False)
        for st, out in zip(live, outputs):
            txt = out.outputs[0].text if out.outputs else ""
            prev_msgs = list(st.cur_messages)
            prev_n = len(st.reactions)
            cur_prod = str(st.cur_ob["product"]) if st.cur_ob is not None else ""
            st.apply_output(txt, max_consecutive_errors=2)
            if len(st.reactions) > prev_n:
                last_r = st.reactions[-1]
                saved = prev_msgs + [{"role": "assistant", "content": txt}]
                ep_conversations[st.task_id].append((str(last_r["occurrence"]), str(last_r["product"]), saved))
            elif st.status is not None and st.status != "stock_solved":
                saved = prev_msgs + [{"role": "assistant", "content": txt}]
                ep_conversations[st.task_id].append(("__failed__", cur_prod, saved))

    return [(st.to_report(), ep_conversations[st.task_id], st.failed_or_branches) for st in states]


@torch.no_grad()
def collect_group_rollouts_hf(
    model,
    tokenizer,
    targets: list[dict],
    stock: set[str],
    *,
    group_size: int = 8,
    max_macro_reactions: int = 8,
    max_cot_steps: int = 40,
    max_new_tokens: int = 384,
    rollout_chunk_size: int = 16,
    prune_errors: bool = True,
    device: torch.device,
    seed: int = 17,
) -> list[tuple[dict, list[tuple[str, str, list[dict]]], list[list[dict]]]]:
    """Collect G diverse tree-structured rollouts per target directly on GPU using batched HF generate."""
    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = True
    temp_ladder = [0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 0.90, 1.10]
    states = []
    for t_idx, row in enumerate(targets):
        for g in range(group_size):
            tid = f"{row['task_id']}__s{t_idx:02d}__g{g:02d}"
            states.append(CompactRouteState(tid, row["target"], stock, temp_ladder[g % len(temp_ladder)], seed + t_idx * 31 + g, prune_errors=prune_errors))

    ep_conversations: dict[str, list[tuple[str, str, list[dict]]]] = {st.task_id: [] for st in states}

    while True:
        live = []
        for st in states:
            ok = st.ensure_active_reaction(max_macro_reactions, max_cot_steps)
            if ok:
                live.append(st)
        if not live:
            break

        c_sz = max(1, int(rollout_chunk_size))
        for start in range(0, len(live), c_sz):
            chunk = live[start : start + c_sz]
            prompts = [
                tokenizer.apply_chat_template(
                    st.cur_messages, tools=COMPACT_TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                for st in chunk
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3200).to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for idx, st in enumerate(chunk):
                out_ids = gen[idx, in_len:]
                txt = tokenizer.decode(out_ids, skip_special_tokens=True)
                prev_msgs = list(st.cur_messages)
                prev_n = len(st.reactions)
                cur_prod = str(st.cur_ob["product"]) if st.cur_ob is not None else ""
                st.apply_output(txt, max_consecutive_errors=2)
                if len(st.reactions) > prev_n:
                    last_r = st.reactions[-1]
                    saved = prev_msgs + [{"role": "assistant", "content": txt}]
                    ep_conversations[st.task_id].append((str(last_r["occurrence"]), str(last_r["product"]), saved))
                elif st.status is not None and st.status != "stock_solved":
                    saved = prev_msgs + [{"role": "assistant", "content": txt}]
                    ep_conversations[st.task_id].append(("__failed__", cur_prod, saved))

    model.config.use_cache = prev_use_cache
    model.train()
    return [(st.to_report(), ep_conversations[st.task_id], st.failed_or_branches) for st in states]


def _extract_assistant_span(tokenizer, messages: list[dict], which: int = -1, max_length: int = 3200):
    text = tokenizer.apply_chat_template(messages, tools=COMPACT_TOOLS, tokenize=False, enable_thinking=True)
    ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    if len(ids) < 8:
        return None, 0
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    apref = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    spans = []
    i, n, plen = 0, len(ids), len(apref)
    while i < n:
        if i + plen <= n and ids[i : i + plen] == apref:
            j = i + plen
            start_j = j
            while j < n:
                if ids[j] == im_end:
                    j += 1
                    break
                j += 1
            spans.append((start_j, j))
            i = j
        else:
            i += 1
    if not spans:
        return None, 0
    return ids, spans[which]


def _opsd_reverse_kl_loss(
    student_model,
    teacher_model,
    tokenizer,
    student_msgs: list[dict],
    teacher_msgs: list[dict],
    device: torch.device,
    span_index: int = 0,
):
    """On-Policy Self-Distillation (OPSD): token-level reverse KL D_KL(pi_student || pi_teacher)
    on the target assistant turn (span_index=0 for Mode-2 strategy/chemoselectivity hint distillation,
    span_index=-1 for Mode-1 error-recovery distillation).
    """
    s_ids, s_span = _extract_assistant_span(tokenizer, student_msgs, which=span_index)
    t_ids, t_span = _extract_assistant_span(tokenizer, teacher_msgs, which=span_index)
    if s_ids is None or t_ids is None:
        return None
    s_lo, s_hi = s_span
    t_lo, t_hi = t_span
    span_len = min(s_hi - s_lo, t_hi - t_lo)
    if span_len < 4:
        return None
    # Align the exact generated assistant response tokens between student and privileged teacher
    s_inp = torch.tensor([s_ids[:-1]], dtype=torch.long, device=device)
    t_inp = torch.tensor([t_ids[:-1]], dtype=torch.long, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        t_logits = teacher_model(input_ids=t_inp).logits[0, t_lo - 1 : t_lo - 1 + span_len].float()
        t_logp = F.log_softmax(t_logits, dim=-1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        s_logits = student_model(input_ids=s_inp).logits[0, s_lo - 1 : s_lo - 1 + span_len].float()
    s_logp = F.log_softmax(s_logits, dim=-1)
    s_prob = s_logp.exp()
    # Exact token-level reverse KL: sum_v p_s(v) * (log p_s(v) - log p_t(v))
    kl_per_tok = (s_prob * (s_logp - t_logp)).sum(dim=-1)
    return kl_per_tok.mean()


def _build_opsd_pairs(
    conv_items: list[tuple[str, str, list[dict]]],
    rep: dict,
    node_credits: dict[str, dict],
    teacher_hint: str | None = None,
) -> list[tuple[list[dict], list[dict]]]:
    """Construct verified-gated (student_msgs, privileged_teacher_msgs) pairs for Subtree-Clean OPSD (OPDVR).

    Only distills reaction nodes whose subtree is closed AND chemically vetted by CRN-JEPA
    (eligible_for_opsd == True). Clean closed left branches ARE distilled even if a sibling branch
    failed, while dirty low-JEPA bottleneck steps are strictly blocked from self-distillation.
    """
    pairs: list[tuple[list[dict], list[dict]]] = []
    rxn_by_occ = {str(r.get("occurrence", str(i))): r for i, r in enumerate(rep.get("reactions") or [])}
    for occ, _, msgs in conv_items[:8]:
        nc = node_credits.get(occ)
        if not nc or not nc.get("eligible_for_opsd"):
            continue
        if len(msgs) < 3:
            continue
        # Mode 1: Error-Recovery Self-Distillation (only on clean verified nodes)
        has_err = any(
            m.get("role") == "tool" and str(m.get("content", "")).startswith("ERROR:")
            for m in msgs
        )
        if has_err and msgs[-1].get("role") == "assistant":
            clean_msgs = [msgs[0], msgs[1], msgs[-1]]
            pairs.append((clean_msgs, msgs))
            continue
        # Mode 2: Privileged Hindsight / RetroChimera Strategy-Hint Self-Distillation
        hint_str = teacher_hint if occ == "0" and teacher_hint else ""
        if not hint_str and occ in rxn_by_occ:
            precs = rxn_by_occ[occ].get("precursors") or []
            if precs:
                hint_str = ".".join(precs)
        if hint_str and msgs[1].get("role") == "user":
            t_msgs = list(msgs)
            t_msgs[1] = {
                "role": "user",
                "content": f"{msgs[1]['content']}\n[Privileged Strategy Hint: disconnect toward {hint_str}]",
            }
            pairs.append((msgs, t_msgs))
    return pairs


def _tokenize_weighted_conversation(
    tokenizer,
    messages: list[dict],
    turn_advantages: list[float],
    max_length: int = 3600,
    use_tools: bool = True,
):
    """Tokenize one multi-turn conversation and build exact per-token assistant mask & advantage weights."""
    if use_tools:
        text = tokenizer.apply_chat_template(messages, tools=COMPACT_TOOLS, tokenize=False, enable_thinking=True)
    else:
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    if len(ids) < 8:
        return None
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    apref = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    mask = [0.0] * len(ids)
    weights = [0.0] * len(ids)
    i, n, plen = 0, len(ids), len(apref)
    t_idx = 0
    while i < n:
        if i + plen <= n and ids[i : i + plen] == apref:
            adv_t = float(turn_advantages[t_idx]) if t_idx < len(turn_advantages) else float(turn_advantages[-1])
            j = i + plen
            while j < n:
                mask[j] = 1.0
                weights[j] = adv_t
                if ids[j] == im_end:
                    j += 1
                    break
                j += 1
            t_idx += 1
            i = j
        else:
            i += 1
    if sum(mask) == 0:
        return None
    return ids[:-1], ids[1:], mask[1:], weights[1:]


def _assistant_weighted_pg_and_entropy(
    model,
    tokenizer,
    messages: list[dict],
    turn_advantages: list[float],
    device: torch.device,
    dr_grpo_scale: float = 256.0,
    ref_model=None,
    kl_beta: float = 0.0,
):
    """Bilevel Micro-AND + Dr. GRPO weighted assistant log-prob + exact KL-to-SFT-Ref.
    Optimized: slices ONLY active assistant token positions (mask > 0) BEFORE fp32 152k-vocab log_softmax/KL,
    giving 5-6x lower vocab compute & VRAM with exact mathematical equivalence!"""
    tok = _tokenize_weighted_conversation(tokenizer, messages, turn_advantages)
    if tok is None:
        return None, None, None, 0
    inp_ids, tgt_ids, mask_f, w_f = tok
    inp = torch.tensor([inp_ids], dtype=torch.long, device=device)
    tgt = torch.tensor(tgt_ids, dtype=torch.long, device=device)
    m = torch.tensor(mask_f, dtype=torch.float32, device=device)
    w = torch.tensor(w_f, dtype=torch.float32, device=device)
    act = m > 0.5
    act_tgt = tgt[act]
    act_w = w[act]
    tok_cnt = float(act_tgt.numel())

    ref_logp = None
    if ref_model is not None and kl_beta > 0.0:
        ref_model.set_adapter("sft_ref")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_logits_act = ref_model(input_ids=inp).logits[0, act].float()
        ref_logp = F.log_softmax(ref_logits_act, dim=-1)
        ref_model.set_adapter("default")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_act = model(input_ids=inp).logits[0, act].float()
    logp_act = F.log_softmax(logits_act, dim=-1)
    tok_logp = logp_act.gather(-1, act_tgt.unsqueeze(-1)).squeeze(-1)
    probs_act = logp_act.exp()
    tok_ent = -(probs_act * logp_act).sum(dim=-1)
    weighted_lp = (tok_logp * act_w).sum() / max(64.0, float(dr_grpo_scale))
    ent_mean = tok_ent.mean()
    kl_mean = None
    if ref_logp is not None:
        tok_kl = (probs_act * (logp_act - ref_logp)).sum(dim=-1)
        kl_mean = tok_kl.mean()
    return weighted_lp, ent_mean, kl_mean, int(tok_cnt)


def _assistant_weighted_pg_loss_batch(
    model,
    tokenizer,
    batch_items: list[tuple[list[dict], list[float], float, bool]],
    device: torch.device,
    entropy_alpha: float,
    kl_beta: float,
    ref_model=None,
    dr_grpo_scale: float = 256.0,
):
    """Length-sorted micro-batched PG + entropy + exact KL loss (2.5-3x faster Tensor Core utilization on H20).
    Each item in `batch_items` is `(messages, turn_advantages, inv_group_scale, use_kl_ref)`.
    Computes exact sum of per-item losses, slicing ONLY active assistant tokens before 152k-vocab fp32 ops."""
    tok_items = []
    for item in batch_items:
        if len(item) == 5:
            msgs, advs, inv_scale, use_kl, use_tools = item
        else:
            msgs, advs, inv_scale, use_kl = item
            use_tools = True
        tok = _tokenize_weighted_conversation(tokenizer, msgs, advs, use_tools=bool(use_tools))
        if tok is not None:
            tok_items.append((*tok, float(inv_scale), bool(use_kl)))
    if not tok_items:
        return None, 0

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    bsz = len(tok_items)
    max_len = max(len(x[0]) for x in tok_items)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    act_rows, act_cols, act_tgts, act_w_lp, act_w_ent, act_w_kl = [], [], [], [], [], []
    any_kl = False
    denom_lp = max(64.0, float(dr_grpo_scale))

    for bi, (inp_ids, tgt_ids, mask_f, w_f, inv_scale, use_kl) in enumerate(tok_items):
        L = len(inp_ids)
        inp[bi, :L] = torch.tensor(inp_ids, dtype=torch.long, device=device)
        attn[bi, :L] = 1
        pos = [j for j, mv in enumerate(mask_f) if mv > 0.5]
        cnt = max(1.0, float(len(pos)))
        for j in pos:
            act_rows.append(bi)
            act_cols.append(j)
            act_tgts.append(tgt_ids[j])
            act_w_lp.append((w_f[j] / denom_lp) * inv_scale)
            act_w_ent.append((entropy_alpha / cnt) * inv_scale)
            if use_kl and ref_model is not None and kl_beta > 0.0:
                act_w_kl.append((kl_beta / cnt) * inv_scale)
                any_kl = True
            else:
                act_w_kl.append(0.0)

    if not act_rows:
        return None, 0

    r_idx = torch.tensor(act_rows, dtype=torch.long, device=device)
    c_idx = torch.tensor(act_cols, dtype=torch.long, device=device)
    t_tgt = torch.tensor(act_tgts, dtype=torch.long, device=device)
    w_lp_t = torch.tensor(act_w_lp, dtype=torch.float32, device=device)
    w_ent_t = torch.tensor(act_w_ent, dtype=torch.float32, device=device)
    w_kl_t = torch.tensor(act_w_kl, dtype=torch.float32, device=device)

    ref_logp = None
    if any_kl and ref_model is not None and kl_beta > 0.0:
        ref_model.set_adapter("sft_ref")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_logits_act = ref_model(input_ids=inp, attention_mask=attn).logits[r_idx, c_idx].float()
        ref_logp = F.log_softmax(ref_logits_act, dim=-1)
        ref_model.set_adapter("default")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_act = model(input_ids=inp, attention_mask=attn).logits[r_idx, c_idx].float()
    logp_act = F.log_softmax(logits_act, dim=-1)
    tok_logp = logp_act.gather(-1, t_tgt.unsqueeze(-1)).squeeze(-1)
    probs_act = logp_act.exp()
    tok_ent = -(probs_act * logp_act).sum(dim=-1)
    loss = -(tok_logp * w_lp_t + tok_ent * w_ent_t).sum()
    if ref_logp is not None:
        tok_kl = (probs_act * (logp_act - ref_logp)).sum(dim=-1)
        loss = loss + (tok_kl * w_kl_t).sum()
    return loss, len(tok_items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--sft-lora", type=Path, required=True)
    parser.add_argument("--kl-ref-lora", type=Path, default=None)
    parser.add_argument("--roots-path", type=Path, required=True)
    parser.add_argument("--stock-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--targets-per-rank", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--entropy-alpha", type=float, default=0.005)
    parser.add_argument("--opsd-alpha", type=float, default=0.25)
    parser.add_argument("--rollout-backend", type=str, choices=["hf", "vllm"], default="hf")
    parser.add_argument("--vllm-gpu-mem-util", type=float, default=0.42)
    parser.add_argument("--rollout-chunk-size", type=int, default=8)
    parser.add_argument("--max-cot-steps", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-macro-reactions", type=int, default=8)
    parser.add_argument("--jepa-checkpoint", type=Path, default=None)
    parser.add_argument("--enable-macro-scorer", action="store_true")
    parser.add_argument("--shard-macro-scorer", action="store_true", help="Load RetroChimeraMacroScorer on every GPU rank to shard macro scoring 8x faster")
    parser.add_argument("--teacher-hints-jsonl", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=16)
    parser.add_argument("--train-micro-batch-size", type=int, default=4, help="Length-sorted padded micro-batch size for PG+entropy+KL backward (2.5-3x faster on H20)")
    parser.add_argument("--no-async-save", action="store_true", help="Disable async background Ceph checkpoint saving")
    parser.add_argument("--sync-coevolution-every", type=int, default=0, help="If >0, synchronously handshake with Co-Evolution Agent every K rounds and stop on CONVERGED_STOP")
    parser.add_argument("--sync-coevolution-timeout", type=int, default=180, help="Max seconds to wait for Agent handshake ack before continuing")
    parser.add_argument("--diversity-bonus", type=float, default=0.0, help="Sibling-branch diversity bonus for unique clean root disconnections in a target group (trains high-recall AND-OR proposal policies)")
    parser.add_argument("--concise-bonus", type=float, default=0.0, help="Mild CoT conciseness bonus on clean stock-closed routes to prevent 6144-token overflow")
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = True
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=45))
    device = torch.device(f"cuda:{local}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    stock = {_canon(line.strip().split()[0]) for line in args.stock_path.read_text().splitlines() if line.strip()}
    from retro_e.training import Stage2ProtocolState, UnifiedCurriculumPool, compute_unified_episode_reward
    protocol_state = Stage2ProtocolState()
    curriculum_pool = UnifiedCurriculumPool.from_jsonl(args.roots_path, stock_smiles=stock)
    roots = [r for items in curriculum_pool.pools.values() for r in items]
    teacher_hints: dict[str, str] = {}
    if args.teacher_hints_jsonl is not None and args.teacher_hints_jsonl.exists():
        for line in args.teacher_hints_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            hrec = json.loads(line)
            tsmi = _canon(hrec.get("target") or hrec.get("smiles") or "")
            hint = str(hrec.get("precursors") or hrec.get("hint") or "").strip()
            if tsmi and hint:
                teacher_hints[tsmi] = hint
    rng = random.Random(17)
    rng.shuffle(roots)

    base = AutoModelForCausalLM.from_pretrained(
        str(args.base_model), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, str(args.sft_lora), is_trainable=True).to(device)
    has_kl_ref = False
    if args.kl_beta > 0.0:
        ref_path = args.kl_ref_lora if args.kl_ref_lora is not None else args.sft_lora
        model.load_adapter(str(ref_path), adapter_name="sft_ref", is_trainable=False)
        model.set_adapter("default")
        has_kl_ref = True
    ddp_model = DDP(model, device_ids=[local], find_unused_parameters=False)
    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    jepa_policy = _load_crn_jepa_policy(args.jepa_checkpoint, device)
    macro_scorer = None
    if args.enable_macro_scorer and (args.shard_macro_scorer or rank == 0):
        from mechet.macro_feasibility_v1 import RetroChimeraMacroScorer
        macro_scorer = RetroChimeraMacroScorer(device=f"cuda:{local}", top_k=10)

    vllm_engine = None
    if args.rollout_backend == "vllm":
        # Isolate spawned vLLM V1 EngineCoreProc strictly to this rank's GPU & hide torchrun distributed env vars!
        _saved_env = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "LOCAL_WORLD_SIZE")}
        for _k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "LOCAL_WORLD_SIZE"):
            os.environ.pop(_k, None)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local)
        from vllm import LLM
        vllm_engine = LLM(
            model=str(args.base_model),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=4096,
            max_num_seqs=32,
            gpu_memory_utilization=float(args.vllm_gpu_mem_util),
            enable_prefix_caching=True,
            enable_lora=True,
            max_lora_rank=64,
            enforce_eager=True,
        )
        for _k, _v in _saved_env.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Bind ALL AST/Critic/Policy loaders strictly to run-local <out_dir>/*.json (seeded read-only from evolved ast_v=15, ZERO repo mutation!)
    from mechet.coevolution import reward_ast as _reward_ast
    from mechet import autoreward_tree as _ar_tree
    from mechet import ecritic_theory_graph as _tg
    _local_ast = args.out_dir / "retro_e_ast_state.json"
    _local_tg = args.out_dir / "ecritic_theory_graph_v1.json"
    _local_ar = args.out_dir / "autoreward_tree_v4.json"
    _local_pol = args.out_dir / "reward_policy_v1.json"
    if rank == 0:
        for _src, _dst in (
            (_reward_ast.DEFAULT_STATE_PATH, _local_ast),
            (_tg.DEFAULT_THEORY_GRAPH_PATH, _local_tg),
            (_ar_tree.DEFAULT_AUTOREWARD_TREE_PATH, _local_ar),
            (_tg.DEFAULT_POLICY_PATH, _local_pol),
        ):
            if not _dst.is_file() and _src.is_file():
                shutil.copy2(_src, _dst)
    dist.barrier()
    if _local_ast.is_file():
        _reward_ast.DEFAULT_STATE_PATH = _local_ast
    if _local_ar.is_file():
        _ar_tree.DEFAULT_AUTOREWARD_TREE_PATH = _local_ar
    if _local_tg.is_file():
        _tg.DEFAULT_THEORY_GRAPH_PATH = _local_tg
        _tg.load_theory_graph.__defaults__ = (_local_tg,)
        if hasattr(_tg, "eval_theory_graph_step"):
            _tg.eval_theory_graph_step.__defaults__ = (_local_tg,)
    if _local_pol.is_file():
        from mechet import multi_objective_reward_v3 as _mor
        _tg.DEFAULT_POLICY_PATH = _local_pol
        if hasattr(_mor, "DEFAULT_POLICY_PATH"):
            _mor.DEFAULT_POLICY_PATH = _local_pol
        if hasattr(_mor, "load_reward_policy"):
            _mor.load_reward_policy.__defaults__ = (_local_pol,)
    t0 = time.time()
    if rank == 0:
        print(
            f"START Retro-E Stage-2i Unified Multi-Domain Post-Training ({args.rollout_backend}): "
            f"total_pool={curriculum_pool.total_size} domains={curriculum_pool.domain_sizes()}, "
            f"rounds={args.rounds}, opsd_alpha={args.opsd_alpha}, "
            f"mode={protocol_state.electron_mode.value}, anchor={protocol_state.anchor_weight}, "
            f"jepa={'ON' if jepa_policy is not None else 'OFF'}, "
            f"budget=(cot={args.max_cot_steps}, tok={args.max_new_tokens}, rxns={args.max_macro_reactions}), "
            f"teacher_hints={len(teacher_hints)}, world={world}",
            flush=True,
        )

    prev_lora_shm: Path | None = None
    save_thread: threading.Thread | None = None
    live_kl_beta = float(args.kl_beta)
    live_entropy_alpha = float(args.entropy_alpha)
    live_lr = float(args.lr)
    live_failed_or_weight = 0.15
    ctrl_regime = "INIT"
    rollback_count = 0
    best_health_score = -1.0
    best_health_round = 0
    best_healthy_state = {
        k: v.detach().cpu().clone()
        for k, v in ddp_model.module.named_parameters()
        if v.requires_grad
    }
    import uuid
    from retro_e.coevolution.daemon import atomic_write_json

    run_id_box = [uuid.uuid4().hex[:12]]
    start_round = 1
    trainer_state_path = args.out_dir / "trainer_state.json"
    if rank == 0 and trainer_state_path.is_file():
        try:
            ts = json.loads(trainer_state_path.read_text(encoding="utf-8"))
            saved_rnd = int(ts.get("round", 0))
            resume_ckpt = args.out_dir / f"round-{saved_rnd:06d}"
            if saved_rnd > 0 and (resume_ckpt / "adapter_model.safetensors").is_file():
                run_id_box[0] = str(ts.get("run_id") or run_id_box[0])
                start_round = saved_rnd + 1
                print(f"[Retro-E Stage-2i Resume] Found complete checkpoint {resume_ckpt}; resuming at round {start_round} (run_id={run_id_box[0]})", flush=True)
        except Exception as exc:
            print(f"[Retro-E Stage-2i Resume] Ignoring unreadable trainer_state.json: {exc}", flush=True)
    resume_box = [run_id_box[0], start_round]
    dist.broadcast_object_list(resume_box, src=0)
    run_id, start_round = str(resume_box[0]), int(resume_box[1])
    if start_round > 1:
        resume_ckpt = args.out_dir / f"round-{start_round - 1:06d}"
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file as _st_load
        sd_resume = _st_load(str(resume_ckpt / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(ddp_model.module, sd_resume, adapter_name="default")
        best_healthy_state = {
            k: v.detach().cpu().clone()
            for k, v in ddp_model.module.named_parameters()
            if v.requires_grad
        }
        if trainer_state_path.is_file():
            try:
                ts = json.loads(trainer_state_path.read_text(encoding="utf-8"))
                protocol_state.update_from_ack(ts)
                live_kl_beta = float(ts.get("kl_beta", live_kl_beta))
                live_entropy_alpha = float(ts.get("entropy_alpha", live_entropy_alpha))
                live_lr = float(ts.get("lr", live_lr))
                live_failed_or_weight = float(ts.get("failed_or_weight", live_failed_or_weight))
                for pg in optimizer.param_groups:
                    pg["lr"] = live_lr
            except Exception:
                pass

    recent_round_recs: list[dict] = []
    wave_unsolved_smiles: list[str] = []
    for rnd in range(start_round, args.rounds + 1):
        t_rnd = time.time()
        per_round = world * args.targets_per_rank
        all_round_targets = curriculum_pool.sample_round_targets(
            round_idx=rnd,
            total_targets=per_round,
            domain_weights=protocol_state.domain_weights,
            seed=17,
        )
        # Straggler-balanced sharding: sort by task_type and stride across ranks so every GPU gets equal tree/endpoint mix!
        all_round_targets.sort(key=lambda t: str(t.get("task_type", "multi_step_tree")))
        my_targets = all_round_targets[rank::world]
        tree_targets = [t for t in my_targets if str(t.get("task_type", "multi_step_tree")) == "multi_step_tree"]
        endpoint_targets = [t for t in my_targets if str(t.get("task_type", "multi_step_tree")) != "multi_step_tree"]
        target_meta_by_id = {f"{t.get('task_id', '')}__s{idx:02d}": t for idx, t in enumerate(tree_targets)}

        # 1a. Multi-step tree track: collect G=8 tree-structured trajectories on closed-shell AND-OR engine
        raw_rollouts: list = []
        if tree_targets:
            if vllm_engine is not None:
                from vllm.lora.request import LoRARequest
                lora_shm = Path(f"/dev/shm/refit_opsd_lora_r{rank}_step{rnd}")
                if lora_shm.exists():
                    shutil.rmtree(lora_shm, ignore_errors=True)
                ddp_model.module.save_pretrained(str(lora_shm))
                if prev_lora_shm is not None and prev_lora_shm.exists():
                    shutil.rmtree(prev_lora_shm, ignore_errors=True)
                prev_lora_shm = lora_shm
                raw_rollouts = collect_group_rollouts_vllm(
                    vllm_engine,
                    LoRARequest(f"refit_r{rnd}", rnd, str(lora_shm)),
                    tokenizer, tree_targets, stock,
                    group_size=args.group_size,
                    max_macro_reactions=args.max_macro_reactions,
                    max_cot_steps=args.max_cot_steps,
                    seed=17 + rnd * 1009 + rank,
                )
            else:
                raw_rollouts = collect_group_rollouts_hf(
                    ddp_model.module, tokenizer, tree_targets, stock,
                    group_size=args.group_size,
                    max_macro_reactions=args.max_macro_reactions,
                    max_cot_steps=args.max_cot_steps,
                    max_new_tokens=args.max_new_tokens,
                    rollout_chunk_size=args.rollout_chunk_size,
                    device=device, seed=17 + rnd * 1009 + rank,
                )

        # 1b. Native unified 1e-/2e- & chiral endpoint track (unconstrained by 2e- FastV3 simulator!)
        endpoint_rollouts = rollout_endpoint_batch(
            ddp_model.module,
            tokenizer,
            endpoint_targets,
            group_size=args.group_size,
            temperature=0.85,
            top_p=0.95,
            max_new_tokens=256,
            rollout_chunk_size=max(16, args.rollout_chunk_size),
            device=device,
        )
        t_rollout = time.time() - t_rnd

        # 2. Score every elementary flow event with frozen CRN-JEPA PR18 + every macro reaction with RetroChimera!
        t_jepa0 = time.time()
        jepa_maps, jepa_turn_maps = _score_rollouts_with_jepa(raw_rollouts, jepa_policy, batch_size=16)
        t_jepa = time.time() - t_jepa0

        t_mac0 = time.time()
        macro_maps: list[dict[str, float | None]] = [{} for _ in raw_rollouts]
        if args.enable_macro_scorer:
            local_rxns, local_owners = [], []
            for r_idx, (rep, _, _) in enumerate(raw_rollouts):
                for i_rxn, rxn in enumerate(rep.get("reactions") or []):
                    local_rxns.append({"product": rxn.get("product", ""), "precursors": rxn.get("precursors") or []})
                    local_owners.append((r_idx, str(rxn.get("occurrence", str(i_rxn)))))
            if args.shard_macro_scorer and macro_scorer is not None:
                my_scores = macro_scorer.score_reactions(local_rxns) if local_rxns else []
            else:
                gathered_rxns: list[list[dict]] = [None for _ in range(world)]
                dist.all_gather_object(gathered_rxns, local_rxns)
                all_scores_by_rank: list[list[float]] = [[] for _ in range(world)]
                if rank == 0 and macro_scorer is not None:
                    flat_all = [rx for sub in gathered_rxns for rx in (sub or [])]
                    flat_sc = macro_scorer.score_reactions(flat_all) if flat_all else []
                    pos = 0
                    for rk in range(world):
                        n_rk = len(gathered_rxns[rk] or [])
                        all_scores_by_rank[rk] = flat_sc[pos : pos + n_rk]
                        pos += n_rk
                bcast_box = [all_scores_by_rank]
                dist.broadcast_object_list(bcast_box, src=0)
                my_scores = bcast_box[0][rank]
            for (r_idx, occ), ms in zip(local_owners, my_scores):
                macro_maps[r_idx][occ] = ms
        t_macro = time.time() - t_mac0

        # 3. Score multi-step trees (AND-OR credits) + native endpoint rollouts (1e-/2e- & chiral GRPO)
        by_target: dict[str, list] = {}
        anchor_vals: dict[str, list[float]] = {}
        local_suspects: list[dict] = []
        local_domain_stats: dict[str, list[float]] = {}
        endpoint_terms_local = 0
        endpoint_rew_sum_local = 0.0
        endpoint_solved_local = 0
        for (rep, conv_items, failed_or_branches), jmap, tmap, mmap in zip(raw_rollouts, jepa_maps, jepa_turn_maps, macro_maps):
            rew = score_multi_objective_route(rep, jepa_step_scores=jmap, macro_step_scores=mmap)
            base_tid = rep["task_id"].rsplit("__g", 1)[0]
            rew["solved"] = bool(rew.get("closed"))
            ds = local_domain_stats.setdefault("multistep_tree", [0.0, 0.0, 0.0])
            ds[0] += 1.0
            ds[1] += 1.0 if rew["solved"] else 0.0
            ds[2] += float(rew["total_reward"])
            node_credits = compute_tree_node_credits(rep, jepa_step_scores=jmap, macro_step_scores=mmap)
            for occ, nc in node_credits.items():
                psmi = nc.get("product") or ""
                if psmi:
                    anchor_vals.setdefault(psmi, []).append(float(nc["node_value"]))
            by_target.setdefault(base_tid, []).append((rep, conv_items, failed_or_branches, rew, node_credits, tmap))
            # Auto-collect suspect training reactions from ALL ranks for E-Critic v3 Self-Evolution
            rxn_by_occ = {str(r.get("occurrence", str(i))): r for i, r in enumerate(rep.get("reactions") or [])}
            for occ, nc in node_credits.items():
                sj, sm = nc.get("step_jepa"), nc.get("step_macro")
                if sj is not None and sm is not None and sj >= 0.65 and sm < 0.45 and nc.get("chemo_penalty", 0.0) == 0.0:
                    rx = rxn_by_occ.get(occ)
                    if rx:
                        local_suspects.append({
                            "round": rnd,
                            "product": rx.get("product"),
                            "precursors": rx.get("precursors"),
                            "step_jepa": sj,
                            "step_macro": sm,
                        })

        # Score native endpoint rollouts cleanly via EndpointOutcomeReward (supports open-shell 1e- & R/S!)
        ep_by_target: dict[str, list[tuple[dict, list[dict], float, bool]]] = {}
        ep_scorer = EndpointOutcomeReward(mode=protocol_state.electron_mode)
        for rec_ep, full_msgs, precs, _raw_txt in endpoint_rollouts:
            tid_ep = str(rec_ep.get("task_id") or rec_ep.get("target") or "")
            dom_ep = str(rec_ep.get("domain") or "elementary_1e_2e")
            gold_reactants = str(rec_ep.get("reactants_smiles") or "").strip()
            ep_scorer.allow_external_set = bool(rec_ep.get("allow_external_set", False))
            ep_res = ep_scorer.score_precursor_set(
                predicted_precursors=precs,
                target_reactants_smiles=gold_reactants,
            )
            ep_r = float(ep_res.total_reward)
            ep_ok = bool(ep_res.stereo_match and ep_res.topology_match)
            endpoint_terms_local += 1
            endpoint_rew_sum_local += ep_r
            if ep_ok:
                endpoint_solved_local += 1
            ds = local_domain_stats.setdefault(dom_ep, [0.0, 0.0, 0.0])
            ds[0] += 1.0
            ds[1] += 1.0 if ep_ok else 0.0
            ds[2] += ep_r
            ep_by_target.setdefault(tid_ep, []).append((rec_ep, full_msgs, ep_r, ep_ok))
        gathered_suspects: list[list[dict]] = [None for _ in range(world)]
        dist.all_gather_object(gathered_suspects, local_suspects)
        if rank == 0:
            with (args.out_dir / "suspect_reactions.jsonl").open("a", encoding="utf-8") as sf:
                for sub in gathered_suspects:
                    for item in (sub or []):
                        sf.write(json.dumps(item) + "\n")
        anchor_mean = {k: (sum(v) / len(v)) for k, v in anchor_vals.items() if len(v) >= 2}

        optimizer.zero_grad(set_to_none=True)
        loss_terms = 0
        opsd_terms = 0
        opsd_kl_sum = 0.0
        sum_rew, n_closed, n_conv, n_tot = 0.0, 0, 0, 0
        sum_lls, sum_ae, sum_chemo, sum_jgate, sum_mgate, sum_stereo = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_clean_subtrees = 0
        pg_queue: list[tuple[list[dict], list[float], float, bool]] = []
        opsd_queue: list[tuple[list[dict], list[dict], float]] = []
        # Use DDP no_sync() across variable micro-batches per rank to guarantee zero NCCL deadlock!
        with ddp_model.no_sync():
            for base_tid, items in by_target.items():
                # Optional Sibling-Branch Diversity Bonus + CoT Conciseness Bonus (for AND-OR proposal policies)
                if args.diversity_bonus > 0.0 or args.concise_bonus > 0.0:
                    root_sig_counts: dict[tuple[str, ...], int] = {}
                    for rep_i, _, _, rew_i, _, _ in items:
                        if rew_i.get("closed") and float(rew_i.get("chemo_penalty", 0.0)) < 0.15:
                            rxns_i = rep_i.get("reactions") or []
                            if rxns_i:
                                sig_i = tuple(sorted(rxns_i[0].get("precursors") or []))
                                root_sig_counts[sig_i] = root_sig_counts.get(sig_i, 0) + 1
                    for rep_i, _, _, rew_i, _, _ in items:
                        if rew_i.get("closed") and float(rew_i.get("chemo_penalty", 0.0)) < 0.15:
                            bonus = 0.0
                            if args.diversity_bonus > 0.0:
                                rxns_i = rep_i.get("reactions") or []
                                if rxns_i:
                                    sig_i = tuple(sorted(rxns_i[0].get("precursors") or []))
                                    cnt_i = max(1, root_sig_counts.get(sig_i, 1))
                                    bonus += float(args.diversity_bonus) / math.sqrt(cnt_i)
                            if args.concise_bonus > 0.0:
                                cot_i = float((rep_i.get("fast_v3_stats") or {}).get("cot_steps", 24))
                                bonus += float(args.concise_bonus) * max(0.0, min(1.0, (24.0 - cot_i) / 16.0))
                            rew_i["total_reward"] = float(rew_i["total_reward"]) + bonus

                rews = [x[3]["total_reward"] for x in items]
                mean_r = sum(rews) / max(1, len(rews))
                all_nvs = [
                    float(nc["node_value"])
                    for _, _, _, _, ncs, _ in items
                    for nc in ncs.values()
                ]
                group_mean_nv = (sum(all_nvs) / len(all_nvs)) if all_nvs else 0.0
                for rep, conv_items, failed_or_branches, rew, node_credits, tmap in items:
                    n_tot += 1
                    sum_rew += rew["total_reward"]
                    if rew["closed"]:
                        n_closed += 1
                        sum_lls += float(rew.get("lls", 0))
                        sum_ae += float(rew.get("atom_economy", 0.0))
                        sum_chemo += float(rew.get("chemo_penalty", 0.0))
                        sum_jgate += float(rew.get("jepa_gate", 1.0))
                        sum_mgate += float(rew.get("macro_gate", 1.0))
                        sum_stereo += float(rew.get("stereo_factor", 1.0))
                    if rew["convergent"]:
                        n_conv += 1
                    n_clean_subtrees += sum(1 for nc in node_credits.values() if nc.get("eligible_for_opsd"))

                    adv_route = rew["total_reward"] - mean_r
                    # Bilevel AND-OR Tree RL: Outer Synthesis AND-OR + Inner ReFIT Micro-AND turn attribution!
                    for occ, prod_smi, msgs in conv_items[: args.max_macro_reactions]:
                        nc = node_credits.get(occ)
                        if nc is not None:
                            nv = float(nc["node_value"])
                            a_ref = anchor_mean.get(prod_smi, group_mean_nv)
                            adv_anchor = nv - a_ref
                            adv_node = 0.50 * adv_route + 0.50 * adv_anchor
                            if nc["subtree_closed"] and not nc["is_bottleneck"] and not rew["closed"]:
                                adv_node = max(adv_node, max(0.05, adv_anchor))
                            if nc["is_bottleneck"]:
                                adv_node = min(adv_node, -0.35)
                        else:
                            adv_node = min(adv_route, -0.15)
                        adv_node = max(-2.0, min(2.0, float(adv_node)))

                        # Inner Micro-AND: build per-assistant-turn advantage vector from elementary flow JEPA scores!
                        n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
                        if n_asst == 0:
                            continue
                        ev_scores = tmap.get(occ) or {}
                        mean_ev = (sum(ev_scores.values()) / len(ev_scores)) if ev_scores else None
                        turn_advs = []
                        for a_ord in range(n_asst):
                            if a_ord in ev_scores and mean_ev is not None:
                                s_ev = ev_scores[a_ord]
                                a_t = 0.50 * adv_node + 0.50 * (s_ev - mean_ev)
                                if s_ev < 0.12:
                                    a_t = min(a_t, -0.40)  # Micro-AND localized penalty on bad elementary flow turn!
                                elif s_ev >= 0.40 and nc is not None and nc["is_bottleneck"]:
                                    a_t = max(0.0, a_t)    # Shield good flow turns from sibling bad flow turn!
                                turn_advs.append(max(-2.0, min(2.0, float(a_t))))
                            else:
                                turn_advs.append(adv_node)

                        if any(abs(a) >= 1e-4 for a in turn_advs):
                            pg_queue.append((msgs, turn_advs, 1.0 / max(1, len(items)), bool(has_kl_ref)))

                    # Inner Micro-OR: localized negative gradient ONLY when group has positive signal & controlled by Agent
                    group_has_positive = any(
                        bool(x[3].get("closed")) or float(x[3].get("total_reward", 0.0)) > 0.05
                        for x in items
                    )
                    if group_has_positive and live_failed_or_weight > 1e-4:
                        for err_msgs in failed_or_branches[:2]:
                            n_ea = sum(1 for m in err_msgs if m.get("role") == "assistant")
                            if n_ea == 0:
                                continue
                            ea_advs = [0.0] * (n_ea - 1) + [-float(live_failed_or_weight)]
                            pg_queue.append((err_msgs, ea_advs, 1.0 / max(1, len(items)), False))

                    # Verified-Gated Subtree OPSD (OPDVR): distill clean closed subtrees, block dirty steps!
                    if args.opsd_alpha > 0.0 and conv_items:
                        thint = teacher_hints.get(rep.get("root", ""))
                        for s_msgs, t_msgs in _build_opsd_pairs(conv_items, rep, node_credits, teacher_hint=thint)[:3]:
                            opsd_queue.append((s_msgs, t_msgs, 1.0 / max(1, len(items))))

            # Pure group-relative GRPO + annealed online teacher-anchor for unified 1e-/2e- & chiral endpoints
            for _tid_ep, ep_items in ep_by_target.items():
                ep_rews = [x[2] for x in ep_items]
                ep_mean = sum(ep_rews) / max(1, len(ep_rews))
                ep_var = sum((r - ep_mean) ** 2 for r in ep_rews) / max(1, len(ep_rews))
                ep_std = max(0.05, math.sqrt(ep_var))
                group_solved = any(x[3] for x in ep_items)
                inv_g = 1.0 / max(1, len(ep_items))
                for _rec_ep, full_msgs, ep_r, _ep_ok in ep_items:
                    adv_ep = max(-2.0, min(2.0, (ep_r - ep_mean) / ep_std))
                    if abs(adv_ep) >= 1e-4:
                        pg_queue.append((full_msgs, [adv_ep], inv_g, bool(has_kl_ref), False))
                # Annealed online SFT anchor when endpoint group has 0 exact solves (eliminates 1e-/AHO cold-start!)
                if not group_solved and float(protocol_state.anchor_weight) > 1e-4 and ep_items:
                    rec0 = ep_items[0][0]
                    if str(rec0.get("reactants_smiles") or "").strip():
                        t_msgs = build_endpoint_teacher_messages(rec0)
                        pg_queue.append((t_msgs, [float(protocol_state.anchor_weight)], 1.0, False, False))

            # Length-sorted micro-batched PG + entropy + exact KL backward (2.5-3x faster Tensor Cores!)
            if pg_queue:
                pg_queue.sort(key=lambda x: sum(len(str(m.get("content") or "")) for m in x[0]))
                mbs = max(1, int(args.train_micro_batch_size))
                for qi in range(0, len(pg_queue), mbs):
                    chunk = pg_queue[qi : qi + mbs]
                    b_loss, b_cnt = _assistant_weighted_pg_loss_batch(
                        ddp_model,
                        tokenizer,
                        chunk,
                        device,
                        entropy_alpha=float(live_entropy_alpha),
                        kl_beta=(float(live_kl_beta) if has_kl_ref else 0.0),
                        ref_model=(ddp_model.module if has_kl_ref else None),
                    )
                    if b_loss is not None and torch.isfinite(b_loss):
                        b_loss.backward()
                        loss_terms += b_cnt

            for s_msgs, t_msgs, inv_scale in opsd_queue:
                kl_loss = _opsd_reverse_kl_loss(ddp_model, ddp_model.module, tokenizer, s_msgs, t_msgs, device)
                if kl_loss is not None and torch.isfinite(kl_loss):
                    (args.opsd_alpha * kl_loss * inv_scale).backward()
                    opsd_kl_sum += float(kl_loss.detach().item())
                    opsd_terms += 1
                    loss_terms += 1

        # Explicit flattened all_reduce over trainable LoRA grads so ALL ranks synchronize identically (fixes no_sync DDP bug!)
        trainable = [p for p in ddp_model.module.parameters() if p.requires_grad]
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in trainable]
        flat_grads = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat_grads, op=dist.ReduceOp.AVG)
        for p, g in zip(trainable, torch._utils._unflatten_dense_tensors(flat_grads, grads)):
            p.grad = g
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        optimizer.step()
        t_round_tot = time.time() - t_rnd

        gathered_dom: list[dict] = [None for _ in range(world)]
        dist.all_gather_object(gathered_dom, local_domain_stats)
        merged_domain_metrics: dict[str, dict] = {}
        if rank == 0:
            agg_d: dict[str, list[float]] = {}
            for sub in gathered_dom:
                for dk, vals in (sub or {}).items():
                    cur = agg_d.setdefault(dk, [0.0, 0.0, 0.0])
                    cur[0] += float(vals[0]); cur[1] += float(vals[1]); cur[2] += float(vals[2])
            for dk, (dn, ds_ok, d_rsum) in sorted(agg_d.items()):
                merged_domain_metrics[dk] = {
                    "n": int(dn),
                    "solved": int(ds_ok),
                    "solve_rate_pct": round(100.0 * ds_ok / max(1.0, dn), 2),
                    "mean_reward": round(d_rsum / max(1.0, dn), 4),
                }

        stats_t = torch.tensor(
            [
                sum_rew, float(n_closed), float(n_conv), float(n_tot),
                sum_lls, sum_ae, sum_chemo, opsd_kl_sum,
                float(opsd_terms), float(loss_terms),
                sum_jgate, sum_stereo, float(n_clean_subtrees), sum_mgate,
                float(endpoint_terms_local), float(endpoint_rew_sum_local), float(endpoint_solved_local),
            ],
            device=device,
        )
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
        if rank == 0:
            tot = max(1.0, stats_t[3].item())
            closed_cnt = max(1.0, stats_t[1].item())
            opsd_cnt = max(1.0, stats_t[8].item())
            rec = {
                "round": rnd,
                "total_rounds": args.rounds,
                "mean_reward": round(stats_t[0].item() / tot, 4),
                "closed": int(stats_t[1].item()),
                "total_episodes": int(tot),
                "closed_rate_pct": round(100.0 * stats_t[1].item() / tot, 2),
                "convergent_count": int(stats_t[2].item()),
                "clean_subtrees": int(stats_t[12].item()),
                "mean_lls_closed": round(stats_t[4].item() / closed_cnt, 2) if stats_t[1].item() > 0 else 0.0,
                "mean_atom_econ_closed": round(stats_t[5].item() / closed_cnt, 3) if stats_t[1].item() > 0 else 0.0,
                "mean_chemo_pen_closed": round(stats_t[6].item() / closed_cnt, 4) if stats_t[1].item() > 0 else 0.0,
                "mean_jepa_gate_closed": round(stats_t[10].item() / closed_cnt, 4) if stats_t[1].item() > 0 else 0.0,
                "mean_macro_gate_closed": round(stats_t[13].item() / closed_cnt, 4) if stats_t[1].item() > 0 else 0.0,
                "mean_stereo_closed": round(stats_t[11].item() / closed_cnt, 3) if stats_t[1].item() > 0 else 0.0,
                "opsd_kl": round(stats_t[7].item() / opsd_cnt, 4) if stats_t[8].item() > 0 else 0.0,
                "opsd_terms": int(stats_t[8].item()),
                "loss_terms": int(stats_t[9].item()),
                "grad_norm": round(grad_norm, 4),
                "kl_beta": round(float(live_kl_beta), 4),
                "entropy_alpha": round(float(live_entropy_alpha), 5),
                "lr": float(live_lr),
                "failed_or_weight": round(float(live_failed_or_weight), 3),
                "ctrl_regime": ctrl_regime,
                "rollback_count": int(rollback_count),
                "electron_mode": protocol_state.electron_mode.value,
                "anchor_weight": round(float(protocol_state.anchor_weight), 4),
                "domain_weights": dict(protocol_state.domain_weights),
                "endpoint_terms": int(stats_t[14].item()),
                "mean_endpoint_reward": round(stats_t[15].item() / max(1.0, stats_t[14].item()), 4) if stats_t[14].item() > 0 else 0.0,
                "endpoint_solve_rate_pct": round(100.0 * stats_t[16].item() / max(1.0, stats_t[14].item()), 2) if stats_t[14].item() > 0 else 0.0,
                "domain_metrics": merged_domain_metrics,
                "rollout_seconds": round(t_rollout, 1),
                "jepa_seconds": round(t_jepa, 2),
                "macro_seconds": round(t_macro, 2),
                "round_seconds": round(t_round_tot, 1),
                "elapsed_seconds": round(time.time() - t0, 1),
            }
            with (args.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"RL round {rnd}/{args.rounds} | rew={rec['mean_reward']:.4f} | "
                f"closed={rec['closed']}/{rec['total_episodes']} ({rec['closed_rate_pct']:.1f}%) | "
                f"conv={rec['convergent_count']} | sub={rec['clean_subtrees']} | "
                f"lls={rec['mean_lls_closed']:.2f} | chemo={rec['mean_chemo_pen_closed']:.2f} | "
                f"jgate={rec['mean_jepa_gate_closed']:.2f} | mgate={rec['mean_macro_gate_closed']:.2f} | "
                f"opsd_kl={rec['opsd_kl']:.4f} ({rec['opsd_terms']}) | "
                f"gnorm={rec['grad_norm']:.2f} | {rec['round_seconds']:.0f}s (roll={rec['rollout_seconds']:.0f}s, jepa={rec['jepa_seconds']:.1f}s, mac={rec['macro_seconds']:.1f}s)",
                flush=True,
            )
            if rnd % args.save_every == 0 or rnd == args.rounds:
                ckpt = args.out_dir / f"round-{rnd:06d}"
                tstate = {
                    "run_id": run_id,
                    "round": rnd,
                    "kl_beta": live_kl_beta,
                    "entropy_alpha": live_entropy_alpha,
                    "lr": live_lr,
                    "failed_or_weight": live_failed_or_weight,
                    "electron_mode": protocol_state.electron_mode.value,
                    "anchor_weight": protocol_state.anchor_weight,
                    "domain_weights": dict(protocol_state.domain_weights),
                }
                if args.no_async_save or rnd == args.rounds:
                    if save_thread is not None:
                        save_thread.join()
                        save_thread = None
                    tmp_ckpt = args.out_dir / f"round-{rnd:06d}.tmp"
                    shutil.rmtree(tmp_ckpt, ignore_errors=True)
                    ddp_model.module.set_adapter("default")
                    ddp_model.module.save_pretrained(str(tmp_ckpt), selected_adapters=["default"])
                    tokenizer.save_pretrained(str(tmp_ckpt))
                    if ckpt.exists():
                        shutil.rmtree(ckpt, ignore_errors=True)
                    os.replace(tmp_ckpt, ckpt)
                    atomic_write_json(args.out_dir / "progress.json", rec)
                    atomic_write_json(trainer_state_path, tstate)
                else:
                    if save_thread is not None:
                        save_thread.join()
                    stage_dir = Path(f"/dev/shm/refitpo_ckpt_r{rnd:06d}_{os.getpid()}")
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    ddp_model.module.set_adapter("default")
                    ddp_model.module.save_pretrained(str(stage_dir), selected_adapters=["default"])
                    tokenizer.save_pretrained(str(stage_dir))
                    def _bg_copy(src: Path, dst: Path, rec_obj: dict, ts_obj: dict, out_root: Path):
                        try:
                            tmp_dst = out_root / f"{dst.name}.tmp"
                            shutil.rmtree(tmp_dst, ignore_errors=True)
                            shutil.copytree(src, tmp_dst)
                            if dst.exists():
                                shutil.rmtree(dst, ignore_errors=True)
                            os.replace(tmp_dst, dst)
                            atomic_write_json(out_root / "progress.json", rec_obj)
                            atomic_write_json(out_root / "trainer_state.json", ts_obj)
                        except Exception as exc:
                            print(f"[Async Save ERROR] {dst}: {exc!r}", flush=True)
                        finally:
                            shutil.rmtree(src, ignore_errors=True)
                    save_thread = threading.Thread(target=_bg_copy, args=(stage_dir, ckpt, dict(rec), dict(tstate), args.out_dir), daemon=False)
                    save_thread.start()

        # Track best healthy in-memory LoRA snapshot across all ranks in lockstep
        save_best_flag = torch.tensor([0], dtype=torch.long, device=device)
        if rank == 0:
            recent_round_recs.append(rec)
            recent_round_recs = recent_round_recs[-8:]
            if float(rec["closed_rate_pct"]) >= 8.0:
                h_score = float(rec["closed_rate_pct"]) * (0.5 + 0.5 * float(rec["mean_macro_gate_closed"]))
                if h_score >= best_health_score or best_health_round == 0:
                    best_health_score = h_score
                    best_health_round = rnd
                    save_best_flag[0] = 1
        dist.broadcast(save_best_flag, src=0)
        if int(save_best_flag[0].item()) == 1:
            best_healthy_state = {
                k: v.detach().cpu().clone()
                for k, v in ddp_model.module.named_parameters()
                if v.requires_grad
            }

        # Collect unsolved targets in this round across BOTH multi-step trees and native 1e-/AHO endpoints
        for base_tid, items in by_target.items():
            if not any(bool(x[3].get("solved", x[3].get("closed"))) for x in items):
                t_meta = target_meta_by_id.get(base_tid)
                if t_meta and t_meta.get("target"):
                    wave_unsolved_smiles.append(str(t_meta["target"]))
        for _tid_ep, ep_items in ep_by_target.items():
            if ep_items and not any(bool(x[3]) for x in ep_items):
                t_ep = ep_items[0][0].get("target") or ep_items[0][0].get("product_smiles")
                if t_ep:
                    wave_unsolved_smiles.append(str(t_ep))

        # Synchronous Co-Evolution Agent epoch handshake + closed-loop homeostasis & Frontier Deficit actuators
        stop_flag = torch.tensor([0], dtype=torch.long, device=device)
        if args.sync_coevolution_every > 0 and rnd % args.sync_coevolution_every == 0:
            gathered_unsolved: list[list[str]] = [None for _ in range(world)]
            dist.all_gather_object(gathered_unsolved, wave_unsolved_smiles)
            wave_unsolved_smiles = []
            ctrl_payload = [None]
            if rank == 0:
                flat_unsolved = sorted({s for sub in gathered_unsolved for s in (sub or []) if s})
                atomic_write_json(
                    args.out_dir / "unsolved_targets_wave.json",
                    {"run_id": run_id, "round": rnd, "unsolved_smiles": flat_unsolved},
                )
                cur_ctrl = {
                    "kl_beta": live_kl_beta,
                    "entropy_alpha": live_entropy_alpha,
                    "lr": live_lr,
                    "failed_or_weight": live_failed_or_weight,
                    "best_health_round": best_health_round,
                }
                req_path = args.out_dir / "coevolution_sync_req.json"
                ack_path = args.out_dir / "coevolution_sync_ack.json"
                atomic_write_json(
                    req_path,
                    {
                        "run_id": run_id,
                        "round": rnd,
                        "timestamp": time.time(),
                        "training_control": cur_ctrl,
                    },
                )
                got_ack = None
                t_wait = time.time()
                while time.time() - t_wait < float(args.sync_coevolution_timeout):
                    if ack_path.exists():
                        try:
                            ack = json.loads(ack_path.read_text(encoding="utf-8"))
                            ack_rnd = int(ack.get("round", -1))
                            ack_run = str(ack.get("run_id", ""))
                            if ack_rnd == rnd and (not ack_run or ack_run == run_id):
                                got_ack = ack
                                break
                        except Exception:
                            pass
                    time.sleep(2.0)
                if got_ack is None:
                    # Non-destructive run-local homeostasis fallback (never blindly rollback or crush LR!)
                    try:
                        from retro_e.coevolution.daemon import _compute_safe_homeostasis
                        fb_dec, fb_reg, fb_ctrl = _compute_safe_homeostasis(recent_round_recs, cur_ctrl)
                    except Exception:
                        fb_dec, fb_reg, fb_ctrl = "CONTINUE", "FALLBACK_HOLD", cur_ctrl
                    got_ack = {
                        "run_id": run_id,
                        "round": rnd,
                        "decision": fb_dec,
                        "regime": f"{fb_reg}_LOCAL_FB",
                        "training_control": fb_ctrl,
                    }
                    print(f"[Sync Co-Evolution] Daemon timeout at round {rnd}; applied local homeostasis fallback: {got_ack}", flush=True)
                ctrl_payload[0] = got_ack
            dist.broadcast_object_list(ctrl_payload, src=0)
            ack_obj = ctrl_payload[0] or {}
            dec = str(ack_obj.get("decision", "CONTINUE")).upper()
            ctrl_regime = str(ack_obj.get("regime", ctrl_regime))
            tctrl = ack_obj.get("training_control") or {}
            if "kl_beta" in tctrl:
                live_kl_beta = max(0.01, min(0.08, float(tctrl["kl_beta"])))
            if "entropy_alpha" in tctrl:
                live_entropy_alpha = max(0.002, min(0.02, float(tctrl["entropy_alpha"])))
            if "lr" in tctrl:
                live_lr = max(2.0e-7, min(3.0e-6, float(tctrl["lr"])))
                for pg in optimizer.param_groups:
                    pg["lr"] = live_lr
            if "failed_or_weight" in tctrl:
                live_failed_or_weight = max(0.0, min(0.30, float(tctrl["failed_or_weight"])))
            protocol_state.update_from_ack(ack_obj)
            if rank == 0 and ("domain_weights" in ack_obj or "electron_mode" in ack_obj):
                print(
                    f"[Retro-E Stage-2i Protocol] Reloaded wave R{rnd}: mode={protocol_state.electron_mode.value} "
                    f"anchor={protocol_state.anchor_weight:.4f} weights={protocol_state.domain_weights}",
                    flush=True,
                )

            if dec == "ROLLBACK_AND_RELAX" and best_healthy_state:
                with torch.no_grad():
                    for k, v in ddp_model.module.named_parameters():
                        if k in best_healthy_state:
                            v.copy_(best_healthy_state[k].to(device=v.device, dtype=v.dtype))
                optimizer.state.clear()
                rollback_count += 1
                if rank == 0:
                    print(
                        f"[Co-Evolution Control] ROLLBACK_AND_RELAX executed at round {rnd} -> restored healthy round {best_health_round} "
                        f"(lr={live_lr:.2e}, ent={live_entropy_alpha:.4f}, kl={live_kl_beta:.3f}, for_w={live_failed_or_weight:.2f})",
                        flush=True,
                    )

            if (bool(tctrl.get("refresh_kl_ref")) or dec == "ROLLBACK_AND_RELAX") and has_kl_ref:
                with torch.no_grad():
                    p_dict = dict(ddp_model.module.named_parameters())
                    for k, v in p_dict.items():
                        if ".default." in k:
                            rk = k.replace(".default.", ".sft_ref.")
                            if rk in p_dict:
                                p_dict[rk].copy_(v.detach())
                if rank == 0:
                    print(f"[Co-Evolution Control] Refreshed sft_ref KL anchor to current healthy policy at round {rnd}.", flush=True)

            if dec == "CONVERGED_STOP":
                stop_flag[0] = 1
        dist.barrier()
        if int(stop_flag[0].item()) == 1:
            if rank == 0:
                print(f"[Sync Co-Evolution] CONVERGED_STOP received at round {rnd}; finalizing.", flush=True)
            break

    if rank == 0 and save_thread is not None:
        save_thread.join()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
