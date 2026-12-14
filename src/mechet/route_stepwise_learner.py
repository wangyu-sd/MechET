"""Clipped slate policy gradient with separate local and observed-branch terms."""
from collections import Counter
import math

from .route_stepwise import historical_advantages


def joint_clipped_loss(log_ratios, advantage, clip):
    import torch
    log_ratio = torch.stack(log_ratios).sum()
    # The finite bound also protects BF16/full-vs-cached outliers.
    ratio = log_ratio.clamp(-20., 20.).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def learner_slates(groups, spec):
    for (report,) in groups:
        closed = (report["status"] == "stock_solved" and
                  report["reward_evidence"].get("structural_stock_closed", False))
        for slate in report["stepwise"]["slates"]:
            candidates = slate["candidates"]
            valid = {i: c for i, c in enumerate(candidates)
                     if not c["censored"] and c["generated_token_ids"]}
            if not valid:
                continue
            values = {c["action_key"]: c["local_score"] for c in valid.values()}
            baseline = sum(values.values()) / len(values)
            multiplicity = Counter(c["action_key"] for c in valid.values())
            outcomes = slate["outcomes"]
            history = historical_advantages(outcomes) if closed else {}
            route_credit = 0.
            if len(valid) == 4 and slate["selections"]:
                # Reward the observed selected path through this slate. With a
                # frozen selector its logged conditional factor cancels in
                # the policy ratio. An unsuccessful sibling is a separate
                # observed action contrast, never an imputed four-way return.
                if closed and "closed" in outcomes.values():
                    route_credit = 1. - spec["route_baseline"]
                elif set(outcomes.values()) == {"failed"}:
                    route_credit = -spec["route_baseline"]
            rows = [(c, (c["local_score"] - baseline) / multiplicity[c["action_key"]],
                     history.get(i, 0.)) for i, c in valid.items()]
            yield rows, route_credit


def optimize_stepwise(actor, reference, optimizer, groups, cfg):
    import torch
    import torch.distributed as dist
    from scripts.pr96_earho_contract import synchronize_gradients, token_logps_batch
    from .route_policy_objective import action_loss
    from .route_precision import precision_mode
    from .route_training_memory import checkpointed_policy_forward

    spec = cfg["stepwise"]
    device = next(actor.parameters()).device
    active = dist.is_initialized() and not cfg.get("single_role_learner")
    errors = [None] * (dist.get_world_size() if active else 1)
    from .route_adaptive_credit import adaptive_slates,batch_slates
    adaptive = bool(cfg.get("adaptive_population"))
    error = None
    try:
        entries = list(adaptive_slates(groups,spec) if adaptive else learner_slates(groups,spec))
    except Exception as exc:
        import traceback
        error = traceback.format_exception(exc)
        entries = []
    if active:
        dist.all_gather_object(errors,error)
    else:
        errors[0] = error
    if any(errors):
        raise RuntimeError(f"slate construction failed: {errors}")
    count = torch.tensor(len(entries), device=device, dtype=torch.int64)
    if active:
        dist.all_reduce(count)
    denominator = count.item()
    stats = dict(algorithm=("adaptive_finish_refit_po_v1" if adaptive else "stepwise_k4_refit_po_v1"),
                 k1_process_slates=0, global_policy_groups=denominator,
                 policy_groups=len(entries), optimizer_updated=False, sampled_action_records=0,
                 policy_tokens=0, effective_local_slates=0, route_credit_slates=0,
                 historical_comparison_slates=0, pg_loss=0., reference_kl=0.,
                 joint_route_pg_loss=0., historical_pg_loss=0., max_behavior_logprob_drift=0.)
    if not denominator:
        return stats
    optimizer.zero_grad(set_to_none=True)
    actor.eval()
    reference.eval()
    precision = precision_mode(cfg)
    loss_norm = cfg["loss_token_normalizer"] * 4 * denominator
    error = None
    try:
        with checkpointed_policy_forward(actor, cfg):
            for batch in batch_slates(entries,cfg["loss_batch_size"],cfg["training_max_padded_tokens"]):
                pairs = [(c["prompt_token_ids"],c["generated_token_ids"]) for rows,_ in batch for c,_,_ in rows]
                with torch.no_grad():
                    refs_all = token_logps_batch(reference,pairs,cfg["pad_token_id"],precision=precision)
                news_all = token_logps_batch(actor,pairs,cfg["pad_token_id"],precision=precision)
                total = news_all[0].float().sum()*0.
                offset = 0
                for rows,route_credit in batch:
                    end = offset+len(rows)
                    news,refs = news_all[offset:end],refs_all[offset:end]
                    offset = end
                    stats["k1_process_slates"] += len(rows)==1 and route_credit!=0
                    log_ratios = []
                    stats["effective_local_slates"] += any(local != 0 for _, local, _ in rows)
                    stats["historical_comparison_slates"] += any(hist != 0 for _, _, hist in rows)
                    loss = news[0].float().sum() * 0.
                    for new, ref, (candidate, local, history) in zip(news, refs, rows, strict=True):
                        new, ref = new.float(), ref.float()
                        old = torch.tensor(candidate["behavior_logprobs"], device=device, dtype=torch.float32)
                        if any(not math.isfinite(v) or v > 0 for v in candidate["behavior_logprobs"]):
                            raise ValueError("invalid native K4 behavior probability")
                        delta = new - old
                        log_ratios.append(delta.sum())
                        values = action_loss(new, old, ref, local, clip=cfg["clip_epsilon"],
                                             beta=cfg["kl_beta"], normalizer=loss_norm)
                        loss = loss + values["total"]
                        stats["pg_loss"] += values["pg"].detach().item()
                        stats["reference_kl"] += values["kl"].detach().item()
                        if history:
                            branch = action_loss(new, old, ref, history, clip=cfg["clip_epsilon"],
                                                 beta=0., normalizer=loss_norm)["pg"] * spec["history_weight"]
                            loss = loss + branch
                            stats["historical_pg_loss"] += branch.detach().item()
                        stats["sampled_action_records"] += 1
                        stats["policy_tokens"] += new.numel()
                        stats["max_behavior_logprob_drift"] = max(
                            stats["max_behavior_logprob_drift"], delta.detach().abs().max().item())
                    if route_credit:
                        route = (joint_clipped_loss(log_ratios, route_credit, cfg["clip_epsilon"]) *
                                 spec["route_weight"] / denominator)
                        loss = loss + route
                        stats["joint_route_pg_loss"] += route.detach().item()
                        stats["route_credit_slates"] += 1
                    total = total+loss
                if not torch.isfinite(total):
                    raise ValueError("nonfinite adaptive slate loss")
                total.backward()
    except Exception as exc:
        import traceback
        error = traceback.format_exception(exc)
    if active:
        dist.all_gather_object(errors, error)
    else:
        errors[0] = error
    if any(errors):
        raise RuntimeError(f"K4 learner failed: {errors}")
    if active:
        synchronize_gradients(actor, 1.)
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in actor.parameters() if p.requires_grad], cfg["max_grad_norm"])
    if not torch.isfinite(norm):
        raise ValueError("nonfinite K4 actor gradient")
    optimizer.step()
    stats.update(optimizer_updated=True, grad_norm=norm.item())
    return stats
