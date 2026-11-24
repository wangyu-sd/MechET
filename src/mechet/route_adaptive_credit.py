"""Build current-actor adaptive slate advantages from genuine observed actions."""
from collections import Counter,defaultdict
import math

from .route_stepwise import historical_advantages


def process_returns(stepwise, spec):
    values, previous = defaultdict(float), {}
    neural = 0.
    for event in stepwise["finish_events"]:
        for request, reward in event["receipt_rewards"]:
            values[request] += reward
    for slate in stepwise["slates"]:
        for selection in slate["selections"]:
            i = selection["index"]
            candidate = slate["candidates"][i]
            request = candidate["request_id"]
            previous[request] = selection["previous_in_reaction"]
            if candidate["teacher_score"] is not None:
                reward = candidate["teacher_score"] * spec["neural_reward"]
                room = max(0., spec["max_neural_reward"]-neural)
                bounded = min(room,abs(reward))
                neural += bounded
                values[request] += math.copysign(bounded,reward)
    returns = defaultdict(float, values)
    # Keep genuine reactions on abandoned branches. Every contributor follows
    # only its actually executed prefix, stopping at the reaction boundary.
    for request,reward in values.items():
        parent = previous.get(request)
        while parent is not None:
            returns[parent] += reward
            parent = previous.get(parent)
    return returns


def mechanism_gate(stepwise, spec):
    """Bottleneck bidirectional/forward PR18 gate: blocks low-quality stock shortcuts."""
    sel = set(stepwise.get("selected_path") or [])
    scores = []
    for slate in stepwise.get("slates") or []:
        for c in slate.get("candidates") or []:
            if c.get("request_id") not in sel:
                continue
            bidir = c.get("teacher_score")
            fwd = (c.get("teacher_z") or {}).get("chemical_forward")
            if bidir is not None:
                scores.append(float(bidir))
            if fwd is not None:
                scores.append(float(fwd))
    if not scores:
        return 1.0
    worst = min(scores)
    low = float(spec.get("mech_gate_low", -0.50))
    high = float(spec.get("mech_gate_high", 0.10))
    floor = float(spec.get("mech_gate_floor", 0.20))
    if worst >= high:
        return 1.0
    if worst <= low:
        return floor
    return floor + (1.0 - floor) * (worst - low) / max(high - low, 1e-6)


def stereo_gate(report, spec):
    """Penalize ungrounded complete loss of spectator stereocenters across reactions."""
    penalty = float(spec.get("stereo_loss_floor", 0.70))
    reactions = report.get("reactions") or []
    for rxn in reactions:
        prod = str(rxn.get("product") or "")
        precs = [str(p) for p in (rxn.get("precursors") or [])]
        if "@" in prod and not any("@" in p for p in precs):
            return penalty
    return 1.0


def lls_efficiency_factor(report, spec):
    """Favor step economy (short LLS) and convergent trees over long linear detours."""
    reactions = report.get("reactions") or []
    if not reactions:
        return 1.0
    lls = max((str(r.get("occurrence", "0")).count(".") + 1) for r in reactions)
    convergent_bonus = float(spec.get("convergent_bonus", 0.05)) if len(reactions) > lls else 0.0
    decay = float(spec.get("lls_decay", 0.08))
    ref_lls = int(spec.get("lls_ref", 4))
    base = 1.0 / (1.0 + decay * max(0, lls - ref_lls))
    return min(1.10, base + convergent_bonus)


def conflict_multiplier(slate, spec):
    """Apply stronger penalty on ROUTE_CYCLE and repeated same-state rejections."""
    mult = float(spec.get("cycle_penalty_multiplier", 2.5))
    cands = slate.get("candidates") or []
    has_cycle = any("ROUTE_CYCLE" in str(c.get("error") or "") for c in cands)
    has_repeat = any(c.get("duplicate_of") is not None and not c.get("accepted") for c in cands)
    return mult if (has_cycle or has_repeat) else 1.0


def adaptive_slates(groups, spec):
    v2 = bool(spec.get("planning_reward_v2"))
    for (report,) in groups:
        stepwise = report["stepwise"]
        selected_final = set(stepwise["selected_path"])
        root_closed = (stepwise["lane"]=="full" and report["status"]=="stock_solved"
                       and report["reward_evidence"].get("structural_stock_closed",False))
        process = process_returns(stepwise,spec)
        omit_route = report["status"] in ("already_stock","protected_censored")
        terminal_value = 1.0
        if v2 and root_closed:
            g_mech = mechanism_gate(stepwise, spec)
            g_stereo = stereo_gate(report, spec)
            phi_lls = lls_efficiency_factor(report, spec)
            verif_bonus = float(spec.get("verified_closure_bonus", 0.20)) if report["reward_evidence"].get("verified_stock_closed") else 0.0
            terminal_value = min(1.20, g_mech * g_stereo * phi_lls + verif_bonus)
        for slate in stepwise["slates"]:
            candidates = slate["candidates"]
            valid = {i:c for i,c in enumerate(candidates)
                     if not c["censored"] and c["generated_token_ids"]}
            if not valid:
                continue
            values = {c["action_key"]:c["local_score"] for c in valid.values()}
            center = sum(values.values())/len(values)
            multiplicity = Counter(c["action_key"] for c in valid.values())
            outcomes = slate["outcomes"]
            contrast = historical_advantages(outcomes)
            comp = [(candidate, (candidate["local_score"]-center)/multiplicity[candidate["action_key"]],
                     contrast.get(i,0.)) for i,candidate in valid.items()]
            total = 0.
            if len(valid)==len(candidates):
                selections = slate["selections"]
                total = sum(process[s["request_id"]] for s in selections)
                if not omit_route:
                    if slate["failure_leaf"]:
                        cm = conflict_multiplier(slate, spec) if v2 else 1.0
                        total -= spec["rejection_penalty"] * cm
                    if root_closed and any(s["request_id"] in selected_final for s in selections):
                        total += terminal_value - spec["route_baseline"]
                    elif set(outcomes.values())=={"failed"} and selections:
                        total -= spec["route_baseline"]
            yield comp,total


def batch_slates(entries, size, capacity):
    # Keep similarly sized sequences together.  The loss is still normalized
    # over the complete 128-target optimizer unit; this only removes padding
    # and Python/CUDA launch overhead from the physical forwards.
    def item_width(item):
        slate,_ = item
        return max(len(c["prompt_token_ids"])+len(c["generated_token_ids"])
                   for c,_,_ in slate)
    batch = []
    padded_width = rows = 0
    for item in sorted(entries,key=item_width,reverse=True):
        slate,_ = item
        max_length = max(len(c["prompt_token_ids"])+len(c["generated_token_ids"]) for c,_,_ in slate)
        if batch and (rows+len(slate)>size or max(padded_width,max_length)*(rows+len(slate))>capacity):
            yield batch
            batch = []
            padded_width = rows = 0
        batch.append(item)
        rows += len(slate)
        padded_width = max(padded_width,max_length)
    if batch:
        yield batch
