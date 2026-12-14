"""Same-state K4 collection with executable alternatives and live PR18 scores."""
import json
import math
import random
from pathlib import Path

from .external_route_data import signature
from .natural_language_electron_flow import compile_event_arguments
from .route_action_feedback import semantic_action
from .route_refit import grounded_action_key

K = 4
CENSORED = {"resource_censored", "protected_censored", "budget_exhausted"}


def select_candidate(scores, draw, epsilon, temperature):
    peak = max(scores.values())
    weights = {i: math.exp((v - peak) / temperature) for i, v in scores.items()}
    total = sum(weights.values())
    probabilities = {i: (1 - epsilon) * w / total + epsilon / len(weights)
                     for i, w in weights.items()}
    for index, probability in probabilities.items():
        draw -= probability
        if draw < 0:
            return index, probabilities
    return next(reversed(probabilities)), probabilities


def local_event(record, action):
    if not record["accepted"] or action is None or action["name"] != "apply_electron_flow":
        return None
    try:
        moves = compile_event_arguments(record["state_before"], action["arguments"])
        if 1 <= len(moves) <= 6 and all(move.get("mode") != "BE_DELTA" for move in moves):
            return dict(forward_state=record["state_after"], expected_successor=record["state_before"],
                        retro_moves=moves)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return None


def historical_advantages(outcomes):
    observed = {int(i): float(outcome == "closed") for i, outcome in outcomes.items()
                if outcome in ("closed", "failed")}
    if len(set(observed.values())) < 2:
        return {}
    center = sum(observed.values()) / len(observed)
    return {i: value - center for i, value in observed.items()}


def collect_slate(episode, sampler, teacher, spec, number, journal, restored):
    forks = [episode.fork(f"{episode.uid}/k4-{number}-{i}") for i in range(K)]
    futures = [sampler.submit(fork.next_decision()) for fork in forks]
    receipts = [future.result() for future in futures]
    prompt = receipts[0]["prompt_token_ids"]
    if (any(receipt["prompt_token_ids"] != prompt for receipt in receipts)
            or len({receipt["request_id"] for receipt in receipts}) != K):
        raise ValueError("K4 candidate prompt/receipt binding mismatch")
    key = signature([episode.uid, episode.node.state, episode.current, episode.pending,
                     episode.stock_leaves, [r["request_id"] for r in episode.records], prompt])
    candidates, legal, seen, queries = [], {}, {}, {}
    last_failure = None
    for i, (fork, receipt) in enumerate(zip(forks, receipts, strict=True)):
        censored = bool(receipt.get("resource_error") or receipt.get("truncated"))
        action_key = grounded_action_key(episode.node.state, receipt["raw"]) if not censored else None
        prior = seen.get(action_key)
        if prior is None and not censored:
            seen[action_key] = i
        candidate = dict(receipt, action_key=action_key, duplicate_of=prior,
                         teacher_score=None, teacher_eligible=False)
        candidates.append(candidate)
        if prior is not None:
            continue
        fork.accept(receipt)
        record = fork.records[-1]
        censored = censored or fork.status in CENSORED
        candidate.update(accepted=record["accepted"], error=record.get("error", fork.error or ""), censored=censored)
        if record["accepted"]:
            legal[i] = fork
            parsed = semantic_action(receipt["raw"])
            event = local_event(record, parsed[1] if parsed else None)
            if event is not None:
                candidate["teacher_eligible"] = True
                queries[i] = event
        elif not censored:
            last_failure = fork
    score_binding = signature([key, list(queries.items())])
    if key in restored:
        saved = restored[key]
        if saved["score_binding"] != score_binding:
            raise ValueError("K4 restored online teacher input changed")
        scores = saved["scores"]
    else:
        scores = teacher.score(list(queries.values())) if queries else []
        if journal is not None:
            with journal.open("a", encoding="utf-8") as output:
                print(json.dumps(dict(key=key, score_binding=score_binding, scores=scores),
                                 allow_nan=False, separators=(",", ":")), file=output)
    for i, score in zip(queries, scores, strict=True):
        candidates[i]["teacher_score"] = score
    for i, candidate in enumerate(candidates):
        prior = candidate["duplicate_of"]
        if prior is not None:
            candidate.update({k: candidates[prior][k] for k in
                              ("accepted", "error", "censored", "teacher_score", "teacher_eligible")})
        candidate["local_score"] = (
            None if candidate["censored"] else
            -1. if not candidate["accepted"] else
            1. + spec["teacher_weight"] * (candidate["teacher_score"] or 0.)
        )
    return dict(key=key, candidates=candidates, selections=[], outcomes={}), legal, last_failure


def search(episode, sampler, teacher, spec, journal=None):
    """Keep one active route; retain already-executed successors on an undo stack."""
    restored = {}
    if journal is not None and Path(journal).exists():
        with Path(journal).open(encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                restored[item["key"]] = item
    journal = Path(journal) if journal is not None else None
    rng = random.Random(signature([spec["seed"], episode.uid]))
    slates, stack = [], []
    backtracks = 0
    while True:
        request = episode.next_decision()
        if episode.status in ("stock_solved", "already_stock"):
            for slate, _, selected in stack:
                slate["outcomes"][selected] = "closed"
            break
        if request is not None and len(slates) < spec["max_slates"]:
            slate, legal, rejected = collect_slate(episode, sampler, teacher, spec, len(slates),
                                                  journal, restored)
            slates.append(slate)
            if legal:
                stack.append([slate, legal, None])
            else:
                if any(c["censored"] for c in slate["candidates"]):
                    episode._end("resource_censored", None, "K4_INCOMPLETE_SLATE")
                elif rejected is not None:
                    episode = rejected
        elif request is not None:
            episode._end("resource_censored", None, "K4_TARGET_SLATE_BUDGET")
            break

        # Remove exhausted ancestors. A resource censor propagates as unknown
        # unless an actually observed alternative later closes the route.
        outcome = "censored" if episode.status in CENSORED else "failed"
        while stack:
            slate, remaining, selected = stack[-1]
            if selected is not None:
                slate["outcomes"][selected] = outcome
                if remaining:
                    if backtracks >= spec["max_backtracks"]:
                        episode._end("resource_censored", None, "K4_TARGET_BACKTRACK_BUDGET")
                        break
                    backtracks += 1
            if not remaining:
                if "censored" in slate["outcomes"].values():
                    outcome = "censored"
                stack.pop()
                continue
            scores = {i: slate["candidates"][i]["local_score"] for i in remaining}
            chosen, probabilities = select_candidate(scores, rng.random(), spec["epsilon"], spec["temperature"])
            slate["selections"].append(dict(index=chosen, probabilities=probabilities,
                                            logprob=math.log(probabilities[chosen])))
            stack[-1][2] = chosen
            episode = remaining.pop(chosen)
            break
        else:
            if outcome == "censored" and episode.status not in CENSORED:
                episode._end("resource_censored", None, "K4_BRANCH_OUTCOME_UNKNOWN")
            break
        if episode.error == "K4_TARGET_BACKTRACK_BUDGET":
            break

    report = episode.finish_report()
    report["stepwise"] = dict(slates=slates, backtracks=backtracks,
                              selected_path=[episode.records[i]["request_id"] for i in range(len(episode.records))
                                             if episode.records[i].get("accepted")])
    return report
