"""Adaptive native proposals, online directional evidence and FINISH credit."""
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from .external_route_data import signature
from .route_action_feedback import semantic_action
from .route_adaptive_finish import FinishLedger
from .route_policy_sampling import read_owned_journal
from .route_refit import grounded_action_key
from .route_stepwise import CENSORED, local_event, select_candidate

DIRECTIONS = ("retrosynthetic_inverse", "chemical_forward")
SEGMENT_UNKNOWN = "segment_complete_continuation_unknown"


def bidirectional_score(raw, calibration):
    calibrated = {}
    for direction in DIRECTIONS:
        nll = raw[direction]["nll"]
        center, scale = calibration[direction]
        calibrated[direction] = None if nll is None else math.tanh((-nll-center)/(2*scale))
    known = [score for score in calibrated.values() if score is not None]
    return (sum(known)/len(known) if known else None), calibrated


def escalation(candidates, spec, spent, *, known_failure=False, proactive_fork=False):
    size = len(candidates)
    available = [c for c in candidates if c["accepted"] and not c["censored"]]
    # Opt-in soft retry on empty slate (pure syntax/atom-index rejection):
    # prevent a single typo from terminating an otherwise valid multi-step route
    # even after max_extra_requests is exhausted.
    rescue_k = int(spec.get("rescue_empty_slate_k") or 0)
    if rescue_k > 0 and not available and size < rescue_k:
        return min(rescue_k, size * 2)
    good = any(c["teacher_score"] is None or c["teacher_score"] >= spec["low_score_threshold"]
               for c in available)
    if size == 1 and spent < spec["max_extra_requests"] and (known_failure or not good or proactive_fork):
        return 2
    if size == 2 and spent+2 <= spec["max_extra_requests"] and not good:
        return 4
    return size


class AdaptiveSlates:
    def __init__(self, sampler, teacher, calibration, spec, journal, *, score_wal=None, restored=None):
        self.sampler, self.teacher, self.calibration, self.spec = sampler, teacher, calibration, spec
        self.journal = Path(journal)
        self.score_wal = score_wal
        self.saved = ({row["key"]: row["scores"] for row in read_owned_journal(journal)}
                      if restored is None else restored)
        self.spent = 0
        self.wait_seconds = 0.
        self.known_failures = set()

    def score(self, proposals, receipts):
        binding = signature([[r["request_id"] for r in receipts], proposals])
        if binding in self.saved:
            return self.saved[binding]
        before = time.monotonic()
        scores = self.teacher.score(proposals)
        elapsed = time.monotonic()-before
        self.wait_seconds += elapsed
        row=dict(key=binding,scores=scores,online_wait_seconds=elapsed)
        if self.score_wal is not None:
            self.score_wal.append(row)
        else:
            with self.journal.open("a", encoding="utf-8") as out:
                print(json.dumps(row,allow_nan=False,separators=(",",":")), file=out)
            self.saved[binding] = scores
        return scores

    def proposal_group(self, episode, number):
        before = episode.node.state
        state_key = signature([episode.root,before,episode.current,episode.pending,episode.stock_leaves,
                               [record["request_id"] for record in episode.records]])
        legal, seen, candidates, censor = {}, {}, [], False
        last_rejection = None
        prompt = None
        size = 1
        while len(candidates) < size:
            start = len(candidates)
            from .route_role_pipeline import fork_for_trial
            forks = [fork_for_trial(episode,f"{episode.uid}/adaptive-{number}-{i}") for i in range(start,size)]
            futures = [self.sampler.submit(fork.next_decision()) for fork in forks]
            receipts = [future.result() for future in futures]
            receipt_prompt = receipts[0]["prompt_token_ids"]
            if prompt is None:
                prompt = receipt_prompt
            if (any(r["prompt_token_ids"] != prompt for r in receipts)
                 or len({r["request_id"] for r in [*candidates,*receipts]}) != size):
                raise ValueError("adaptive slate candidate context mismatch")
            events, indices = [], []
            for i,(fork,receipt) in enumerate(zip(forks,receipts,strict=True),start):
                resource = bool(receipt.get("truncated") or receipt.get("resource_error"))
                key = grounded_action_key(before,receipt["raw"]) if not resource else None
                prior = seen.get(key)
                candidate = dict(receipt,action_key=key,duplicate_of=prior,teacher_score=None,
                                 teacher_raw={},teacher_z={},teacher_eligible=False)
                candidates.append(candidate)
                if prior is not None:
                    continue
                fork.accept(receipt)
                rec = fork.records[-1]
                censored = resource or fork.status in CENSORED
                censor |= censored
                if not censored:
                    seen[key] = i
                candidate.update(accepted=rec["accepted"],error=rec.get("error",fork.error or ""),
                                 censored=censored,occurrence=rec["occurrence"])
                if rec["accepted"] and not censored:
                    legal[i] = fork
                    parsed = semantic_action(receipt["raw"])
                    if parsed and parsed[1]["name"]=="apply_electron_flow":
                        candidate["teacher_eligible"] = True
                        event = local_event(rec,parsed[1])
                        if event is not None:
                            indices.append(i)
                            events.append(event)
                        else:
                            candidate["teacher_raw"] = {d:dict(nll=None,status="unsupported_event_form")
                                                        for d in DIRECTIONS}
                elif not censored:
                    last_rejection = fork
                    self.known_failures.add(state_key)
            if events:
                for i,raw in zip(indices,self.score(events,receipts),strict=True):
                    value, normalized = bidirectional_score(raw,self.calibration)
                    candidates[i].update(teacher_score=value,teacher_raw=raw,teacher_z=normalized)
            for candidate in candidates[start:]:
                prior = candidate["duplicate_of"]
                if prior is not None:
                    candidate.update({k: candidates[prior][k] for k in (
                        "accepted","error","censored","occurrence","teacher_eligible",
                        "teacher_score","teacher_raw","teacher_z")})
                candidate["local_score"] = (None if candidate["censored"] else
                    -1. if not candidate["accepted"] else
                    1.+self.spec["teacher_weight"]*(candidate["teacher_score"] or 0.))
            if start:
                self.spent += size-start
            proactive = bool(self.spec.get("planning_proactive_k2") and number == 0)
            size = escalation(candidates,self.spec,self.spent,
                              known_failure=state_key in self.known_failures,
                              proactive_fork=proactive)
        return dict(key=signature([state_key,prompt]), candidates=candidates,
                    selections=[], outcomes={}, failure_leaf=not legal and not censor), legal, last_rejection, censor


def search(episode,sampler,teacher,calibration,spec,lane,max_finishes,index,journal,*,score_wal=None,restored=None):
    """Re-use executable successors and award FINISH credit only when selected."""
    slates, frames = [], []
    controller = AdaptiveSlates(sampler,teacher,calibration,spec,journal,score_wal=score_wal,restored=restored)
    ledger = FinishLedger(index,spec)
    rng = random.Random(signature([spec["seed"],episode.uid,"adaptive-selection"]))
    backtracks = 0
    while True:
        if lane=="segment" and episode.status is None and len(episode.reactions)>=max_finishes:
            episode._end(SEGMENT_UNKNOWN,None)
            break
        request = episode.next_decision()
        if episode.status in ("stock_solved","already_stock"):
            for slate,_,chosen in frames:
                slate["outcomes"][chosen] = "closed"
            break
        if request is not None:
            max_macro_rxns = int(spec.get("max_macro_reactions") or 0)
            if max_macro_rxns > 0:
                # Complete macro reactions count as retrosynthetic steps;
                # elementary IMPORT/FLOW slates are mechanistic chain-of-thought.
                max_cot_slates = int(spec.get("max_cot_slates") or max(spec["max_slates"], max_macro_rxns * 32))
                if len(episode.reactions) >= max_macro_rxns or len(slates) >= max_cot_slates:
                    episode._end("resource_censored",None,"ADAPTIVE_TARGET_DECISION_BUDGET")
                    break
            elif len(slates)>=spec["max_slates"]:
                episode._end("resource_censored",None,"ADAPTIVE_TARGET_DECISION_BUDGET")
                break
            slate,legal,rejected,censored = controller.proposal_group(episode,len(slates))
            slates.append(slate)
            if legal:
                frames.append([slate,legal,None])
            elif censored:
                episode._end("resource_censored",None,"ADAPTIVE_INCOMPLETE_CANDIDATES")
            elif rejected is not None:
                episode = rejected

        outcome = "censored" if episode.status in CENSORED else "failed"
        while frames:
            slate,remaining,chosen = frames[-1]
            if chosen is not None:
                slate["outcomes"][chosen] = outcome
                if remaining:
                    if backtracks >= spec["max_backtracks"]:
                        episode._end("resource_censored",None,"ADAPTIVE_BACKTRACK_BUDGET")
                        break
                    backtracks += 1
            if not remaining:
                if "censored" in slate["outcomes"].values():
                    outcome = "censored"
                frames.pop()
                continue
            scores = {i:slate["candidates"][i]["local_score"] for i in remaining}
            chosen,probs = select_candidate(scores,rng.random(),spec["epsilon"],spec["temperature"])
            frames[-1][2] = chosen
            episode = remaining.pop(chosen)
            selected = episode.records[-1]
            record = slate["candidates"][chosen]
            parent = episode.records[-2] if len(episode.records)>1 else None
            if parent is not None and parent["occurrence"]!=selected["occurrence"]:
                parent = None
            selection = dict(index=chosen, probabilities=probs, logprob=math.log(probs[chosen]),
                             request_id=selected["request_id"],
                             previous_in_reaction=parent["request_id"] if parent else None)
            if selected.get("accepted") and episode.reactions:
                action = semantic_action(selected["raw"])
                if action and action[1]["name"]=="finish_trace" and (
                    episode.reactions[-1]["occurrence"]==selected["occurrence"]
                ):
                    selection["finish_reward"] = ledger.commit(episode.reactions,episode.records)
            # This is the first point where a scored candidate becomes active.
            selection["teacher_score_available"] = record["teacher_score"] is not None
            slate["selections"].append(selection)
            break
        else:
            if outcome == "censored" and episode.status not in CENSORED:
                episode._end("resource_censored",None,"ADAPTIVE_BRANCH_OUTCOME_UNKNOWN")
            break
        if episode.error == "ADAPTIVE_BACKTRACK_BUDGET":
            break

    report = episode.finish_report()
    report["stepwise"] = dict(slates=slates,backtracks=backtracks,lane=lane,
        finish_events=ledger.events,finish_reward=ledger.total,extra_requests=controller.spent,
        online_wait_seconds=controller.wait_seconds,
        k_counts=dict(Counter(str(len(s["candidates"])) for s in slates)),
        selected_path=[r["request_id"] for r in episode.records if r.get("accepted")])
    return report
