"""Reference-free bounded A3/MechET rollout for PR17 S2/S3 topology."""

from __future__ import annotations

from collections import deque
from itertools import combinations
from typing import Callable

from rdkit import Chem


def canonical_map_free_state(smiles: str) -> str:
    """Match the frozen S2 unsanitized state identity, including explicit H."""
    if not isinstance(smiles, str) or not smiles:
        raise ValueError("empty mapped state")
    parser = Chem.SmilesParserParams()
    parser.sanitize = False
    parser.removeHs = False
    molecule = Chem.MolFromSmiles(smiles, parser)
    if molecule is None:
        raise ValueError("mapped state cannot be parsed without sanitization")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _slate(candidates, width: int) -> list[dict]:
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("decoder slate must be ordered")
    slate = []
    for rank, candidate in enumerate(candidates[:width], start=1):
        if not isinstance(candidate, dict) or not isinstance(
                candidate.get("moves"), (list, tuple)) or not candidate["moves"]:
            raise ValueError("decoder candidate has no raw ordered moves")
        slate.append({"rank": rank, "moves": list(candidate["moves"]),
                      "logprob": float(candidate["logprob"])})
    return slate


def _attempt(state: str, candidate: dict, execute: Callable) -> dict:
    item = dict(candidate)
    try:
        outcome = execute(state, candidate["moves"])
    except (ValueError, RuntimeError) as error:
        item.update(status="rejected", rejection=f"{type(error).__name__}: {error}")
        return item
    if not isinstance(outcome, dict):
        raise ValueError("executor outcome must be a mapping")
    if outcome.get("ok") is not True:
        item.update(status="rejected", rejection=str(outcome.get("reason", "executor_rejected")))
        return item
    mapped = outcome.get("state_smiles")
    if not isinstance(mapped, str) or not mapped:
        raise ValueError("accepted executor outcome has no mapped state")
    item.update(status="accepted", state_smiles=mapped,
                state_key=canonical_map_free_state(mapped))
    return item


def _branch(first: dict, root_key: str, direction: str,
            decode: Callable, execute: Callable) -> dict:
    first_key = first["state_key"]
    by_depth = {depth: set() for depth in range(1, 5)}
    if first_key != root_key:
        by_depth[1].add(first_key)
    seen = {root_key, first_key}
    queue = deque([(first["state_smiles"], first_key, 1)])
    anchor = None
    traces = []
    model_calls = executor_calls = 0
    root_returns = int(first_key == root_key)
    while (anchor is not None or queue) and model_calls < 4 and executor_calls < 32:
        state, state_key, depth = anchor if anchor is not None else queue.popleft()
        anchor = None
        if depth >= 4:
            continue
        slate = _slate(decode(state, direction, depth, 4 - depth), 8)
        model_calls += 1
        trace = {"state_smiles": state, "state_key": state_key,
                 "depth": depth, "remaining_budget": 4 - depth,
                 "slate": slate, "attempts": []}
        for candidate in slate:
            if executor_calls >= 32:
                break
            attempt = _attempt(state, candidate, execute)
            executor_calls += 1
            if attempt["status"] == "accepted":
                key = attempt["state_key"]
                if key == root_key:
                    attempt["status"] = "root_return"
                    root_returns += 1
                elif key in seen:
                    attempt["status"] = "duplicate"
                else:
                    seen.add(key)
                    by_depth[depth + 1].add(key)
                    if depth + 1 < 4:
                        child = (attempt["state_smiles"], key, depth + 1)
                        if anchor is None:
                            anchor = child
                        else:
                            queue.append(child)
            trace["attempts"].append(attempt)
        traces.append(trace)
    cumulative = set()
    horizons = []
    for depth in range(1, 5):
        cumulative.update(by_depth[depth])
        horizons.append(sorted(cumulative))
    return {"first_rank": first["rank"],
            "first_moves": first["moves"],
            "first_logprob": first["logprob"],
            "first_state": first["state_smiles"],
            "first_key": first_key,
            "model_calls": model_calls,
            "executor_calls": executor_calls,
            "root_returns": root_returns,
            "continuations": traces,
            "horizon_sets": horizons}


def future_geometry(row: dict) -> dict:
    """Compare first-action future sets without crediting shared root returns."""
    branches = row["branches"]
    union_by_horizon = [set() for _ in range(4)]
    for branch in branches:
        if len(branch["horizon_sets"]) != 4:
            raise ValueError("branch needs four cumulative horizons")
        for horizon, keys in enumerate(branch["horizon_sets"]):
            union_by_horizon[horizon].update(keys)
    pairs = []
    for left_index, right_index in combinations(range(len(branches)), 2):
        left, right = branches[left_index], branches[right_index]
        jaccard = []
        shared = []
        for horizon in range(4):
            left_keys = set(left["horizon_sets"][horizon])
            right_keys = set(right["horizon_sets"][horizon])
            intersection = left_keys & right_keys
            union = left_keys | right_keys
            shared.append(len(intersection))
            jaccard.append(len(intersection) / len(union) if union else 0.0)
        pairs.append({"left_rank": left["first_rank"],
                      "right_rank": right["first_rank"],
                      "jaccard": jaccard,
                      "shared_counts": shared,
                      "first_shared_horizon": next(
                          (index + 1 for index, count in enumerate(shared) if count),
                          None),
                      "root_return_shared": bool(left["root_returns"]
                                                 and right["root_returns"])})
    return {"reachable_by_horizon": [len(keys) for keys in union_by_horizon],
            "pairs": pairs}


def score_root(case_id: str, direction: str, root_state: str, decode: Callable,
               execute: Callable, *, first_limit: int = 4) -> dict:
    """Save a complete root/branch trace under the fixed 17/160 outer cap."""
    if direction not in ("chemical_forward", "retrosynthetic_inverse"):
        raise ValueError("invalid rollout direction")
    if not isinstance(case_id, str) or not case_id.endswith(":" + direction):
        raise ValueError("case ID and direction mismatch")
    if type(first_limit) is not int or not 1 <= first_limit <= 4:
        raise ValueError("first-action limit must be from one to four")
    root_key = canonical_map_free_state(root_state)
    slate = _slate(decode(root_state, direction, 0, 4), 32)
    attempts = []
    selected = []
    seen = set()
    for candidate in slate:
        attempt = _attempt(root_state, candidate, execute)
        if attempt["status"] == "accepted":
            if attempt["state_key"] in seen:
                attempt["status"] = "duplicate"
            else:
                seen.add(attempt["state_key"])
                attempt["status"] = "selected"
                selected.append(attempt)
        attempts.append(attempt)
        if len(selected) == first_limit:
            break
    branches = [_branch(first, root_key, direction, decode, execute)
                for first in selected]
    row = {"case_id": case_id, "direction": direction,
           "root_state": root_state, "root_key": root_key,
           "root_slate": slate, "root_candidates": attempts,
           "branches": branches,
           "model_calls": 1 + sum(branch["model_calls"] for branch in branches),
           "executor_calls": len(attempts) + sum(
               branch["executor_calls"] for branch in branches)}
    if row["model_calls"] > 17 or row["executor_calls"] > 160:
        raise AssertionError("bounded rollout exceeded outer budget")
    row["geometry"] = future_geometry(row)
    return row
