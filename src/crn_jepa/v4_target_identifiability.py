"""Train-only input/target identifiability checks for grounded CRN-JEPA."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from typing import Callable, Mapping, Sequence

import torch

from .set_reachability_data import eligible_catalogs, future_set_key


HARD_CASE_ROOT = "textbook-tool-sft:flower_mech_proof_train_365:segment:0:h4"


def _digest(value: object) -> str:
    return sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def select_overfit_roots(
    records: Sequence[Mapping], *, baseline_count: int = 31,
    hard_case_root: str = HARD_CASE_ROOT,
) -> tuple[str, ...]:
    """Freeze complete eligible roots, including the known hard case."""
    if baseline_count < 1:
        raise ValueError("baseline root count must be positive")
    eligible_queries = eligible_catalogs(records)
    eligible_roots = sorted({
        row["audit"]["root_key"] for row in records
        if row["query_id"] in eligible_queries
    })
    baseline = eligible_roots[:baseline_count]
    if len(baseline) != baseline_count:
        raise ValueError("insufficient eligible roots")
    if hard_case_root not in eligible_roots or hard_case_root in baseline:
        raise ValueError("hard-case root must be eligible and outside baseline")
    return (*baseline, hard_case_root)


def continuation_targets(
    records: Sequence[Mapping], case_rows: Sequence[Mapping],
) -> dict[str, dict[str, str]]:
    """Join accepted E2b rows to map-free E2a continuation topology."""
    cases = {}
    branches = {}
    for case in case_rows:
        case_id = case["case_id"]
        if case_id in cases:
            raise ValueError("duplicate E2a case")
        cases[case_id] = case
        for branch in case["branches"]:
            key = (case_id, branch["first_event_id"])
            if key in branches:
                raise ValueError("duplicate E2a branch")
            branches[key] = branch

    targets = {}
    for row in records:
        if row.get("split") != "train":
            raise ValueError("target identifiability audit is train-only")
        query_id = row["query_id"]
        if query_id in targets:
            raise ValueError("duplicate train query")
        audit = row["audit"]
        case_id = audit["case_id"]
        if audit["root_key"] != case_id:
            raise ValueError("root/case identity mismatch")
        case = cases.get(case_id)
        branch = branches.get((case_id, audit["first_event_id"]))
        if case is None or branch is None:
            raise ValueError("missing accepted E2a branch")
        root_state_id = row["predictor_input"]["root_state_id"]
        if case["root_state_id"] != root_state_id:
            raise ValueError("root state mismatch")
        successor = audit["first_successor_state_id"]
        if (
            branch["executor_code"] != "PASS"
            or not branch["proposed_by_policy"]
            or not successor
            or branch["successor_state_id"] != successor
        ):
            raise ValueError("accepted successor mismatch")
        reachable = branch["reachable_state_ids"]
        if len(reachable) != len(set(reachable)) or successor not in reachable:
            raise ValueError("invalid reachable-state set")
        future = sorted(set(reachable) - {root_state_id, successor})
        if (
            future != sorted(row["future_state_ids"])
            or row["future_set_key"] != future_set_key(future)
        ):
            raise ValueError("future-state set mismatch")

        edge_pairs = []
        for edge in branch["continuation_transition_signature"]:
            if len(edge) != 3:
                raise ValueError("invalid continuation edge")
            source, _, target = edge
            if source not in reachable or target not in reachable:
                raise ValueError("continuation edge endpoint missing")
            edge_pairs.append((source, target))
        targets[query_id] = {
            "set_key": row["future_set_key"],
            "topology_key": _digest({
                "future_state_ids": future,
                "edge_pairs": sorted(edge_pairs),
            }),
        }
    return targets


def _cohort_counts(
    roots: Sequence[str], by_root: Mapping[str, list[tuple[Mapping, Mapping, torch.Tensor]]],
    targets: Mapping[str, Mapping[str, str]],
) -> tuple[dict, dict[str, list[dict]]]:
    counts = Counter()
    set_majority = 0
    topology_majority = 0
    set_keys = set()
    topology_keys = set()
    examples: dict[str, list[dict]] = {
        "different_set_target_alias": [],
        "different_topology_target_alias": [],
    }
    for root in roots:
        items = by_root[root]
        counts["rows"] += len(items)
        counts["roots"] += 1
        parent = list(range(len(items)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for left in range(len(items)):
            row_left, side_left, token_left = items[left]
            left_target = targets[row_left["query_id"]]
            set_keys.add(left_target["set_key"])
            topology_keys.add(left_target["topology_key"])
            for right in range(left + 1, len(items)):
                row_right, side_right, token_right = items[right]
                counts["same_root_pairs"] += 1
                if not torch.equal(token_left, token_right):
                    continue
                counts["exact_action_token_collision_pairs"] += 1
                if (side_left["first_successor_state_id"]
                        != side_right["first_successor_state_id"]):
                    counts["distinct_successor_action_token_collision_pairs"] += 1
                    continue
                counts["exact_input_alias_pairs"] += 1
                parent[find(right)] = find(left)
                right_target = targets[row_right["query_id"]]
                for target_name, count_name, example_name in (
                    ("set_key", "different_set_target_alias_pairs",
                     "different_set_target_alias"),
                    ("topology_key", "different_topology_target_alias_pairs",
                     "different_topology_target_alias"),
                ):
                    if left_target[target_name] == right_target[target_name]:
                        continue
                    counts[count_name] += 1
                    if len(examples[example_name]) < 5:
                        examples[example_name].append({
                            "root_key": root,
                            "event_ids": [side_left["first_event_id"],
                                          side_right["first_event_id"]],
                            "successor_state_id": side_left["first_successor_state_id"],
                        })

        classes: dict[int, list[Mapping]] = defaultdict(list)
        for index, (row, _, _) in enumerate(items):
            classes[find(index)].append(targets[row["query_id"]])
        for members in classes.values():
            set_majority += max(Counter(item["set_key"] for item in members).values())
            topology_majority += max(Counter(
                item["topology_key"] for item in members
            ).values())

    keys = (
        "rows", "roots", "same_root_pairs", "exact_action_token_collision_pairs",
        "distinct_successor_action_token_collision_pairs",
        "exact_input_alias_pairs", "different_set_target_alias_pairs",
        "different_topology_target_alias_pairs",
    )
    report = {key: counts[key] for key in keys}
    report.update({
        "distinct_set_targets": len(set_keys),
        "distinct_topology_targets": len(topology_keys),
        "set_oracle_top1": set_majority / counts["rows"],
        "topology_oracle_top1": topology_majority / counts["rows"],
    })
    return report, examples


def audit_target_identifiability(
    records: Sequence[Mapping], sidecar: Sequence[Mapping],
    case_rows: Sequence[Mapping],
    encode_actions: Callable[[str, Sequence[Sequence[Mapping]]], torch.Tensor],
    *, overfit_roots: Sequence[str] | None = None,
) -> dict:
    """Count exact same-root `(successor, action, h)` target conflicts."""
    records = tuple(records)
    sidecar = tuple(sidecar)
    targets = continuation_targets(records, case_rows)
    by_query = {row["query_id"]: row for row in records}
    side_by_query = {}
    for item in sidecar:
        query_id = item["query_id"]
        if query_id in side_by_query:
            raise ValueError("duplicate grounded query")
        row = by_query.get(query_id)
        if row is None or (
            item["root_key"] != row["audit"]["root_key"]
            or item["root_state_id"] != row["predictor_input"]["root_state_id"]
            or item["first_event_id"] != row["audit"]["first_event_id"]
            or item["first_successor_state_id"]
            != row["audit"]["first_successor_state_id"]
            or not item["raw_moves"]
        ):
            raise ValueError("grounded sidecar identity mismatch")
        side_by_query[query_id] = item
    if set(side_by_query) != set(by_query):
        raise ValueError("grounded query membership mismatch")

    grouped: dict[str, list[tuple[Mapping, Mapping]]] = defaultdict(list)
    for row in records:
        grouped[row["audit"]["root_key"]].append(
            (row, side_by_query[row["query_id"]])
        )
    encoded = {}
    for root, items in grouped.items():
        mapped = items[0][1]["root_mapped_smiles"]
        occurrence = items[0][1]["root_occurrence_id"]
        if any(side["root_mapped_smiles"] != mapped or
               side["root_occurrence_id"] != occurrence for _, side in items):
            raise ValueError("inconsistent root mapped occurrence")
        tokens = encode_actions(mapped, [side["raw_moves"] for _, side in items])
        if (tokens.ndim != 2 or tokens.shape[0] != len(items)
                or not torch.isfinite(tokens).all()):
            raise ValueError("invalid action token batch")
        encoded[root] = [
            (row, side, tokens[index].detach().cpu())
            for index, (row, side) in enumerate(items)
        ]

    chosen = tuple(overfit_roots) if overfit_roots is not None else select_overfit_roots(records)
    if len(set(chosen)) != len(chosen) or any(root not in encoded for root in chosen):
        raise ValueError("invalid overfit root selection")
    full, full_examples = _cohort_counts(sorted(encoded), encoded, targets)
    overfit, overfit_examples = _cohort_counts(chosen, encoded, targets)
    return {
        "full": full,
        "overfit32": overfit,
        "selected_root_keys_sha256": _digest(sorted(chosen)),
        "selected_root_keys": list(chosen),
        "examples": {"full": full_examples, "overfit32": overfit_examples},
    }
