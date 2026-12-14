"""Keep formal legality, bounded productivity, and repeat outcomes distinct."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Mapping

from .metrics import binary_classification_metrics, ndcg, pairwise_ranking_accuracy
from .records import RankingCase, ReachabilityExample


_POSITIVE = {"reference_productive", "alternate_productive_verified"}
_BOUNDED_NEGATIVE = "bounded_unproductive"


def _ranking_report(rows: list[Mapping]) -> dict:
    grouped: dict[str, list[Mapping]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_key"])].append(row)
    cases = []
    top1_credit = 0.0
    for key, items in grouped.items():
        labels = [item["label"] in _POSITIVE for item in items]
        if not any(labels) or all(labels):
            continue
        case = RankingCase(
            case_id=key,
            item_ids=tuple(str(item["branch_id"]) for item in items),
            predicted_scores=tuple(float(item["probability"]) for item in items),
            relevance=tuple(float(label) for label in labels),
        )
        cases.append(case)
        highest = max(case.predicted_scores)
        winners = [
            i for i, score in enumerate(case.predicted_scores)
            if score == highest
        ]
        top1_credit += sum(labels[i] for i in winners) / len(winners)

    reachability = [
        ReachabilityExample(
            example_id=str(item["branch_id"]),
            probability=float(item["probability"]),
            label=item["label"] in _POSITIVE,
            horizon=int(item["horizon"]),
        )
        for item in rows
    ]
    return {
        "labeled_branches": len(rows),
        "ranking_cases": len(cases),
        "pairwise_accuracy": pairwise_ranking_accuracy(cases),
        "mean_ndcg": (
            sum(ndcg(case) for case in cases) / len(cases)
            if cases else float("nan")
        ),
        "top1_productive_selection": (
            top1_credit / len(cases) if cases else float("nan")
        ),
        **binary_classification_metrics(reachability),
    }


def summarize_scored_branches(rows: Iterable[Mapping]) -> dict:
    records = list(rows)
    counts = Counter(str(row["label"]) for row in records)
    accepted_all = [
        row for row in records
        if row["label"] in _POSITIVE | {_BOUNDED_NEGATIVE}
    ]
    references = {
        str(row["case_key"]): row
        for row in records
        if bool(row["is_reference"])
    }
    accepted_hard = [
        row for row in accepted_all
        if str(row["case_key"]) in references
        and row["event_family"] == references[str(row["case_key"])]["event_family"]
        and int(row["move_count"]) == int(
            references[str(row["case_key"])]["move_count"]
        )
    ]
    legality = [
        ReachabilityExample(
            example_id=str(row["branch_id"]),
            probability=float(row["probability"]),
            label=row["label"] != "executor_rejected",
            horizon=int(row["horizon"]),
        )
        for row in records
    ]
    return {
        "accepted_hard": _ranking_report(accepted_hard),
        "accepted_all": _ranking_report(accepted_all),
        "legality_diagnostic": binary_classification_metrics(legality),
        "diagnostics": {
            "executor_rejected": counts["executor_rejected"],
            "cycle_or_repeat": counts["cycle_or_repeat"],
            "formally_executable_unknown": counts["formally_executable_unknown"],
            "bounded_unproductive": counts["bounded_unproductive"],
            "missing_reference_groups": len(
                {str(row["case_key"]) for row in records}
                - set(references)
            ),
        },
        "label_scope": (
            "bounded_unproductive means no frozen-goal hit under the "
            "frozen continuation policy and budget"
        ),
    }
