"""Frozen PR12 exact-match metrics for ranked molecule-multiset predictions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from crn_jepa.benchmarks.reaction_tasks import canonical_side


def exact_topk(
    truth: tuple[str, ...],
    ranked_smiles: Sequence[str],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, bool]:
    """Score raw rank positions; invalid candidates are misses and keep their rank."""
    if not truth:
        raise ValueError("truth must contain at least one molecule")
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("ks must contain positive ranks")

    target = canonical_side(".".join(truth))
    hits = []
    valid = []
    for candidate in ranked_smiles[:max(ks)]:
        if not isinstance(candidate, str) or not candidate.strip():
            valid.append(False)
            hits.append(False)
            continue
        try:
            prediction = canonical_side(candidate)
        except ValueError:
            valid.append(False)
            hits.append(False)
            continue
        valid.append(bool(prediction))
        hits.append(prediction == target)

    report = {f"hit@{k}": any(hits[:k]) for k in ks}
    report["coverage"] = any(
        isinstance(candidate, str) and bool(candidate.strip())
        for candidate in ranked_smiles
    )
    report["top1_parse_valid"] = bool(valid and valid[0])
    return report


def aggregate_exact_topk(
    cases: Iterable[tuple[tuple[str, ...], Sequence[str]]],
    *,
    expected_cases: int,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, int | float]:
    """Average only a complete frozen split, including missing/invalid outputs."""
    if expected_cases <= 0:
        raise ValueError("expected_cases must be positive")
    fields = [*(f"hit@{k}" for k in ks), "coverage", "top1_parse_valid"]
    totals = dict.fromkeys(fields, 0)
    count = 0
    for truth, ranked_smiles in cases:
        row = exact_topk(truth, ranked_smiles, ks)
        count += 1
        for field in fields:
            totals[field] += int(row[field])
    if count != expected_cases:
        raise ValueError(f"expected {expected_cases} cases, got {count}")
    return {
        "cases": count,
        **{(field.replace("hit@", "top") if field.startswith("hit@") else field):
           totals[field] / count for field in fields},
    }
