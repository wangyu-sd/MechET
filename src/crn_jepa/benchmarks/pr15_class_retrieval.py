"""Class-relevance retrieval over a frozen query and gallery population."""

from __future__ import annotations

from collections import Counter

import numpy as np


METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "mrr",
           "precision_at_10")


def _class_sort_key(value: str) -> tuple:
    """Keep numeric Schneider order and allow named mechanism event classes."""
    return (0, int(value), value) if value.isdecimal() else (1, value)


def _unit_vectors(values: np.ndarray, *, width: int | None = None) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or not array.shape[0] or not array.shape[1] \
            or (width is not None and array.shape[1] != width):
        raise ValueError("retrieval feature matrix shape mismatch")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("retrieval zero or nonfinite feature vector")
    norms = np.linalg.norm(array, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("retrieval zero or nonfinite feature vector")
    return array / norms[:, None]


def rank_class_retrieval(
    gallery: np.ndarray, queries: np.ndarray, gallery_ids: np.ndarray,
    gallery_labels: np.ndarray, query_labels: np.ndarray, *, block_size: int,
) -> dict[str, np.ndarray]:
    """Rank each query against the entire gallery, breaking ties by item ID."""
    gallery_unit = _unit_vectors(gallery)
    query_unit = _unit_vectors(queries, width=gallery_unit.shape[1])
    ids = np.asarray(gallery_ids)
    labels = np.asarray(gallery_labels)
    query_classes = np.asarray(query_labels)
    if (type(block_size) is not int or block_size < 1
            or ids.ndim != 1 or labels.ndim != 1 or query_classes.ndim != 1
            or len(ids) != len(gallery_unit) or len(labels) != len(ids)
            or len(query_classes) != len(query_unit)
            or len(set(ids.tolist())) != len(ids)
            or any(not isinstance(value, str) or not value for value in ids.tolist())
            or any(not isinstance(value, str) or not value for value in
                   labels.tolist() + query_classes.tolist())):
        raise ValueError("retrieval IDs, labels or block size invalid")
    missing = set(query_classes.tolist()) - set(labels.tolist())
    if missing:
        raise ValueError("retrieval query has missing relevant gallery class")
    top_width = min(10, len(ids))
    top_ids = np.empty((len(query_unit), top_width), dtype=ids.dtype)
    first_ranks = np.empty(len(query_unit), dtype=np.int32)
    top_counts = np.empty(len(query_unit), dtype=np.int16)
    for start in range(0, len(query_unit), block_size):
        stop = min(len(query_unit), start + block_size)
        similarities = query_unit[start:stop] @ gallery_unit.T
        for local_index, scores in enumerate(similarities):
            index = start + local_index
            ordered = np.lexsort((ids, -scores))
            relevance = labels[ordered] == query_classes[index]
            first_ranks[index] = int(np.flatnonzero(relevance)[0]) + 1
            top_counts[index] = int(relevance[:top_width].sum())
            top_ids[index] = ids[ordered[:top_width]]
    return {
        "first_relevant_rank": first_ranks,
        "top_relevant_count_at_10": top_counts,
        "top_gallery_ids": top_ids,
    }


def _outcomes(per_query: dict[str, np.ndarray], query_labels: np.ndarray,
              ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    ranks = np.asarray(per_query["first_relevant_rank"])
    top_count = np.asarray(per_query["top_relevant_count_at_10"])
    top_ids = np.asarray(per_query["top_gallery_ids"])
    labels = np.asarray(query_labels)
    if (ranks.ndim != 1 or not len(ranks) or top_count.shape != ranks.shape
            or top_ids.ndim != 2 or top_ids.shape[0] != len(ranks)
            or not 1 <= top_ids.shape[1] <= 10 or labels.shape != ranks.shape
            or np.any(ranks < 1) or np.any(top_count < 0)
            or np.any(top_count > top_ids.shape[1])):
        raise ValueError("invalid class retrieval per-query result")
    return {
        "recall_at_1": (ranks <= 1).astype(np.float64),
        "recall_at_5": (ranks <= 5).astype(np.float64),
        "recall_at_10": (ranks <= 10).astype(np.float64),
        "mrr": 1.0 / ranks,
        "precision_at_10": top_count / top_ids.shape[1],
    }, labels


def _interval(values: np.ndarray, draws: int) -> list[float]:
    ordered = np.sort(values)
    return [float(ordered[int(0.025 * draws)]),
            float(ordered[int(0.975 * draws) - 1])]


def summarize_class_retrieval(
    per_query: dict[str, np.ndarray], query_labels: np.ndarray, *,
    draws: int, seed: int,
) -> dict:
    """Report micro metrics, per-class means and query bootstrap intervals."""
    if type(draws) is not int or draws < 40 or type(seed) is not int:
        raise ValueError("invalid class retrieval bootstrap")
    outcomes, labels = _outcomes(per_query, query_labels)
    classes = sorted(set(labels.tolist()), key=_class_sort_key)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(labels), size=(draws, len(labels)))
    report = {
        "query_rows": len(labels),
        "query_class_counts": dict(sorted(Counter(labels.tolist()).items(),
                                          key=lambda item: _class_sort_key(item[0]))),
        "bootstrap_resamples": draws,
        "bootstrap_seed": seed,
        "class_macro": {},
    }
    for name, values in outcomes.items():
        report[name] = float(values.mean())
        report[f"{name}_interval_95"] = _interval(values[sampled].mean(axis=1), draws)
        report["class_macro"][name] = float(np.mean([
            values[labels == label].mean() for label in classes]))
    return report


def paired_class_retrieval_difference(
    pretrained: dict[str, np.ndarray], scratch: dict[str, np.ndarray],
    query_labels: np.ndarray, *, draws: int, seed: int,
) -> dict:
    """Use identical query bootstrap draws for both frozen representation arms."""
    if type(draws) is not int or draws < 40 or type(seed) is not int:
        raise ValueError("invalid paired retrieval bootstrap")
    left, labels = _outcomes(pretrained, query_labels)
    right, other_labels = _outcomes(scratch, query_labels)
    if len(labels) != len(other_labels):
        raise ValueError("unpaired class retrieval query population")
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(labels), size=(draws, len(labels)))
    report = {"query_rows": len(labels), "bootstrap_resamples": draws,
              "bootstrap_seed": seed}
    for name in METRICS:
        differences = left[name] - right[name]
        report[f"pretrained_minus_scratch_{name}"] = float(differences.mean())
        report[f"{name}_interval_95"] = _interval(
            differences[sampled].mean(axis=1), draws)
    return report
