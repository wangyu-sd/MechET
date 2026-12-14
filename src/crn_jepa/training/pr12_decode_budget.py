"""Frozen, matched inference budget for PR12 R1-P1c comparisons."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


_DECODE_FIELDS = frozenset({
    "max_event_moves", "beam_size", "source_width", "sink_width",
    "move_width", "max_results", "length_normalize",
})
_ARMS = {"flower_only", "mixed_pretrained", "mixed_scratch"}
PINNED_DECODE_PROTOCOL_SHA256 = (
    "c5f3ea25f71886d5994bdc147598d425a6dd2b205b81d2430de420596e6b614b"
)


def load_decode_budget(
    path: Path, training_protocol_path: Path, candidate_result_path: Path,
) -> dict:
    """Reject budgets that drift from the pinned training and gold tail."""
    decode_bytes = path.read_bytes()
    protocol = json.loads(decode_bytes)
    training_bytes = training_protocol_path.read_bytes()
    if protocol["training_protocol_sha256"] != hashlib.sha256(training_bytes).hexdigest():
        raise ValueError("decode/training protocol SHA-256 mismatch")
    training = json.loads(training_bytes)
    candidate = json.loads(candidate_result_path.read_text())
    if (protocol["candidate_budget_report_sha256"]
            != training["candidate_budget_report_sha256"]
            or candidate["private_report_sha256"]
            != protocol["candidate_budget_report_sha256"]
            or set(protocol["arms"]) != _ARMS
            or len(protocol["arms"]) != len(_ARMS)
            or protocol["oracle_candidate_coverage_claim"]):
        raise ValueError("decode candidate pin, arm set, or coverage claim mismatch")
    decode = protocol["decode"]
    if set(decode) != _DECODE_FIELDS:
        raise ValueError("decode budget fields mismatch")
    if (decode["max_event_moves"]
            != training["smoke_optimization_contract"]["max_event_moves"]
            or decode["max_event_moves"] < candidate["minimum_max_event_moves"]):
        raise ValueError("decode capacity misses frozen training gold tail")
    if any(type(decode[name]) is not int or decode[name] < 1 for name in (
        "max_event_moves", "beam_size", "source_width", "sink_width",
        "move_width", "max_results",
    )):
        raise ValueError("decode widths and capacities must be positive integers")
    top_k = protocol["top_k"]
    if (type(decode["length_normalize"]) is not bool
            or not top_k or any(type(value) is not int or value < 1 for value in top_k)
            or top_k != sorted(set(top_k))
            or top_k[-1] > decode["max_results"]):
        raise ValueError("decode Top-K or normalization contract mismatch")
    expanded_bound = decode["move_width"] * (
        1 + (decode["max_event_moves"] - 1) * decode["beam_size"]
    )
    if protocol["max_expanded_moves_upper_bound_per_example"] != expanded_bound:
        raise ValueError("decode expanded-move bound mismatch")
    if hashlib.sha256(decode_bytes).hexdigest() != PINNED_DECODE_PROTOCOL_SHA256:
        raise ValueError("frozen decode protocol SHA-256 mismatch")
    return decode
