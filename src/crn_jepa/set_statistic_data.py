"""Fixed mean-plus-union Morgan descriptors for E2c future sets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .set_reachability_data import future_set_key


def descriptor_from_fingerprints(
    fingerprints: Sequence[Sequence[float]],
) -> tuple[float, ...]:
    if not fingerprints:
        raise ValueError("set descriptor requires nonempty fingerprints")
    width = len(fingerprints[0])
    if width == 0 or any(
        len(bits) != width or any(bit not in (0, 0.0, 1, 1.0) for bit in bits)
        for bits in fingerprints
    ):
        raise ValueError("set descriptor requires equal-width binary fingerprints")
    n = len(fingerprints)
    means = tuple(sum(bits[index] for bits in fingerprints) / n
                  for index in range(width))
    union = tuple(float(any(bits[index] for bits in fingerprints))
                  for index in range(width))
    return means + union


def build_descriptor_rows(
    records: Sequence[Mapping],
    state_fingerprints: Mapping[str, Sequence[float]],
) -> tuple[dict, ...]:
    """Describe each distinct future set once, preserving its member IDs."""
    members: dict[str, tuple[str, ...]] = {}
    for row in records:
        ids = tuple(sorted(row["future_state_ids"]))
        if (
            not ids or len(ids) != len(set(ids))
            or row["predictor_input"]["root_state_id"] in ids
            or row["audit"]["first_successor_state_id"] in ids
        ):
            raise ValueError("future set includes root or successor, or is invalid")
        key = row["future_set_key"]
        if future_set_key(ids) != key:
            raise ValueError("future-set key mismatch")
        if key in members and members[key] != ids:
            raise ValueError("duplicate set key has conflicting membership")
        members[key] = ids
    output = []
    for key, ids in sorted(members.items()):
        if any(state_id not in state_fingerprints for state_id in ids):
            raise ValueError("future set lacks structural fingerprint")
        descriptor = descriptor_from_fingerprints(
            [state_fingerprints[state_id] for state_id in ids]
        )
        output.append({
            "future_set_key": key,
            "member_state_ids": list(ids),
            "descriptor": list(descriptor),
        })
    return tuple(output)
