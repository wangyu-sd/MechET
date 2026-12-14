"""Pure selection and canonical-state evidence for the compact M3 v3 gate."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import re
from typing import Mapping

from .canonical_landscape_v3 import (
    CanonicalChemicalState, CanonicalStateCensored,
    CanonicalStateOutOfDomain,
)
from .exact_landscape import candidate_count as flow_candidate_count
from .exact_landscape import polar_primitive_moves
from .exact_landscape_v3 import enumerate_successors_v3
from .landscape_semantics import LandscapeContext, LandscapeMappedOccurrence


GRAMMAR_ID = "FLOW_TWO_ELECTRON_K_LE_2_V3"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_KEY = re.compile(r"landscape-state-v2\.11\.2-candidate:[0-9a-f]{64}\Z")
_CONTEXT = LandscapeContext.from_evidence({"domain": "solution_organic"})
DEFAULT_CONTROLS = {
    "positive": {
        "map_component_order": ["[CH3:1][CH3:2].[OH2:3]",
                                "[OH2:93].[CH3:42][CH3:11]"],
        "symmetric_labels": ["[CH3:1][CH3:2]", "[CH3:2][CH3:1]"],
        "kekule": ["c1ccccc1", "C1=CC=CC=C1"],
        "resonance": ["NC=O", "[NH2+]=C[O-]"],
        "explicit_hetero_h": ["[H:1][O:2][CH3:3]", "[CH3:8][OH:9]"],
    },
    "negative": {
        "formal_charge": ["CO", "C[O-]"],
        "protonation": ["CN", "C[NH3+]"],
        "tautomer": ["CC(=O)C", "CC(O)=C"],
        "known_stereo": ["F[C@H](Cl)Br", "F[C@@H](Cl)Br"],
    },
    "local_replays": {"ethane": ["CC", 5], "water": ["O", 65]},
}


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def select_natural_groups(
    group_rows: list[list], *, candidate_count: int, limit: int = 64,
) -> tuple[dict, ...]:
    """SHA-rank historical duplicate groups without reading v2.13 outcomes."""
    if (not isinstance(group_rows, list)
            or type(candidate_count) is not int or candidate_count < 1
            or type(limit) is not int or limit < 1):
        raise ValueError("invalid natural selection bounds")
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for row in group_rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("malformed natural group row")
        key, target_sha, first, multiplicity = row
        if (not isinstance(key, str) or _KEY.fullmatch(key) is None
                or not isinstance(target_sha, str)
                or _SHA.fullmatch(target_sha) is None
                or type(first) is not int or not 0 <= first < candidate_count
                or type(multiplicity) is not int or multiplicity < 1
                or (key, target_sha) in seen):
            raise ValueError("malformed or duplicate natural group row")
        seen.add((key, target_sha))
        grouped[key].append({
            "mapped_target_sha256": target_sha,
            "candidate_index": first,
            "multiplicity": multiplicity,
        })
    ranked = []
    for key, occurrences in grouped.items():
        if len(occurrences) < 2:
            continue
        selected = sorted(occurrences, key=lambda item: (
            item["candidate_index"], item["mapped_target_sha256"]))[:2]
        digest = sha256(("m3-v3-natural-v1:" + key).encode("utf-8")).hexdigest()
        ranked.append((digest, key, selected))
    ranked.sort(key=lambda item: (item[0], item[1]))
    if len(ranked) < limit:
        raise ValueError("insufficient natural duplicate groups")
    return tuple({"rank": rank, "target_state_key": key,
                  "occurrences": selected}
                 for rank, (_, key, selected) in enumerate(ranked[:limit]))


def candidate_inventory(state: CanonicalChemicalState) -> dict:
    """Commit to the complete ordered FLOW grammar before successor execution."""
    if not isinstance(state, CanonicalChemicalState):
        raise TypeError("candidate inventory requires canonical v3 state")
    substrate = state.action_substrate()
    keys = [move.key() for move in polar_primitive_moves(substrate)]
    value = {
        "grammar_id": GRAMMAR_ID,
        "substrate": substrate,
        "ordered_primitive_keys": keys,
        "primitive_count": len(keys),
        "candidate_count": flow_candidate_count(len(keys)),
    }
    value["sha256"] = sha256(canonical_bytes(value)).hexdigest()
    return value


def _side_evidence(source: LandscapeMappedOccurrence) -> dict:
    empty = {"state_key": None, "payload_sha256": None,
             "substrate_sha256": None, "inventory_sha256": None,
             "primitive_count": None, "candidate_count": None}
    try:
        state = CanonicalChemicalState.from_occurrence(source)
        inventory = candidate_inventory(state)
    except CanonicalStateOutOfDomain as error:
        return {"status": "OUT_OF_DOMAIN", "reason": str(error), **empty}
    except CanonicalStateCensored as error:
        return {"status": "UNKNOWN", "reason": str(error), **empty}
    except (RuntimeError, TypeError, ValueError):
        return {"status": "UNVERIFIABLE", "reason": "PROJECTION_ERROR", **empty}
    return {
        "status": "AVAILABLE", "reason": None,
        "state_key": state.key,
        "payload_sha256": sha256(canonical_bytes(state.to_payload())).hexdigest(),
        "substrate_sha256": sha256(inventory["substrate"].encode()).hexdigest(),
        "inventory_sha256": inventory["sha256"],
        "primitive_count": inventory["primitive_count"],
        "candidate_count": inventory["candidate_count"],
    }


def natural_pair_evidence(
    left: LandscapeMappedOccurrence, right: LandscapeMappedOccurrence,
) -> dict:
    """Project two occurrences separately; report only canonical hashes."""
    if (not isinstance(left, LandscapeMappedOccurrence)
            or not isinstance(right, LandscapeMappedOccurrence)):
        raise TypeError("natural pair requires mapped occurrences")
    first, second = _side_evidence(left), _side_evidence(right)
    statuses = {first["status"], second["status"]}
    if "UNVERIFIABLE" in statuses:
        status = "UNVERIFIABLE"
    elif "UNKNOWN" in statuses:
        status = "UNKNOWN"
    elif "OUT_OF_DOMAIN" in statuses:
        status = "OUT_OF_DOMAIN"
    elif first["state_key"] != second["state_key"]:
        status = "V3_DISTINCT_STATE"
    elif any(first[name] != second[name] for name in (
            "payload_sha256", "substrate_sha256", "inventory_sha256",
            "primitive_count", "candidate_count")):
        status = "V3_INVENTORY_MISMATCH"
    else:
        status = "V3_SAME_STATE"
    return {"status": status, "left": first, "right": second}


def _local_summary(state: CanonicalChemicalState, budget: int) -> dict:
    result = enumerate_successors_v3(state, max_event_attempts=budget)
    return {
        "complete": result.complete,
        "censor_reason": result.censor_reason,
        "candidate_count": result.candidate_count,
        "attempted_count": result.attempted_count,
        "executor_accepted_count": result.executor_accepted_count,
        "executor_rejected_count": result.executor_rejected_count,
        "executor_rejection_counts": dict(result.executor_rejection_counts),
        "domain_rejection_counts": dict(result.domain_rejection_counts),
        "ordered_event_keys": [event.key for event, _ in result.successors],
    }


def control_evidence(controls: Mapping) -> dict:
    """Check declared representation classes and repeated complete local runs."""
    if (not isinstance(controls, Mapping)
            or set(controls) != {"positive", "negative", "local_replays"}
            or any(not isinstance(controls[name], Mapping)
                   for name in controls)):
        raise ValueError("invalid v3 controls")
    positive = {}
    for name, pair in controls["positive"].items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("invalid positive control pair")
        left, right = (CanonicalChemicalState.from_smiles(item, _CONTEXT)
                       for item in pair)
        left_inv, right_inv = candidate_inventory(left), candidate_inventory(right)
        equal = (canonical_bytes(left.to_payload()) == canonical_bytes(right.to_payload())
                 and left.key == right.key
                 and left_inv["substrate"] == right_inv["substrate"]
                 and left_inv["sha256"] == right_inv["sha256"])
        positive[name] = {"passed": equal, "left_key": left.key,
                          "right_key": right.key,
                          "inventory_sha256": left_inv["sha256"] if equal else None}
    negative = {}
    for name, pair in controls["negative"].items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("invalid negative control pair")
        left, right = (CanonicalChemicalState.from_smiles(item, _CONTEXT)
                       for item in pair)
        negative[name] = {"passed": left.key != right.key,
                          "left_key": left.key, "right_key": right.key}
    local = {}
    for name, item in controls["local_replays"].items():
        if (not isinstance(item, (list, tuple)) or len(item) != 2
                or type(item[1]) is not int or item[1] < 0):
            raise ValueError("invalid local replay control")
        state = CanonicalChemicalState.from_smiles(item[0], _CONTEXT)
        first, second = _local_summary(state, item[1]), _local_summary(state, item[1])
        local[name] = {**first, "repeated_equal": first == second,
                       "complete": first["complete"] and second["complete"],
                       "replay_complete": [first["complete"], second["complete"]],
                       "replay_censor_reasons": [first["censor_reason"],
                                                 second["censor_reason"]]}
    return {
        "positive": positive, "negative": negative, "local_replays": local,
        "positive_passed": all(item["passed"] for item in positive.values()),
        "negative_passed": all(item["passed"] for item in negative.values()),
        "inventory_passed": all(item["complete"] and item["repeated_equal"]
                                for item in local.values()),
    }
