"""Gold-blind branch choices for product-only executable retrosynthesis."""

from __future__ import annotations

from collections import Counter
from collections import deque
from dataclasses import dataclass

from rdkit import Chem

from .benchmarks.reaction_tasks import canonical_side
from .retro_query import ExecutorAttemptError, ProductOnlyRetroQuery, QueryLimits
from .task_actions import TaskAction, TaskActionKind, chemical_action


def heavy_elements(smiles: str) -> tuple[tuple[str, int], ...]:
    """Count non-hydrogen atoms in a SMILES molecule multiset."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        raise ValueError("invalid molecule SMILES")
    counts = Counter(atom.GetSymbol() for atom in mol.GetAtoms()
                     if atom.GetAtomicNum() > 1)
    return tuple(sorted(counts.items()))


def candidate_introductions(
    products: tuple[str, ...],
    raw_beams: tuple[tuple[str, bool, float], ...],
) -> tuple[dict, ...]:
    """Choose one molecule that supplies an exact positive elemental deficit.

    Invalid and unfinished beam positions still occupy their original ranks.
    The scorer keeps the full raw slate for reporting; this function returns
    only branch-eligible introductions.
    """
    product_counts = dict(heavy_elements(".".join(products)))
    found: dict[str, dict] = {}
    for rank, (prediction, eos, _log_probability) in enumerate(raw_beams, 1):
        if not eos:
            continue
        try:
            precursors = canonical_side(prediction)
            if not precursors:
                continue
            candidate_counts = dict(heavy_elements(".".join(precursors)))
        except (ValueError, TypeError):
            continue
        delta = {element: candidate_counts.get(element, 0)
                 - product_counts.get(element, 0)
                 for element in product_counts.keys() | candidate_counts.keys()}
        if any(value < 0 for value in delta.values()):
            continue
        deficit = tuple(sorted((element, value) for element, value in delta.items()
                               if value > 0))
        if not deficit:
            continue
        for component in sorted(set(precursors)):
            if heavy_elements(component) != deficit or component in found:
                continue
            found[component] = {
                "smiles": component,
                "source_rank": rank,
                "status": "eligible",
                "candidate_precursors": precursors,
            }
    return tuple(sorted(found.values(),
                        key=lambda row: (row["source_rank"], row["smiles"])))


def frequency_introductions(
    train_rows: list[dict], *, limit: int,
) -> tuple[dict, ...]:
    """Rank training target species without product or development labels."""
    if limit < 0:
        raise ValueError("frequency limit must be nonnegative")
    counts: Counter[str] = Counter()
    for row in train_rows:
        for smiles in row["target_molecules"]:
            component = canonical_side(smiles)
            if len(component) != 1:
                raise ValueError("train target species must be one molecule")
            counts[component[0]] += 1
    ranked = sorted(counts, key=lambda smiles: (-counts[smiles], smiles))[:limit]
    return tuple({"smiles": smiles, "source_rank": rank,
                  "status": "frequency_control", "candidate_precursors": ()}
                 for rank, smiles in enumerate(ranked, 1))


@dataclass(frozen=True)
class SearchBudget:
    max_executor_calls: int = 64
    max_event_calls: int = 16
    max_events_per_branch: int = 2

    def __post_init__(self) -> None:
        if min(self.max_executor_calls, self.max_event_calls,
               self.max_events_per_branch) < 1:
            raise ValueError("search budgets must be positive")


def _node_key(query: ProductOnlyRetroQuery, budget: SearchBudget,
              executor_calls: int, event_calls: int) -> tuple:
    """Keep chemically equal nodes when their future action budgets differ."""
    limits = query.limits
    return (query.canonical_key,
            limits.max_introductions - len(query.introductions),
            limits.max_chemical_events - query.chemical_events,
            limits.max_executor_calls - query.executor_calls,
            limits.max_model_calls - query.model_calls,
            budget.max_executor_calls - executor_calls,
            budget.max_event_calls - event_calls)


def search_product(
    products: tuple[str, ...], branches: tuple[dict, ...], backend,
    budget: SearchBudget, *, max_events_per_expansion: int = 4,
) -> dict:
    """Run zero-introduction and candidate branches through the query layer.

    A queued node represents a separate query path. The outer counters charge
    every proposal request and every executor attempt across those paths.
    """
    if max_events_per_expansion < 1:
        raise ValueError("expansion width must be positive")
    result = {
        "status": "scored", "branches": [], "actions": [], "endpoints": [],
        "raw_event_count": 0, "accepted_events": 0,
        "executor_calls": 0, "event_model_calls": 0,
        "rejection_codes": {}, "unique_states": 0,
        "outer_remaining": {"executor_calls": budget.max_executor_calls,
                            "event_calls": budget.max_event_calls},
    }
    limits = QueryLimits(1, budget.max_events_per_branch,
                         budget.max_executor_calls, budget.max_event_calls)
    try:
        initial = ProductOnlyRetroQuery.start(products, limits,
                                              backend_id=backend.backend_id)
    except (ValueError, TypeError) as exc:
        result.update(status="invalid_product", error=f"{type(exc).__name__}: {exc}")
        return result

    queue = deque()
    seen: set[tuple] = set()
    all_states = {initial.canonical_key}
    endpoint_set: set[tuple[str, ...]] = set()
    ordered = ({"smiles": None, "source_rank": 0,
                "status": "zero_introduction", "candidate_precursors": ()},) + branches
    next_node = 0
    for branch_id, spec in enumerate(ordered):
        branch = {"branch_id": branch_id, "source_rank": spec["source_rank"],
                  "introduced_smiles": spec["smiles"], "status": spec["status"],
                  "candidate_precursors": list(spec["candidate_precursors"]),
                  "root_node_id": None, "endpoints": []}
        result["branches"].append(branch)
        query = initial
        if spec["smiles"] is not None:
            action = TaskAction(f"intro-{branch_id}",
                                TaskActionKind.INTRODUCE_SPECIES,
                                payload={"smiles": spec["smiles"]})
            try:
                moved = query.advance(action)
            except (ValueError, TypeError) as exc:
                branch["status"] = "invalid_introduction"
                branch["error"] = f"{type(exc).__name__}: {exc}"
                result["actions"].append({"kind": "introduction_rejected",
                                          "branch_id": branch_id,
                                          "smiles": spec["smiles"],
                                          "code": branch["error"]})
                continue
            query = moved.query
            result["actions"].append({"kind": "introduce_species",
                                      "branch_id": branch_id,
                                      "smiles": spec["smiles"],
                                      "code": moved.code,
                                      "state_key": query.canonical_key,
                                      "mapped_smiles": query.mapped_smiles})
        node_id = next_node
        next_node += 1
        branch["root_node_id"] = node_id
        key = (branch_id,) + _node_key(query, budget, 0, 0)
        seen.add(key)
        all_states.add(query.canonical_key)
        queue.append((branch_id, node_id, query))

    while queue and result["event_model_calls"] < budget.max_event_calls \
            and result["executor_calls"] < budget.max_executor_calls:
        branch_id, node_id, query = queue.popleft()
        if query.chemical_events >= budget.max_events_per_branch:
            continue
        try:
            called = query.record_model_call()
        except ValueError as exc:
            result["actions"].append({"kind": "model_budget_rejected",
                                      "branch_id": branch_id, "node_id": node_id,
                                      "code": str(exc)})
            continue
        result["event_model_calls"] += 1
        remaining = {"executor_calls": budget.max_executor_calls
                     - result["executor_calls"],
                     "event_calls": budget.max_event_calls
                     - result["event_model_calls"]}
        result["actions"].append({"kind": "model_call", "branch_id": branch_id,
                                  "node_id": node_id, "depth": query.chemical_events,
                                  "state_key": called.canonical_key,
                                  "mapped_smiles": called.mapped_smiles,
                                  "outer_remaining": remaining.copy()})
        try:
            session = backend.bind(
                state=called.state, occurrence=called.occurrence,
                species={item.species_id: item for item in called.species})
            events = tuple(session.propose_events(limit=max_events_per_expansion))
            if len(events) > max_events_per_expansion:
                raise ValueError("backend exceeded proposal width")
        except (ValueError, RuntimeError, TypeError) as exc:
            result["status"] = "backend_error"
            result["actions"].append({"kind": "backend_error",
                                      "branch_id": branch_id, "node_id": node_id,
                                      "code": f"{type(exc).__name__}: {exc}"})
            continue
        result["raw_event_count"] += len(events)
        for event_index, event in enumerate(events):
            if result["executor_calls"] >= budget.max_executor_calls:
                break
            try:
                attempted = called.advance(chemical_action(event), backend=backend)
            except ExecutorAttemptError as exc:
                result["executor_calls"] += 1
                result["status"] = "backend_error"
                result["actions"].append({"kind": "backend_error",
                                          "branch_id": branch_id,
                                          "node_id": node_id,
                                          "event_index": event_index,
                                          "event_id": event.event_id,
                                          "code": str(exc),
                                          "outer_remaining": {
                                              "executor_calls": budget.max_executor_calls
                                              - result["executor_calls"],
                                              "event_calls": budget.max_event_calls
                                              - result["event_model_calls"]}})
                continue
            except (ValueError, RuntimeError, TypeError) as exc:
                result["status"] = "backend_error"
                result["actions"].append({"kind": "backend_error",
                                          "branch_id": branch_id,
                                          "node_id": node_id,
                                          "event_index": event_index,
                                          "event_id": event.event_id,
                                          "code": f"{type(exc).__name__}: {exc}"})
                continue
            result["executor_calls"] += 1
            child = attempted.query
            record = {"kind": "chemical_event", "branch_id": branch_id,
                      "node_id": node_id, "event_index": event_index,
                      "event_id": event.event_id,
                      "depth": child.chemical_events,
                      "accepted": attempted.accepted, "code": attempted.code,
                      "state_key": child.canonical_key,
                      "mapped_smiles": child.mapped_smiles,
                      "local_remaining": {
                          "executor_calls": child.limits.max_executor_calls
                          - child.executor_calls,
                          "model_calls": child.limits.max_model_calls
                          - child.model_calls},
                      "outer_remaining": {
                          "executor_calls": budget.max_executor_calls
                          - result["executor_calls"],
                          "event_calls": budget.max_event_calls
                          - result["event_model_calls"]},
                      "child_node_id": None}
            result["actions"].append(record)
            if not attempted.accepted:
                counts = result["rejection_codes"]
                counts[attempted.code] = counts.get(attempted.code, 0) + 1
                continue
            result["accepted_events"] += 1
            all_states.add(child.canonical_key)
            finished = child.advance(TaskAction(
                f"finish-{branch_id}-{node_id}-{event_index}",
                TaskActionKind.FINISH))
            endpoint = finished.precursors
            if endpoint is None:
                raise ValueError("accepted event has no finish endpoint")
            result["actions"].append({"kind": "finish", "branch_id": branch_id,
                                      "node_id": node_id,
                                      "event_index": event_index,
                                      "depth": child.chemical_events,
                                      "endpoint": list(endpoint)})
            branch = result["branches"][branch_id]
            if list(endpoint) not in branch["endpoints"]:
                branch["endpoints"].append(list(endpoint))
            if endpoint not in endpoint_set:
                endpoint_set.add(endpoint)
                result["endpoints"].append(list(endpoint))
            if child.chemical_events >= budget.max_events_per_branch:
                continue
            key = (branch_id,) + _node_key(
                child, budget, result["executor_calls"],
                result["event_model_calls"])
            if key in seen:
                continue
            seen.add(key)
            record["child_node_id"] = next_node
            queue.append((branch_id, next_node, child))
            next_node += 1
    result["unique_states"] = len(all_states)
    result["outer_remaining"] = {
        "executor_calls": budget.max_executor_calls - result["executor_calls"],
        "event_calls": budget.max_event_calls - result["event_model_calls"],
    }
    return result
