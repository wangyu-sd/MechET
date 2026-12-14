"""Product-only retrosynthesis controls around an executable chemical world.

The query observes the requested products and proposed control/chemical
actions. It never receives the reference precursors or reference event. Atom
maps are fresh, private executor handles; canonical state identity is map-free.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from rdkit import Chem

from .benchmarks.reaction_tasks import canonical_side
from .chemistry.rdkit_backend import atom_maps, mapped_state_to_records, parse_smiles
from .execution import ExecutionBackend, ExecutionOccurrence
from .ids import stable_hash
from .schema import Context, Domain, EventDirection, ReactionState, Species
from .task_actions import TaskAction, TaskActionKind


@dataclass(frozen=True)
class QueryLimits:
    max_introductions: int
    max_chemical_events: int
    max_executor_calls: int
    max_model_calls: int

    def __post_init__(self) -> None:
        if (self.max_introductions < 0 or self.max_chemical_events < 1
                or self.max_executor_calls < self.max_chemical_events
                or self.max_model_calls < 1):
            raise ValueError("invalid product-only query budgets")


@dataclass(frozen=True)
class QueryAdvance:
    query: "ProductOnlyRetroQuery"
    accepted: bool
    code: str
    precursors: tuple[str, ...] | None = None


class ExecutorAttemptError(RuntimeError):
    """An executor call occurred but its application or successor failed."""


@dataclass(frozen=True)
class ProductOnlyRetroQuery:
    target_products: tuple[str, ...]
    state: ReactionState
    occurrence: ExecutionOccurrence
    species: tuple[Species, ...]
    limits: QueryLimits
    introductions: tuple[str, ...] = ()
    chemical_events: int = 0
    executor_calls: int = 0
    model_calls: int = 0
    finished: bool = False

    @classmethod
    def start(cls, products: Sequence[str], limits: QueryLimits, *,
              backend_id: str = "mechet_electron_v1") -> "ProductOnlyRetroQuery":
        if not products or any(not isinstance(item, str) or not item for item in products):
            raise ValueError("product-only query requires product SMILES")
        for item in products:
            if any(atom.GetAtomMapNum() for atom in parse_smiles(item).GetAtoms()):
                raise ValueError("product-only query must not carry atom maps")
        target = canonical_side(".".join(products))
        mol = parse_smiles(".".join(target))
        for number, atom in enumerate(mol.GetAtoms(), start=1):
            atom.SetAtomMapNum(number)
        mapped = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        context = Context(domain=Domain.SOLUTION_ORGANIC)
        species, state = mapped_state_to_records(mapped, context=context)
        query_id = stable_hash({"target_products": target}, prefix="retro-query")
        occurrence = ExecutionOccurrence(
            occurrence_id=stable_hash({"query_id": query_id,
                                       "mapped_smiles": mapped}, prefix="occ"),
            canonical_state_id=state.state_id,
            backend=backend_id,
            source_dataset="pr17_product_only_query",
            source_record_id=query_id,
            private_payload={"mapped_smiles": mapped},
        )
        return cls(target, state, occurrence, species, limits)

    @property
    def mapped_smiles(self) -> str:
        return str(self.occurrence.private_payload["mapped_smiles"])

    @property
    def canonical_key(self) -> str:
        """Map-independent chemistry key; search dominance also checks budget."""
        return self.state.state_id

    def record_model_call(self) -> "ProductOnlyRetroQuery":
        if self.finished:
            raise ValueError("query already finished")
        if self.model_calls >= self.limits.max_model_calls:
            raise ValueError("model-call budget exhausted")
        return replace(self, model_calls=self.model_calls + 1)

    def _with_mapped_state(self, mapped: str, action: TaskAction) -> "ProductOnlyRetroQuery":
        species, state = mapped_state_to_records(mapped, context=self.state.context)
        occurrence = ExecutionOccurrence(
            occurrence_id=stable_hash({"parent_occurrence": self.occurrence.occurrence_id,
                                       "action_id": action.action_id,
                                       "mapped_smiles": mapped}, prefix="occ"),
            canonical_state_id=state.state_id,
            backend=self.occurrence.backend,
            source_dataset=self.occurrence.source_dataset,
            source_record_id=self.occurrence.source_record_id,
            private_payload={"mapped_smiles": mapped},
            metadata={"control_action_id": action.action_id},
        )
        return replace(self, state=state, occurrence=occurrence, species=species)

    def _introduce(self, action: TaskAction) -> QueryAdvance:
        if len(self.introductions) >= self.limits.max_introductions:
            raise ValueError("introduction budget exhausted")
        smiles = action.payload.get("smiles")
        if not isinstance(smiles, str) or not smiles:
            raise ValueError("introduction requires candidate SMILES")
        mol = parse_smiles(smiles)
        if any(atom.GetAtomMapNum() for atom in mol.GetAtoms()):
            raise ValueError("introduced species must not carry atom maps")
        if len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError("one introduction must contain one species")
        canonical = canonical_side(smiles)[0]
        mol = parse_smiles(canonical)
        first_map = max(atom_maps(self.mapped_smiles)) + 1
        for number, atom in enumerate(mol.GetAtoms(), start=first_map):
            atom.SetAtomMapNum(number)
        fragment = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        next_query = self._with_mapped_state(
            self.mapped_smiles + "." + fragment, action)
        next_query = replace(next_query,
                             introductions=self.introductions + (canonical,))
        return QueryAdvance(next_query, True, "INTRODUCED")

    def _execute(self, action: TaskAction, backend: ExecutionBackend | None) -> QueryAdvance:
        if backend is None or backend.backend_id != self.occurrence.backend:
            raise ValueError("matching chemical backend required")
        if self.chemical_events >= self.limits.max_chemical_events:
            raise ValueError("chemical-event budget exhausted")
        if self.executor_calls >= self.limits.max_executor_calls:
            raise ValueError("executor budget exhausted")
        event = action.event
        assert event is not None  # TaskAction enforces this pairing.
        if event.direction is not EventDirection.RETROSYNTHETIC_INVERSE:
            raise ValueError("retro query requires inverse chemical event")
        if event.source_state_id != self.state.state_id:
            raise ValueError("chemical event belongs to another state")
        if event.metadata.get("source_occurrence_id") != self.occurrence.occurrence_id:
            raise ValueError("chemical event belongs to another occurrence")
        session = backend.bind(
            state=self.state, occurrence=self.occurrence,
            species={item.species_id: item for item in self.species})
        try:
            step = session.apply(event)
        except (ValueError, RuntimeError, TypeError) as exc:
            raise ExecutorAttemptError(
                f"{type(exc).__name__}: {exc}") from exc
        counted = replace(self, executor_calls=self.executor_calls + 1)
        if not step.accepted:
            return QueryAdvance(counted, False, step.code or "EXECUTOR_REJECTED")
        try:
            if step.target_state is None or step.target_occurrence is None:
                raise ValueError("accepted executor step lacks successor")
            mapped = step.target_occurrence.private_payload.get("mapped_smiles")
            if not isinstance(mapped, str) or not mapped:
                raise ValueError("accepted executor successor lacks mapped state")
            species, derived_state = mapped_state_to_records(
                mapped, context=self.state.context)
            if (derived_state.state_id != step.target_state.state_id
                    or step.target_occurrence.canonical_state_id != derived_state.state_id):
                raise ValueError("executor successor canonical state mismatch")
        except (ValueError, RuntimeError, TypeError) as exc:
            raise ExecutorAttemptError(
                f"{type(exc).__name__}: {exc}") from exc
        return QueryAdvance(replace(
            counted, state=step.target_state, occurrence=step.target_occurrence,
            species=species, chemical_events=self.chemical_events + 1),
            True, step.code or "PASS")

    def advance(self, action: TaskAction, *,
                backend: ExecutionBackend | None = None) -> QueryAdvance:
        if self.finished:
            raise ValueError("query already finished")
        if action.kind is TaskActionKind.INTRODUCE_SPECIES:
            return self._introduce(action)
        if action.kind is TaskActionKind.CHEMICAL_EVENT:
            return self._execute(action, backend)
        if action.kind is TaskActionKind.FINISH:
            if self.chemical_events < 1:
                raise ValueError("finish requires a chemical event")
            return QueryAdvance(replace(self, finished=True), True, "FINISHED",
                                canonical_side(self.mapped_smiles))
        if action.kind is TaskActionKind.ABSTAIN:
            return QueryAdvance(replace(self, finished=True), True, "ABSTAINED")
        raise ValueError("unsupported query action")
