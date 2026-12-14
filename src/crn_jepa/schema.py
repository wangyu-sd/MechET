"""Core chemistry-world ontology for CRN-JEPA.

These classes are data contracts, not claims of chemical feasibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Tuple


class Domain(str, Enum):
    SOLUTION_ORGANIC = "solution_organic"
    GAS_PHASE_ION = "gas_phase_ion"
    RADICAL = "radical"
    SURFACE_CATALYSIS = "surface_catalysis"
    ELECTROCHEMICAL = "electrochemical"
    UNKNOWN = "unknown"


class EventDirection(str, Enum):
    CHEMICAL_FORWARD = "chemical_forward"
    RETROSYNTHETIC_INVERSE = "retrosynthetic_inverse"
    DOMAIN_NATIVE = "domain_native"


class EvidenceKind(str, Enum):
    EXPERT_CURATED = "expert_curated"
    LITERATURE_PROPOSED = "literature_proposed"
    TEMPLATE_IMPUTED = "template_imputed"
    QM_SUPPORTED = "qm_supported"
    EXECUTOR_COUNTERFACTUAL = "executor_counterfactual"
    EXPERIMENTAL_ENDPOINT = "experimental_endpoint"
    LITERATURE_ENDPOINT = "literature_endpoint"
    TEACHER_ENDPOINT = "teacher_endpoint"
    EXPERIMENTAL = "experimental"
    CALCULATED = "calculated"
    KINETIC_FIT = "kinetic_fit"
    SPECTRAL_OBSERVATION = "spectral_observation"


@dataclass(frozen=True)
class Species:
    species_id: str
    canonical_smiles: str
    formal_charge: int = 0
    multiplicity: int | None = None
    isotope_signature: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.species_id:
            raise ValueError("species_id must be non-empty")
        if not self.canonical_smiles:
            raise ValueError("canonical_smiles must be non-empty")


@dataclass(frozen=True)
class SpeciesInstance:
    instance_id: str
    species_id: str
    role: str = "participant"
    count: int = 1

    def __post_init__(self) -> None:
        if not self.instance_id:
            raise ValueError("instance_id must be non-empty")
        if not self.species_id:
            raise ValueError("species_id must be non-empty")
        if self.count < 1:
            raise ValueError("count must be >= 1")


@dataclass(frozen=True)
class Context:
    """Chemically meaningful state context plus non-semantic provenance.

    metadata is audit/provenance only. It is deliberately excluded from
    semantic state identity and from model context features.
    """

    domain: Domain = Domain.UNKNOWN
    phase: str | None = None
    solvent: Tuple[str, ...] = ()
    catalyst: Tuple[str, ...] = ()
    additives: Tuple[str, ...] = ()
    temperature_k: float | None = None
    pressure_pa: float | None = None
    ionization_mode: str | None = None
    precursor_adduct: str | None = None
    collision_energy: float | None = None
    instrument_family: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def semantic_identity(self) -> dict[str, Any]:
        """Return only chemistry/domain fields that may define a world state."""
        return {
            "domain": self.domain.value,
            "phase": self.phase,
            "solvent": tuple(sorted(self.solvent)),
            "catalyst": tuple(sorted(self.catalyst)),
            "additives": tuple(sorted(self.additives)),
            "temperature_k": self.temperature_k,
            "pressure_pa": self.pressure_pa,
            "ionization_mode": self.ionization_mode,
            "precursor_adduct": self.precursor_adduct,
            "collision_energy": self.collision_energy,
            "instrument_family": self.instrument_family,
        }


@dataclass(frozen=True)
class ReactionState:
    state_id: str
    species: Tuple[SpeciesInstance, ...]
    context: Context = field(default_factory=Context)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.state_id:
            raise ValueError("state_id must be non-empty")
        if not self.species:
            raise ValueError("ReactionState must contain at least one species instance")
        ids = [item.instance_id for item in self.species]
        if len(ids) != len(set(ids)):
            raise ValueError("species instance IDs must be unique within a state")


@dataclass(frozen=True)
class ElectronMove:
    """One source-native electronic move with map-invariant site descriptors."""

    move_type: str
    source: str | None
    sink: str | None
    electron_delta: int = 0
    charge_delta: int = 0
    radical_delta: int = 0
    source_site_code: int | None = None
    sink_site_code: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.move_type:
            raise ValueError("move_type must be non-empty")
        for value in (self.source_site_code, self.sink_site_code):
            if value is not None and int(value) < 0:
                raise ValueError("site codes must be non-negative")


@dataclass(frozen=True)
class ElectronEvent:
    """Chemical CRN hyperedge connecting one ReactionState to another."""

    event_id: str
    source_state_id: str
    target_state_id: str | None
    consumed_instance_ids: Tuple[str, ...]
    produced_instance_ids: Tuple[str, ...]
    moves: Tuple[ElectronMove, ...]
    evidence: EvidenceKind
    source_dataset: str
    source_record_id: str
    event_family: str = "unknown"
    domain: Domain = Domain.UNKNOWN
    direction: EventDirection = EventDirection.DOMAIN_NATIVE
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty")
        if not self.source_state_id:
            raise ValueError("source_state_id must be non-empty")
        if not self.source_dataset:
            raise ValueError("source_dataset must be non-empty")
        if not self.source_record_id:
            raise ValueError("source_record_id must be non-empty")
        if not self.moves:
            raise ValueError("ElectronEvent requires at least one electronic move")
