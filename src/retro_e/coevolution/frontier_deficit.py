"""Unsolved Frontier Deficit Analyzer for Retro-E-Plan Co-Evolution.

Gives the Co-Evolution Agent an intrinsic scientific drive: instead of merely
tuning RL hyperparameters on solved benchmarks, it diagnoses *why* unsolved
molecules fail (bridged polycyclic cages, macrocycles, poly-chiral/glycosides,
open-shell 1e- targets, organometallics) and emits typed AcquisitionDirectives
to expand the Stage-2 curriculum and operator space.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from ..chemistry.electron_substrate import ElectronMode
from ..rewards.router import Stage2TaskType


_ORGANIC_ATOMIC_NUMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}


class PhysicsDeficitCategory(str, Enum):
    """Physical/mechanistic failure boundary taxonomy for unsolved targets."""

    BRIDGED_POLYCYCLIC_CAGE = "bridged_polycyclic_cage"
    MACROCYCLE = "macrocycle"
    POLY_CHIRAL_GLYCOSIDE = "poly_chiral_glycoside"
    ORGANOMETALLIC_OR_INORGANIC = "organometallic_or_inorganic"
    RADICAL_1E_OR_PHOTO = "radical_1e_or_photo"
    OTHER = "other"


@dataclass(frozen=True)
class AcquisitionDirective:
    """Actionable expansion directive emitted by the Frontier Deficit Analyzer."""

    category: PhysicsDeficitCategory
    deficit_fraction: float
    deficit_count: int
    recommended_electron_mode: ElectronMode
    recommended_task_type: Stage2TaskType
    target_domain: str
    suggested_corpora: Tuple[str, ...]
    sampling_boost: float
    rationale: str


@dataclass(frozen=True)
class FrontierDeficitReport:
    """Summary of physics-boundary failures across a batch of unsolved targets."""

    total_unsolved: int
    parsed_count: int
    category_counts: Dict[PhysicsDeficitCategory, int]
    category_fractions: Dict[PhysicsDeficitCategory, float]
    example_smiles: Dict[PhysicsDeficitCategory, Tuple[str, ...]]
    directives: Tuple[AcquisitionDirective, ...] = field(default_factory=tuple)

    def dominant_category(self) -> Optional[PhysicsDeficitCategory]:
        if not self.category_counts:
            return None
        return max(self.category_counts.items(), key=lambda kv: kv[1])[0]


def classify_target_deficit(smiles: str) -> Optional[PhysicsDeficitCategory]:
    """Classify an unsolved molecule SMILES into its primary physical boundary."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # 1. Explicit open-shell / radical species
    if any(atom.GetNumRadicalElectrons() > 0 for atom in mol.GetAtoms()):
        return PhysicsDeficitCategory.RADICAL_1E_OR_PHOTO

    # 2. Organometallic or non-organic heteroatom core
    if any(atom.GetAtomicNum() not in _ORGANIC_ATOMIC_NUMS for atom in mol.GetAtoms()):
        return PhysicsDeficitCategory.ORGANOMETALLIC_OR_INORGANIC

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    n_rings = len(atom_rings)
    max_ring_size = max((len(r) for r in atom_rings), default=0)

    # 3. Macrocycles (>= 12-membered ring)
    if max_ring_size >= 12:
        return PhysicsDeficitCategory.MACROCYCLE

    # 4. Bridged / spiro / 3D polycyclic cages (avoid misclassifying flat 4-ring polyaromatics)
    n_bridgehead = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    if n_bridgehead >= 2 or n_spiro >= 1 or (n_rings >= 4 and fsp3 >= 0.25):
        return PhysicsDeficitCategory.BRIDGED_POLYCYCLIC_CAGE

    # 5. Dense stereochemical / glycoside targets (>= 4 chiral centers)
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    if len(chiral_centers) >= 4:
        return PhysicsDeficitCategory.POLY_CHIRAL_GLYCOSIDE

    # 6. Closed-shell radical/photoredox-demanding motifs (quaternary sp3 C or strained 3/4-membered rings)
    has_quat_sp3 = any(
        a.GetAtomicNum() == 6
        and a.GetHybridization() == Chem.HybridizationType.SP3
        and sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() == 6) >= 4
        for a in mol.GetAtoms()
    )
    if has_quat_sp3:
        return PhysicsDeficitCategory.RADICAL_1E_OR_PHOTO

    return PhysicsDeficitCategory.OTHER


_DIRECTIVE_SPECS = {
    PhysicsDeficitCategory.BRIDGED_POLYCYCLIC_CAGE: (
        ElectronMode.UNIFIED_1E_2E,
        Stage2TaskType.ELEMENTARY_1E_2E,
        "elementary_1e_2e",
        ("radical_1e_hat_bde", "atom_mapped_radical_polar_ea", "rmechdb", "pmechdb"),
        "Bridged polycyclic cages require radical/pericyclic/C-H activation disconnections beyond 2e- polar steps.",
    ),
    PhysicsDeficitCategory.MACROCYCLE: (
        ElectronMode.UNIFIED_1E_2E,
        Stage2TaskType.ENDPOINT_FRONTIER,
        "biocatalysis_and_hard",
        ("rhea", "fda_unsolved_macrocycles", "pd_ch_activation"),
        "Macrocycles require RCM, macrolactonization, and late-stage ring-closing operators.",
    ),
    PhysicsDeficitCategory.POLY_CHIRAL_GLYCOSIDE: (
        ElectronMode.UNIFIED_1E_2E,
        Stage2TaskType.ENDPOINT_FRONTIER,
        "asymmetric_catalysis",
        ("asymmetric_electro_ch", "rhea", "fda_unsolved_poly_chiral"),
        "Poly-chiral and glycosidic targets require asymmetric catalysis and stereoselective biocatalysis.",
    ),
    PhysicsDeficitCategory.RADICAL_1E_OR_PHOTO: (
        ElectronMode.UNIFIED_1E_2E,
        Stage2TaskType.ELEMENTARY_1E_2E,
        "elementary_1e_2e",
        ("radical_1e_hat_bde", "atom_mapped_radical_polar_ea", "chemselml_radical_ch", "rmechdb"),
        "Open-shell and quaternary-sp3 targets require 1e- homolysis, HAT, and photoredox SET operators.",
    ),
    PhysicsDeficitCategory.ORGANOMETALLIC_OR_INORGANIC: (
        ElectronMode.UNIFIED_1E_2E,
        Stage2TaskType.ENDPOINT_FRONTIER,
        "asymmetric_catalysis",
        ("pd_ch_activation", "asymmetric_electro_ch"),
        "Organometallic substrates require transition-metal C-H activation and cross-coupling priors.",
    ),
}


class FrontierDeficitAnalyzer:
    """Diagnoses unsolved targets and produces autonomous expansion directives."""

    def __init__(
        self,
        *,
        trigger_fraction: float = 0.12,
        max_examples_per_category: int = 5,
    ) -> None:
        self.trigger_fraction = float(trigger_fraction)
        self.max_examples_per_category = int(max_examples_per_category)

    def analyze(self, unsolved_smiles: Iterable[str]) -> FrontierDeficitReport:
        smiles_list = [s.strip() for s in unsolved_smiles if s and s.strip()]
        counts: Counter[PhysicsDeficitCategory] = Counter()
        examples: Dict[PhysicsDeficitCategory, List[str]] = {}
        parsed = 0

        for smi in smiles_list:
            cat = classify_target_deficit(smi)
            if cat is None:
                continue
            parsed += 1
            counts[cat] += 1
            bucket = examples.setdefault(cat, [])
            if len(bucket) < self.max_examples_per_category:
                bucket.append(smi)

        denom = max(parsed, 1)
        fractions: Dict[PhysicsDeficitCategory, float] = {
            cat: counts.get(cat, 0) / denom for cat in PhysicsDeficitCategory
        }

        directives: List[AcquisitionDirective] = []
        for cat, count in counts.most_common():
            frac = count / denom
            if cat not in _DIRECTIVE_SPECS or frac < self.trigger_fraction:
                continue
            mode, task_type, domain, corpora, rationale = _DIRECTIVE_SPECS[cat]
            boost = min(0.25, round(0.05 + 0.5 * frac, 4))
            directives.append(
                AcquisitionDirective(
                    category=cat,
                    deficit_fraction=round(frac, 4),
                    deficit_count=count,
                    recommended_electron_mode=mode,
                    recommended_task_type=task_type,
                    target_domain=domain,
                    suggested_corpora=corpora,
                    sampling_boost=boost,
                    rationale=rationale,
                )
            )

        return FrontierDeficitReport(
            total_unsolved=len(smiles_list),
            parsed_count=parsed,
            category_counts=dict(counts),
            category_fractions=fractions,
            example_smiles={k: tuple(v) for k, v in examples.items()},
            directives=tuple(directives),
        )
