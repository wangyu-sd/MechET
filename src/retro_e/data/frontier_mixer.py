"""Unified Stage-2 Multi-Domain Frontier Curriculum Mixer for Retro-E-Plan.

Loads real open-access frontier reaction corpora deployed on shared Ceph storage
(`radical_1e_hat_bde`, `atom_mapped_radical_polar_ea`, `asymmetric_art`,
`asymmetric_ch_sp3`, `asymmetric_electro_ch`, `rhea`, plus future `rmechdb` /
`pmechdb` drop-ins) and produces deterministic weighted Stage-2 training batches.
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from ..chemistry.electron_substrate import ElectronMode
from ..rewards.router import Stage2TaskType


class FrontierDomain(str, Enum):
    """Five-domain Stage-2 post-training curriculum taxonomy."""

    MULTISTEP_TREE = "multistep_tree"
    ELEMENTARY_1E_2E = "elementary_1e_2e"
    ASYMMETRIC_CATALYSIS = "asymmetric_catalysis"
    ORD_FRONTIER = "ord_frontier"
    BIOCATALYSIS_AND_HARD = "biocatalysis_and_hard"


@dataclass(frozen=True)
class Stage2Record:
    """Normalized Stage-2 post-training example across all 5 domains."""

    record_id: str
    domain: FrontierDomain
    task_type: Stage2TaskType
    electron_mode: ElectronMode
    reactants_smiles: str
    product_smiles: str
    reagent_smiles: str = ""
    ee_percent: Optional[float] = None
    barrier_kcal: Optional[float] = None
    source_dataset: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)


def _split_rxn_smiles(rxn: str) -> tuple[str, str, str]:
    """Split `reactants>reagents>products` or `reactants>>products`."""
    parts = rxn.strip().split(">")
    if len(parts) == 3:
        return parts[0].strip(), parts[1].strip(), parts[2].strip()
    if len(parts) == 2:
        return parts[0].strip(), "", parts[1].strip()
    return rxn.strip(), "", ""


def _safe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


class FrontierCorpusLoader:
    """Parsers for real Ceph frontier reaction corpora."""

    @staticmethod
    def load_radical_hat_bde(csv_path: str | Path, *, limit: Optional[int] = None) -> List[Stage2Record]:
        """Load `radical_1e_hat_bde/data/reactivity_database_mapped.csv`."""
        records: List[Stage2Record] = []
        path = Path(csv_path)
        if not path.is_file():
            return records
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                if limit is not None and len(records) >= limit:
                    break
                rxn = (row.get("rxn_smiles") or "").strip()
                if ">>" not in rxn:
                    continue
                reactants, reagents, products = _split_rxn_smiles(rxn)
                if not reactants or not products:
                    continue
                records.append(
                    Stage2Record(
                        record_id=f"hat_bde_{row.get('rxn_id', idx)}",
                        domain=FrontierDomain.ELEMENTARY_1E_2E,
                        task_type=Stage2TaskType.ELEMENTARY_1E_2E,
                        electron_mode=ElectronMode.UNIFIED_1E_2E,
                        reactants_smiles=reactants,
                        product_smiles=products,
                        reagent_smiles=reagents,
                        barrier_kcal=_safe_float(row.get("DG_TS")),
                        source_dataset="radical_1e_hat_bde",
                    )
                )
        return records

    @staticmethod
    def load_radical_polar_ea(csv_path: str | Path, *, limit: Optional[int] = None) -> List[Stage2Record]:
        """Load `atom_mapped_radical_polar_ea/data/rad6re.csv` (or `e2sn2.csv`)."""
        records: List[Stage2Record] = []
        path = Path(csv_path)
        if not path.is_file():
            return records
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                if limit is not None and len(records) >= limit:
                    break
                rxn = (row.get("AAM") or row.get("rxn_smiles") or "").strip()
                if ">" not in rxn:
                    continue
                reactants, reagents, products = _split_rxn_smiles(rxn)
                if not reactants or not products:
                    continue
                records.append(
                    Stage2Record(
                        record_id=f"rad_polar_{path.stem}_{idx}",
                        domain=FrontierDomain.ELEMENTARY_1E_2E,
                        task_type=Stage2TaskType.ELEMENTARY_1E_2E,
                        electron_mode=ElectronMode.UNIFIED_1E_2E,
                        reactants_smiles=reactants,
                        product_smiles=products,
                        reagent_smiles=reagents,
                        barrier_kcal=_safe_float(row.get("dh") or row.get("ea")),
                        source_dataset=f"atom_mapped_radical_polar_ea/{path.stem}",
                    )
                )
        return records

    @staticmethod
    def load_asymmetric_art(csv_path: str | Path, *, limit: Optional[int] = None) -> List[Stage2Record]:
        """Load `asymmetric_art/dataset/ART_ind.csv` (alkene + ligand + substrate -> ee)."""
        records: List[Stage2Record] = []
        path = Path(csv_path)
        if not path.is_file():
            return records
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                if limit is not None and len(records) >= limit:
                    break
                alkene = (row.get("alkene") or "").strip()
                substrate = (row.get("substrate") or "").strip()
                ligand = (row.get("ligand") or "").strip()
                if not alkene:
                    continue
                reactants = ".".join(p for p in (alkene, substrate) if p)
                records.append(
                    Stage2Record(
                        record_id=f"art_ind_{idx}",
                        domain=FrontierDomain.ASYMMETRIC_CATALYSIS,
                        task_type=Stage2TaskType.ENDPOINT_FRONTIER,
                        electron_mode=ElectronMode.UNIFIED_1E_2E,
                        reactants_smiles=reactants,
                        product_smiles="",
                        reagent_smiles=ligand,
                        ee_percent=_safe_float(row.get("ee")),
                        source_dataset="asymmetric_art",
                    )
                )
        return records

    @staticmethod
    def load_rhea_tsv(tsv_path: str | Path, *, limit: Optional[int] = None) -> List[Stage2Record]:
        """Load `rhea/rhea-reaction-smiles.tsv` (balanced biocatalytic reactions)."""
        records: List[Stage2Record] = []
        path = Path(tsv_path)
        if not path.is_file():
            return records
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if limit is not None and len(records) >= limit:
                    break
                parts = line.strip().split("\t")
                if len(parts) < 2 or ">>" not in parts[1]:
                    continue
                rhea_id, rxn = parts[0].strip(), parts[1].strip()
                reactants, reagents, products = _split_rxn_smiles(rxn)
                if not reactants or not products:
                    continue
                records.append(
                    Stage2Record(
                        record_id=f"rhea_{rhea_id or idx}",
                        domain=FrontierDomain.BIOCATALYSIS_AND_HARD,
                        task_type=Stage2TaskType.ENDPOINT_FRONTIER,
                        electron_mode=ElectronMode.POLAR_2E,
                        reactants_smiles=reactants,
                        product_smiles=products,
                        reagent_smiles=reagents,
                        source_dataset="rhea",
                    )
                )
        return records

    @classmethod
    def discover_from_root(
        cls,
        root_dir: str | Path,
        *,
        per_source_limit: Optional[int] = None,
    ) -> Dict[FrontierDomain, List[Stage2Record]]:
        """Discover and load available corpora under a shared frontier root."""
        root = Path(root_dir)
        pools: Dict[FrontierDomain, List[Stage2Record]] = {d: [] for d in FrontierDomain}

        hat = root / "radical_1e_hat_bde" / "data" / "reactivity_database_mapped.csv"
        rad6 = root / "atom_mapped_radical_polar_ea" / "data" / "rad6re.csv"
        art = root / "asymmetric_art" / "dataset" / "ART_ind.csv"
        rhea = root / "rhea" / "rhea-reaction-smiles.tsv"

        pools[FrontierDomain.ELEMENTARY_1E_2E].extend(
            cls.load_radical_hat_bde(hat, limit=per_source_limit)
        )
        pools[FrontierDomain.ELEMENTARY_1E_2E].extend(
            cls.load_radical_polar_ea(rad6, limit=per_source_limit)
        )
        pools[FrontierDomain.ASYMMETRIC_CATALYSIS].extend(
            cls.load_asymmetric_art(art, limit=per_source_limit)
        )
        pools[FrontierDomain.BIOCATALYSIS_AND_HARD].extend(
            cls.load_rhea_tsv(rhea, limit=per_source_limit)
        )
        return pools


class Stage2CurriculumMixer:
    """Weighted multi-domain batch sampler for unified Stage-2 post-training."""

    def __init__(
        self,
        pools: Mapping[FrontierDomain, Sequence[Stage2Record]],
        *,
        domain_weights: Mapping[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.pools: Dict[FrontierDomain, List[Stage2Record]] = {
            domain: list(records) for domain, records in pools.items() if records
        }
        self._rng = random.Random(seed)
        self.domain_weights: Dict[FrontierDomain, float] = {}
        self.update_weights(
            domain_weights
            or {
                FrontierDomain.MULTISTEP_TREE.value: 0.50,
                FrontierDomain.ELEMENTARY_1E_2E.value: 0.20,
                FrontierDomain.ASYMMETRIC_CATALYSIS.value: 0.10,
                FrontierDomain.ORD_FRONTIER.value: 0.10,
                FrontierDomain.BIOCATALYSIS_AND_HARD.value: 0.10,
            }
        )

    def update_weights(self, weights: Mapping[str, float]) -> None:
        active: Dict[FrontierDomain, float] = {}
        for domain in self.pools:
            w = float(weights.get(domain.value, 0.0))
            if w > 0.0:
                active[domain] = w
        if not active and self.pools:
            uniform = 1.0 / len(self.pools)
            active = {d: uniform for d in self.pools}
        total = sum(active.values())
        self.domain_weights = {d: w / total for d, w in active.items()} if total > 0 else {}

    def sample_batch(self, batch_size: int) -> List[Stage2Record]:
        if batch_size <= 0 or not self.domain_weights:
            return []
        domains = list(self.domain_weights.keys())
        probs = [self.domain_weights[d] for d in domains]
        chosen_domains = self._rng.choices(domains, weights=probs, k=batch_size)
        return [self._rng.choice(self.pools[d]) for d in chosen_domains]
