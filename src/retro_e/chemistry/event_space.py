"""Unified Open-System Move Inventory supporting 2e- polar, 1e- homolysis/radical, and typed IMPORT actions.

Cleanly separates:
  - Polar 2e- sources (lone pairs, pi/sigma bonds)
  - Open-shell 1e- radical sources (existing radical centers + physically weak/photolabile homolysis candidates)
  - Open-system IMPORT actions (reagent, chiral_catalyst, photocatalyst, metal_catalyst, enzyme)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from rdkit import Chem, RDLogger

from .electron_substrate import ElectronMode

RDLogger.DisableLog("rdApp.*")

# Element pairs that commonly undergo homolytic cleavage (peroxides, halogens, disulfides, C-Br/I, N-X, Sn-H)
_WEAK_HOMOLYSIS_PAIRS = frozenset(
    {
        (8, 8),    # O-O peroxide
        (16, 16),  # S-S disulfide
        (17, 17),  # Cl-Cl
        (35, 35),  # Br-Br
        (53, 53),  # I-I
        (6, 35),   # C-Br
        (6, 53),   # C-I
        (7, 17),   # N-Cl
        (7, 35),   # N-Br
        (8, 17),   # O-Cl
        (8, 35),   # O-Br
        (14, 1),   # Si-H
        (50, 1),   # Sn-H
        (6, 16),   # C-S (thioester / xanthate)
        (7, 7),    # N-N (azo / diazo)
    }
)


class ImportCategory(str, Enum):
    """Typed categories for open-system external species imported into the reaction flask."""

    REAGENT = "reagent"
    CHIRAL_CATALYST = "chiral_catalyst"
    PHOTOCATALYST = "photocatalyst"
    METAL_CATALYST = "metal_catalyst"
    ENZYME = "enzyme"
    SOLVENT_ADDITIVE = "solvent_additive"


@dataclass(frozen=True)
class ImportAction:
    """Explicit open-system IMPORT action introducing an external partner or catalyst."""

    smiles: str
    category: ImportCategory = ImportCategory.REAGENT
    label: str = ""
    enantiomer_tag: str = ""  # e.g. "(R)", "(S)", "L", "D" for chiral catalysts


@dataclass(frozen=True)
class UnifiedMoveInventory:
    """State-derived inventory of admissible 2e- polar and 1e- radical/homolysis sites."""

    state_smiles: str
    mode: ElectronMode
    lone_pair_atoms: tuple[int, ...]
    polar_bonds: tuple[tuple[int, int], ...]
    radical_atoms: tuple[int, ...]
    homolysis_bonds: tuple[tuple[int, int], ...]
    pi_bonds: tuple[tuple[int, int], ...]

    @classmethod
    def from_state(
        cls,
        state_smiles: str,
        *,
        mode: ElectronMode = ElectronMode.UNIFIED_1E_2E,
    ) -> "UnifiedMoveInventory":
        mol = Chem.MolFromSmiles(state_smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for UnifiedMoveInventory: {state_smiles!r}")
        kek = Chem.Mol(mol)
        try:
            Chem.Kekulize(kek, clearAromaticFlags=True)
        except Exception:
            kek = mol

        pt = Chem.GetPeriodicTable()
        lp_atoms: list[int] = []
        rad_atoms: list[int] = []
        polar_bonds: list[tuple[int, int]] = []
        hom_bonds: list[tuple[int, int]] = []
        pi_bonds: list[tuple[int, int]] = []

        for atom in kek.GetAtoms():
            idx = atom.GetAtomMapNum() or (atom.GetIdx() + 1)
            z = atom.GetAtomicNum()
            q = atom.GetFormalCharge()
            n_rad = atom.GetNumRadicalElectrons()
            val_e = pt.GetNOuterElecs(z) - q
            # Approximate bond-order sum including implicit Hs
            bo_sum = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) + atom.GetTotalNumHs()
            non_bond_e = max(0, int(round(val_e - bo_sum - n_rad)))
            if non_bond_e >= 2:
                lp_atoms.append(idx)
            if mode == ElectronMode.UNIFIED_1E_2E and n_rad > 0:
                rad_atoms.append(idx)

        for bond in kek.GetBonds():
            a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
            i1 = a1.GetAtomMapNum() or (a1.GetIdx() + 1)
            i2 = a2.GetAtomMapNum() or (a2.GetIdx() + 1)
            pair = (min(i1, i2), max(i1, i2))
            polar_bonds.append(pair)
            bo = bond.GetBondTypeAsDouble()
            if bo >= 2.0:
                pi_bonds.append(pair)
            if mode == ElectronMode.UNIFIED_1E_2E:
                zpair = (min(a1.GetAtomicNum(), a2.GetAtomicNum()), max(a1.GetAtomicNum(), a2.GetAtomicNum()))
                is_alpha_hetero = (
                    (a1.GetAtomicNum() == 6 and any(n.GetAtomicNum() in (7, 8, 16) for n in a1.GetNeighbors()))
                    or (a2.GetAtomicNum() == 6 and any(n.GetAtomicNum() in (7, 8, 16) for n in a2.GetNeighbors()))
                )
                if zpair in _WEAK_HOMOLYSIS_PAIRS or (bo == 1.0 and is_alpha_hetero and (a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1)):
                    hom_bonds.append(pair)

        return cls(
            state_smiles=state_smiles,
            mode=mode,
            lone_pair_atoms=tuple(sorted(set(lp_atoms))),
            polar_bonds=tuple(sorted(set(polar_bonds))),
            radical_atoms=tuple(sorted(set(rad_atoms))),
            homolysis_bonds=tuple(sorted(set(hom_bonds))),
            pi_bonds=tuple(sorted(set(pi_bonds))),
        )
