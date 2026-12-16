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
        (1, 14),   # Si-H
        (1, 50),   # Sn-H
        (6, 16),   # C-S (thioester / xanthate)
        (7, 7),    # N-N (azo / diazo)
        (6, 34),   # C-Se (organoselenium radical precursor)
        (6, 52),   # C-Te (organotellurium radical precursor)
        (7, 8),    # N-O (NHPI redox-active esters / oxime esters)
        (5, 6),    # B-C (alkylboron radical precursors)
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
                if zpair in _WEAK_HOMOLYSIS_PAIRS:
                    hom_bonds.append(pair)

        # In UNIFIED_1E_2E mode, also detect alpha-heteroatom C-H, Si-H, and Sn-H homolysis sites via explicit Hs
        if mode == ElectronMode.UNIFIED_1E_2E:
            try:
                max_map = max((a.GetAtomMapNum() or (a.GetIdx() + 1) for a in kek.GetAtoms()), default=0)
                mol_h = Chem.AddHs(kek)
                next_h_id = max_map + 1
                h_id_map: dict[int, int] = {}
                for bond in mol_h.GetBonds():
                    a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
                    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
                    zpair = (min(z1, z2), max(z1, z2))
                    if zpair in ((1, 14), (1, 50)) or zpair == (1, 6):
                        heavy = a1 if z1 != 1 else a2
                        hyd = a2 if z1 != 1 else a1
                        if zpair == (1, 6) and not any(n.GetAtomicNum() in (7, 8, 16) for n in heavy.GetNeighbors()):
                            continue
                        i1 = heavy.GetAtomMapNum() or (heavy.GetIdx() + 1)
                        if hyd.GetAtomMapNum():
                            i2 = hyd.GetAtomMapNum()
                        else:
                            if hyd.GetIdx() not in h_id_map:
                                h_id_map[hyd.GetIdx()] = next_h_id
                                next_h_id += 1
                            i2 = h_id_map[hyd.GetIdx()]
                        if i1 != i2:
                            hom_bonds.append((min(i1, i2), max(i1, i2)))
            except Exception:
                pass

        return cls(
            state_smiles=state_smiles,
            mode=mode,
            lone_pair_atoms=tuple(sorted(set(lp_atoms))),
            polar_bonds=tuple(sorted(set(polar_bonds))),
            radical_atoms=tuple(sorted(set(rad_atoms))),
            homolysis_bonds=tuple(sorted(set(hom_bonds))),
            pi_bonds=tuple(sorted(set(pi_bonds))),
        )
