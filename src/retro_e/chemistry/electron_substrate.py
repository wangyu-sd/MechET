"""Unified 2e- (polar/pericyclic) and 1e- (homolysis/radical/HAT/SET) electron conservation substrate.

Replaces hard-locked closed-shell 2e- assumptions with true first-principles conservation invariants:
  1. Atom stoichiometry conservation (exact element multiset match).
  2. Total valence-electron & formal-charge conservation across bonding, lone-pair, and radical electrons.
  3. Spin-parity conservation (total unpaired electrons mod 2 preserved in closed redox steps;
     explicitly relaxed only when an external SET redox partner is imported).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Sequence

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


class ElectronMode(str, Enum):
    """Execution mode for the electron-transfer substrate."""

    POLAR_2E = "polar_2e"
    UNIFIED_1E_2E = "unified_1e_2e"


TransferKind = Literal[
    "polar_2e",        # Standard 2e- heterolytic / pericyclic arrow
    "homolysis_1e",    # A-B -> A. + B. (pair of coupled 1e- fishhooks)
    "radical_add_1e",  # A. + B=C -> A-B-C. (or radical coupling A. + B. -> A-B)
    "hat_1e",          # Hydrogen Atom Transfer: A. + H-B -> A-H + B.
    "set_1e",          # Single-Electron Transfer (redox / photoredox / electrochemistry)
]


@dataclass(frozen=True)
class ElectronTransfer:
    """One elementary electron-transfer primitive (unified 1e- fishhook or 2e- curved arrow)."""

    source: tuple[int, ...]          # Atom map indices (1 atom for LP/radical, 2 atoms for bond)
    sink: tuple[int, ...]            # Target atom map indices (1 atom or 2-atom forming bond)
    electrons: Literal[1, 2] = 2     # 2 = polar curved arrow, 1 = radical fishhook
    kind: TransferKind = "polar_2e"

    def __post_init__(self) -> None:
        if self.electrons not in (1, 2):
            raise ValueError(f"electrons must be 1 or 2, got {self.electrons}")
        if self.electrons == 2 and self.kind != "polar_2e":
            raise ValueError(f"2e- transfer must use kind='polar_2e', got {self.kind!r}")
        if self.electrons == 1 and self.kind == "polar_2e":
            raise ValueError("1e- transfer cannot use kind='polar_2e'")


@dataclass(frozen=True)
class StateInvariants:
    """Exact physical conservation invariants of a molecular state (multi-fragment SMILES)."""

    atom_counts: tuple[tuple[str, int], ...]
    total_charge: int
    total_radical_electrons: int
    total_valence_electrons: int
    n_chiral_centers: int

    @property
    def uhf_multiplicity_delta(self) -> int:
        """Number of unpaired electrons (passed directly to GFN2-xTB `--uhf`)."""
        return self.total_radical_electrons


@dataclass(frozen=True)
class ConservationReport:
    """Result of first-principles conservation verification between before/after states."""

    valid: bool
    atom_conserved: bool
    charge_conserved: bool
    electron_conserved: bool
    spin_parity_conserved: bool
    has_radicals: bool
    before_radicals: int
    after_radicals: int
    reason: str = "ok"


def _parse_mol_with_hs(smiles: str) -> Chem.Mol | None:
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol_h = Chem.AddHs(mol)
    except Exception:
        return None
    return mol_h


def count_state_invariants(smiles: str) -> StateInvariants | None:
    """Compute exact physical invariants (atoms, charge, radical electrons, total valence e-)."""
    mol = _parse_mol_with_hs(smiles)
    if mol is None:
        return None
    pt = Chem.GetPeriodicTable()
    atoms: Counter[str] = Counter()
    total_charge = 0
    total_rad = 0
    total_val_e = 0
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        atoms[sym] += 1
        q = int(atom.GetFormalCharge())
        r = int(atom.GetNumRadicalElectrons())
        total_charge += q
        total_rad += r
        # Neutral valence electrons minus formal charge = exact atom valence electron count
        total_val_e += int(pt.GetNOuterElecs(atom.GetAtomicNum())) - q
    chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=False))
    return StateInvariants(
        atom_counts=tuple(sorted(atoms.items())),
        total_charge=total_charge,
        total_radical_electrons=total_rad,
        total_valence_electrons=total_val_e,
        n_chiral_centers=chiral,
    )


def verify_electron_conservation(
    state_before: str,
    state_after: str,
    *,
    mode: ElectronMode = ElectronMode.UNIFIED_1E_2E,
    allow_external_set: bool = False,
) -> ConservationReport:
    """Verify exact physical conservation between two multi-fragment states.

    - In `POLAR_2E` mode: requires closed-shell states (zero radicals) + atom/charge/electron conservation.
    - In `UNIFIED_1E_2E` mode: permits open-shell radical intermediates (`NumRadicalElectrons > 0`),
      strictly enforcing atom stoichiometry, total valence electrons, formal charge, and spin parity.
    """
    inv_b = count_state_invariants(state_before)
    inv_a = count_state_invariants(state_after)
    if inv_b is None or inv_a is None:
        return ConservationReport(
            valid=False,
            atom_conserved=False,
            charge_conserved=False,
            electron_conserved=False,
            spin_parity_conserved=False,
            has_radicals=False,
            before_radicals=0,
            after_radicals=0,
            reason="invalid_smiles",
        )

    atom_ok = inv_b.atom_counts == inv_a.atom_counts
    has_rad = (inv_b.total_radical_electrons > 0) or (inv_a.total_radical_electrons > 0)

    if allow_external_set:
        # Single-Electron Transfer with external electrode/photocatalyst: |delta Q| == 1 and |delta e-| == 1
        dq = abs(inv_a.total_charge - inv_b.total_charge)
        de = abs(inv_a.total_valence_electrons - inv_b.total_valence_electrons)
        charge_ok = dq <= 1
        elec_ok = de == dq
        spin_ok = ((inv_a.total_radical_electrons - inv_b.total_radical_electrons) % 2) == (dq % 2)
    else:
        charge_ok = inv_b.total_charge == inv_a.total_charge
        elec_ok = inv_b.total_valence_electrons == inv_a.total_valence_electrons
        spin_ok = (inv_b.total_radical_electrons % 2) == (inv_a.total_radical_electrons % 2)

    if mode == ElectronMode.POLAR_2E and has_rad:
        return ConservationReport(
            valid=False,
            atom_conserved=atom_ok,
            charge_conserved=charge_ok,
            electron_conserved=elec_ok,
            spin_parity_conserved=spin_ok,
            has_radicals=True,
            before_radicals=inv_b.total_radical_electrons,
            after_radicals=inv_a.total_radical_electrons,
            reason="open_shell_disallowed_in_polar_2e",
        )

    valid = atom_ok and charge_ok and elec_ok and spin_ok
    reason = "ok"
    if not atom_ok:
        reason = "atom_mismatch"
    elif not charge_ok:
        reason = "charge_mismatch"
    elif not elec_ok:
        reason = "electron_mismatch"
    elif not spin_ok:
        reason = "spin_parity_mismatch"

    return ConservationReport(
        valid=valid,
        atom_conserved=atom_ok,
        charge_conserved=charge_ok,
        electron_conserved=elec_ok,
        spin_parity_conserved=spin_ok,
        has_radicals=has_rad,
        before_radicals=inv_b.total_radical_electrons,
        after_radicals=inv_a.total_radical_electrons,
        reason=reason,
    )
