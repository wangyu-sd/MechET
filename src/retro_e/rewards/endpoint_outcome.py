"""Pure Endpoint-Only Verifiable Reward for arrow-free frontier reactions (asymmetric catalysis, photoredox, LSF).

Enables DeepSeek-R1-style outcome-verified RL on experimental frontier reactions that lack
manual electron-arrow annotations:
  1. Hard conservation gate: the model's generated 2e-/1e- electron-flow chain must satisfy exact
     atom, total-electron, formal-charge, and spin-parity conservation (`verify_electron_conservation`).
  2. Endpoint topology match: predicted major product matches ground-truth experimental product
     (ignoring omitted stoichiometric byproducts via fragment matching).
  3. Exact chiral R/S fidelity: rewards matching experimental stereochemistry (including ligand-enantiomer
     flip sensitivity in asymmetric catalysis).
  4. Optional open-shell GFN2-xTB `--uhf N` physical feasibility term.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rdkit import Chem, RDLogger

from ..chemistry import ConservationReport, ElectronMode, count_state_invariants, verify_electron_conservation

RDLogger.DisableLog("rdApp.*")


def _canon(smiles: str, *, isomeric: bool = True) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def _chiral_signature(smiles: str) -> dict[int, str] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # Canonical rank -> R/S tag so stereocenters can be compared regardless of atom ordering
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    return {int(ranks[idx]): str(cfg) for idx, cfg in centers}


@dataclass(frozen=True)
class EndpointOutcomeResult:
    """Structured breakdown of an endpoint-only verifiable RL reward."""

    total_reward: float
    conservation_ok: bool
    topology_match: bool
    stereo_match: bool
    stereo_score: float
    has_radicals: bool
    uhf_unpaired_electrons: int
    reason: str


class EndpointOutcomeReward:
    """Verifiable outcome-only reward for frontier reactions without ground-truth electron arrows."""

    def __init__(
        self,
        *,
        mode: ElectronMode = ElectronMode.UNIFIED_1E_2E,
        w_topology: float = 0.55,
        w_stereo: float = 0.35,
        w_conservation_bonus: float = 0.10,
        allow_external_set: bool = True,
    ) -> None:
        self.mode = mode
        self.w_topology = w_topology
        self.w_stereo = w_stereo
        self.w_conservation_bonus = w_conservation_bonus
        self.allow_external_set = allow_external_set

    def score(
        self,
        *,
        state_before: str,
        state_after: str,
        target_major_product: str,
        intermediate_states: Sequence[str] = (),
    ) -> EndpointOutcomeResult:
        """Evaluate an open-system electron-flow rollout strictly by conservation + experimental endpoint."""
        # 1. Verify conservation across every elementary step in the chain (or directly before -> after)
        chain = [state_before, *intermediate_states, state_after]
        any_rad = False
        max_uhf = 0
        for s0, s1 in zip(chain[:-1], chain[1:]):
            rep: ConservationReport = verify_electron_conservation(
                s0, s1, mode=self.mode, allow_external_set=self.allow_external_set
            )
            if not rep.valid:
                return EndpointOutcomeResult(
                    total_reward=-0.25,
                    conservation_ok=False,
                    topology_match=False,
                    stereo_match=False,
                    stereo_score=0.0,
                    has_radicals=rep.has_radicals,
                    uhf_unpaired_electrons=max(rep.before_radicals, rep.after_radicals),
                    reason=f"conservation_failed:{rep.reason}",
                )
            any_rad = any_rad or rep.has_radicals
            max_uhf = max(max_uhf, rep.before_radicals, rep.after_radicals)

        inv_end = count_state_invariants(state_after)
        if inv_end is not None:
            max_uhf = max(max_uhf, inv_end.uhf_multiplicity_delta)

        # 2. Match target major product among output fragments (open-system allows explicit byproducts)
        tgt_flat = _canon(target_major_product, isomeric=False)
        tgt_iso = _canon(target_major_product, isomeric=True)
        if tgt_flat is None or tgt_iso is None:
            return EndpointOutcomeResult(
                total_reward=0.0,
                conservation_ok=True,
                topology_match=False,
                stereo_match=False,
                stereo_score=0.0,
                has_radicals=any_rad,
                uhf_unpaired_electrons=max_uhf,
                reason="invalid_target_smiles",
            )

        out_frags = [f.strip() for f in state_after.split(".") if f.strip()]
        matched_frag: str | None = None
        topo_ok = False
        stereo_ok = False

        for frag in out_frags:
            f_iso = _canon(frag, isomeric=True)
            f_flat = _canon(frag, isomeric=False)
            if f_iso == tgt_iso:
                matched_frag = frag
                topo_ok = True
                stereo_ok = True
                break
            if f_flat == tgt_flat and matched_frag is None:
                matched_frag = frag
                topo_ok = True

        # 3. Granular chiral R/S agreement score when topology matches
        stereo_score = 0.0
        if stereo_ok:
            stereo_score = 1.0
        elif topo_ok and matched_frag is not None:
            sig_t = _chiral_signature(target_major_product) or {}
            sig_p = _chiral_signature(matched_frag) or {}
            if not sig_t:
                stereo_score = 1.0
                stereo_ok = True
            else:
                hits = sum(1 for k, v in sig_t.items() if sig_p.get(k) == v and v in ("R", "S"))
                stereo_score = hits / max(len(sig_t), 1)

        total = (
            self.w_conservation_bonus
            + (self.w_topology if topo_ok else 0.0)
            + (self.w_stereo * stereo_score if topo_ok else 0.0)
        )
        reason = "exact_match" if stereo_ok else ("topology_only_stereo_mismatch" if topo_ok else "conserved_wrong_product")
        return EndpointOutcomeResult(
            total_reward=round(total, 4),
            conservation_ok=True,
            topology_match=topo_ok,
            stereo_match=stereo_ok,
            stereo_score=round(stereo_score, 4),
            has_radicals=any_rad,
            uhf_unpaired_electrons=max_uhf,
            reason=reason,
        )
