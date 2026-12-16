"""Pure Endpoint-Only Verifiable Reward for arrow-free frontier reactions (asymmetric catalysis, photoredox, LSF).

Supports two physically clean modes:
  1. `score(...)`: Closed-system elementary/chain conservation + endpoint topology & stereochemistry
     (symmetry-class Counter for chiral R/S + E/Z double-bond stereochemistry).
  2. `score_precursor_set(...)`: Open-system retrosynthetic endpoint scoring:
     - Verifies exact 1e-/2e- conservation strictly on internal pre-strip electron-flow states
       (where Dugundji-Ugi mass/charge balance physically holds), NOT on stripped structural precursors.
     - Computes structural precursor multiset F1 (after filtering spectator reagents/ions/water)
       combined with full stereochemical (R/S + E/Z) fidelity across all structural precursors.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from ..chemistry import ConservationReport, ElectronMode, count_state_invariants, verify_electron_conservation

RDLogger.DisableLog("rdApp.*")

# Common small stoichiometric byproducts / spectator ions excluded from structural precursor multiset F1
_SPECTATOR_CANON_SMILES = frozenset(
    {
        "O", "[OH-]", "[H+]", "[H][H]", "N", "[NH4+]",
        "Cl", "[Cl-]", "Br", "[Br-]", "I", "[I-]", "F", "[F-]",
        "[Na+]", "[K+]", "[Li+]", "[Cs+]", "[Mg+2]", "[Ca+2]",
        "O=C=O", "C=O", "O=[N+]([O-])[O-]",
    }
)


_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def _mean_best_tanimoto(gt_frags: Sequence[str], pred_frags: Sequence[str]) -> float:
    if not gt_frags or not pred_frags:
        return 0.0
    gt_fps = []
    for s in gt_frags:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            gt_fps.append(_MORGAN_GEN.GetFingerprint(m))
    pred_fps = []
    for s in pred_frags:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            pred_fps.append(_MORGAN_GEN.GetFingerprint(m))
    if not gt_fps or not pred_fps:
        return 0.0
    sims = [max(float(DataStructs.TanimotoSimilarity(gf, pf)) for pf in pred_fps) for gf in gt_fps]
    return float(sum(sims) / len(sims))


def _has_open_shell_radical(smiles_list: Sequence[str]) -> bool:
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is not None and any(a.GetNumRadicalElectrons() > 0 for a in m.GetAtoms()):
            return True
    return False
def _canon(smiles: str, *, isomeric: bool = True) -> str | None:
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def _stereo_signature(smiles: str) -> Dict[tuple[str, int], Counter[str]] | None:
    """Symmetry-class Counter of assigned tetrahedral (R/S) and double-bond (E/Z) stereochemistry."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    # includeChirality=False + stripped atom maps guarantee aligned canonical ranks!
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))
    sig: Dict[tuple[str, int], Counter[str]] = {}
    for idx, cfg in Chem.FindMolChiralCenters(mol, includeUnassigned=False):
        key = ("chiral", int(ranks[idx]))
        sig.setdefault(key, Counter())[str(cfg)] += 1
    for bond in mol.GetBonds():
        st = bond.GetStereo()
        if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
            r1 = int(ranks[bond.GetBeginAtomIdx()])
            r2 = int(ranks[bond.GetEndAtomIdx()])
            key = ("ez", min(r1, r2) * 100003 + max(r1, r2))
            tag = "E" if st == Chem.BondStereo.STEREOE else "Z"
            sig.setdefault(key, Counter())[tag] += 1
    return sig


def _stereo_agreement(target_smiles: str, pred_smiles: str) -> tuple[bool, float]:
    tgt_iso = _canon(target_smiles, isomeric=True)
    pred_iso = _canon(pred_smiles, isomeric=True)
    if tgt_iso is not None and tgt_iso == pred_iso:
        return True, 1.0
    sig_t = _stereo_signature(target_smiles) or {}
    sig_p = _stereo_signature(pred_smiles) or {}
    if not sig_t:
        return True, 1.0
    total_centers = sum(sum(c.values()) for c in sig_t.values())
    if total_centers == 0:
        return True, 1.0
    hits = 0
    for key, t_cnt in sig_t.items():
        p_cnt = sig_p.get(key, Counter())
        for cfg, n_t in t_cnt.items():
            if cfg in ("R", "S", "E", "Z"):
                hits += min(n_t, p_cnt.get(cfg, 0))
    score = hits / float(total_centers)
    return (score >= 0.9999), round(score, 4)


def _structural_fragments(smiles_list: Sequence[str], *, keep_elementary_ions: bool = False) -> List[str]:
    out: List[str] = []
    for item in smiles_list:
        for frag in str(item).split("."):
            c_flat = _canon(frag, isomeric=False)
            c_iso = _canon(frag, isomeric=True)
            if not c_flat or not c_iso:
                continue
            mol = Chem.MolFromSmiles(c_iso)
            if mol is None:
                continue
            # NEVER drop open-shell radicals (e.g., methyl radical [CH3])!
            is_radical = any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())
            if is_radical:
                out.append(c_iso)
                continue
            if not keep_elementary_ions:
                if c_flat in _SPECTATOR_CANON_SMILES:
                    continue
                if mol.GetNumHeavyAtoms() < 2:
                    continue
            out.append(c_iso)
    return out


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
    topology_f1: float = 0.0


class EndpointOutcomeReward:
    """Verifiable outcome-only reward for frontier reactions without ground-truth electron arrows."""

    def __init__(
        self,
        *,
        mode: ElectronMode = ElectronMode.UNIFIED_1E_2E,
        w_topology: float = 0.55,
        w_stereo: float = 0.35,
        w_conservation_bonus: float = 0.10,
        allow_external_set: bool = False,
    ) -> None:
        self.mode = mode
        self.w_topology = w_topology
        self.w_stereo = w_stereo
        self.w_conservation_bonus = w_conservation_bonus
        self.allow_external_set = allow_external_set

    def _verify_chain(self, chain: Sequence[str]) -> tuple[bool, bool, int, str]:
        any_rad = False
        max_uhf = 0
        for s0, s1 in zip(chain[:-1], chain[1:]):
            rep: ConservationReport = verify_electron_conservation(
                s0, s1, mode=self.mode, allow_external_set=self.allow_external_set
            )
            if not rep.valid:
                return False, rep.has_radicals, max(rep.before_radicals, rep.after_radicals), f"conservation_failed:{rep.reason}"
            any_rad = any_rad or rep.has_radicals
            max_uhf = max(max_uhf, rep.before_radicals, rep.after_radicals)
        if chain:
            inv_end = count_state_invariants(chain[-1])
            if inv_end is not None:
                max_uhf = max(max_uhf, inv_end.uhf_multiplicity_delta)
        return True, any_rad, max_uhf, "ok"

    def score(
        self,
        *,
        state_before: str,
        state_after: str,
        target_major_product: str,
        intermediate_states: Sequence[str] = (),
    ) -> EndpointOutcomeResult:
        """Evaluate a closed-system elementary/chain transition by conservation + endpoint match."""
        chain = [state_before, *intermediate_states, state_after]
        ok, any_rad, max_uhf, reason = self._verify_chain(chain)
        if not ok:
            return EndpointOutcomeResult(
                total_reward=-0.25,
                conservation_ok=False,
                topology_match=False,
                stereo_match=False,
                stereo_score=0.0,
                has_radicals=any_rad,
                uhf_unpaired_electrons=max_uhf,
                reason=reason,
                topology_f1=0.0,
            )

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
                topology_f1=0.0,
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

        stereo_score = 0.0
        if stereo_ok:
            stereo_score = 1.0
        elif topo_ok and matched_frag is not None:
            stereo_ok, stereo_score = _stereo_agreement(target_major_product, matched_frag)

        total = (
            self.w_conservation_bonus
            + (self.w_topology if topo_ok else 0.0)
            + (self.w_stereo * stereo_score if topo_ok else 0.0)
        )
        out_reason = "exact_match" if stereo_ok else ("topology_only_stereo_mismatch" if topo_ok else "conserved_wrong_product")
        return EndpointOutcomeResult(
            total_reward=round(total, 4),
            conservation_ok=True,
            topology_match=topo_ok,
            stereo_match=stereo_ok,
            stereo_score=round(stereo_score, 4),
            has_radicals=any_rad,
            uhf_unpaired_electrons=max_uhf,
            reason=out_reason,
            topology_f1=1.0 if topo_ok else 0.0,
        )

    def score_precursor_set(
        self,
        *,
        predicted_precursors: Sequence[str],
        target_reactants_smiles: str,
        internal_flow_states: Sequence[str] = (),
    ) -> EndpointOutcomeResult:
        """Open-system retrosynthetic endpoint scorer using structural precursor multiset F1 + stereo.

        Verifies conservation strictly on `internal_flow_states` (if provided, pre-strip), avoiding
        false `atom_mismatch` penalties when open-system reagents/byproducts are imported/stripped.
        """
        any_rad = False
        max_uhf = 0
        if len(internal_flow_states) >= 2:
            ok, any_rad, max_uhf, reason = self._verify_chain(internal_flow_states)
            if not ok:
                return EndpointOutcomeResult(
                    total_reward=-0.25,
                    conservation_ok=False,
                    topology_match=False,
                    stereo_match=False,
                    stereo_score=0.0,
                    has_radicals=any_rad,
                    uhf_unpaired_electrons=max_uhf,
                    reason=reason,
                    topology_f1=0.0,
                )

        gt_frags = _structural_fragments([target_reactants_smiles])
        pred_frags = _structural_fragments(predicted_precursors)
        if not gt_frags:
            return EndpointOutcomeResult(
                total_reward=0.0,
                conservation_ok=True,
                topology_match=False,
                stereo_match=False,
                stereo_score=0.0,
                has_radicals=any_rad,
                uhf_unpaired_electrons=max_uhf,
                reason="empty_gt_structural_reactants",
                topology_f1=0.0,
            )
        if not pred_frags:
            return EndpointOutcomeResult(
                total_reward=-0.10,
                conservation_ok=False,
                topology_match=False,
                stereo_match=False,
                stereo_score=0.0,
                has_radicals=any_rad,
                uhf_unpaired_electrons=max_uhf,
                reason="empty_predicted_precursors",
                topology_f1=0.0,
            )

        # Flat multiset F1 across ALL structural precursors (no lexicographic truncation)
        gt_flat_map: Dict[str, List[str]] = {}
        for f in gt_frags:
            fl = _canon(f, isomeric=False) or f
            gt_flat_map.setdefault(fl, []).append(f)
        pred_flat_map: Dict[str, List[str]] = {}
        for f in pred_frags:
            fl = _canon(f, isomeric=False) or f
            pred_flat_map.setdefault(fl, []).append(f)

        gt_cnt = Counter({k: len(v) for k, v in gt_flat_map.items()})
        pred_cnt = Counter({k: len(v) for k, v in pred_flat_map.items()})
        overlap = sum((gt_cnt & pred_cnt).values())
        precision = overlap / float(len(pred_frags))
        recall = overlap / float(len(gt_frags))
        topo_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        topo_exact = (gt_cnt == pred_cnt)

        # Stereo fidelity averaged across matched structural fragments
        stereo_scores: List[float] = []
        for fl, n_match in (gt_cnt & pred_cnt).items():
            g_list = gt_flat_map[fl]
            p_list = list(pred_flat_map[fl])
            for g_smi in g_list[:n_match]:
                best_s = -1.0
                best_j = 0
                for j, p_smi in enumerate(p_list):
                    _, sc = _stereo_agreement(g_smi, p_smi)
                    if sc > best_s:
                        best_s = sc
                        best_j = j
                stereo_scores.append(max(0.0, best_s))
                if p_list:
                    p_list.pop(best_j)

        stereo_score = (sum(stereo_scores) / float(len(gt_frags))) if gt_frags else 0.0
        stereo_exact = topo_exact and (stereo_score >= 0.9999)

        gt_has_rad = _has_open_shell_radical(gt_frags)
        pred_has_rad = _has_open_shell_radical(pred_frags)
        any_rad = any_rad or gt_has_rad or pred_has_rad
        if pred_has_rad:
            pred_rad_e = sum(
                sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())
                for s in pred_frags
                for m in [Chem.MolFromSmiles(s)]
                if m is not None
            )
            max_uhf = max(max_uhf, pred_rad_e)
            if self.mode == ElectronMode.POLAR_2E:
                return EndpointOutcomeResult(
                    total_reward=-0.25,
                    conservation_ok=False,
                    topology_match=False,
                    stereo_match=False,
                    stereo_score=0.0,
                    has_radicals=True,
                    uhf_unpaired_electrons=max_uhf,
                    reason="radical_disallowed_in_polar_2e",
                    topology_f1=0.0,
                )

        # Smooth dense shaping: validity + radical-mode parity + Morgan Tanimoto + exact multiset F1 + stereo
        if stereo_exact:
            total = 1.0
        else:
            tanimoto_partial = _mean_best_tanimoto(gt_frags, pred_frags)
            rad_bonus = 0.05 if (gt_has_rad and pred_has_rad) else 0.0
            total = (
                0.05  # valid non-empty RDKit precursors
                + rad_bonus
                + 0.15 * tanimoto_partial
                + 0.45 * topo_f1
                + 0.30 * stereo_score
            )
            total = min(0.95, total)
        out_reason = (
            "exact_precursor_set_match"
            if stereo_exact
            else ("topology_set_match_stereo_partial" if topo_exact else ("partial_precursor_overlap" if overlap > 0 else "conserved_wrong_precursors"))
        )
        return EndpointOutcomeResult(
            total_reward=round(total, 4),
            conservation_ok=True,
            topology_match=topo_exact,
            stereo_match=stereo_exact,
            stereo_score=round(stereo_score, 4),
            has_radicals=any_rad,
            uhf_unpaired_electrons=max_uhf,
            reason=out_reason,
            topology_f1=round(topo_f1, 4),
        )
