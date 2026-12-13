"""Tree-Aware Multi-Objective Planning Reward v5 (Triple Zero-Leakage Gate + Extensible 22-Rule Guard).

Triple Zero-Leakage Chemical Feasibility Gate (never touches ChemCensor):
  1. Tightened CRN-JEPA PR18 Bottleneck Gate (low=0.40, high=0.85): verifies elementary forward
     electron-flow plausibility on every flow() move.
  2. RetroChimera Macro-Reaction Feasibility Gate (low=0.35, high=0.80): verifies every macro
     disconnection (precs >> prod) against 146k real organic reaction templates + Transformer.
  3. Extensible Declarative Chemoselectivity Rule Library (configs/chemoselectivity_rules_v1.json):
     22+ textbook first-principles SMARTS rules covering electrophile/nucleophile clashes, competing
     aryl halides, naked ions, radicals, and unprotected polyfunctional crowds; hot-extensible via JSON.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors

DEFAULT_RULES_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/chemoselectivity_rules_v1.json")
_COMPILED_RULES_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def _split_top_level_commas(expr: str) -> list[str]:
    """Split comma-separated SMARTS expressions ONLY outside [...] and (...)."""
    parts, buf, depth_sq, depth_pa = [], [], 0, 0
    for ch in str(expr or ""):
        if ch == "[":
            depth_sq += 1
        elif ch == "]":
            depth_sq = max(0, depth_sq - 1)
        elif ch == "(":
            depth_pa += 1
        elif ch == ")":
            depth_pa = max(0, depth_pa - 1)
        if ch == "," and depth_sq == 0 and depth_pa == 0:
            s = "".join(buf).strip()
            if s:
                parts.append(s)
            buf = []
        else:
            buf.append(ch)
    s = "".join(buf).strip()
    if s:
        parts.append(s)
    return parts


def _compile_smarts_list(expr: str | list[str]) -> list[Any]:
    if isinstance(expr, list):
        parts = expr
    else:
        parts = _split_top_level_commas(expr)
    out = []
    for p in parts:
        q = Chem.MolFromSmarts(p)
        if q is not None:
            out.append(q)
    return out


def load_chemoselectivity_rules(rules_path: Path | str = DEFAULT_RULES_PATH) -> list[dict[str, Any]]:
    """Load & hot-reload declarative JSON chemoselectivity rules whenever file mtime changes."""
    key = str(rules_path)
    p = Path(rules_path)
    if not p.exists():
        return []
    mtime = float(p.stat().st_mtime)
    cached = _COMPILED_RULES_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    raw = json.loads(p.read_text(encoding="utf-8"))
    compiled = []
    for r in raw.get("rules") or []:
        rec = dict(r)
        mode = str(r.get("mode") or "")
        if mode == "surviving_clash":
            rec["_elec"] = _compile_smarts_list(r.get("electrophile_smarts", ""))
            rec["_nuc"] = _compile_smarts_list(r.get("nucleophile_smarts", ""))
        elif mode == "reagent_clash":
            rec["_reag"] = _compile_smarts_list(r.get("reagent_smarts", ""))
            rec["_spec"] = _compile_smarts_list(r.get("spectator_smarts", ""))
        elif mode == "competing_halide":
            rec["_hal"] = _compile_smarts_list(r.get("halide_smarts", ""))
        elif mode == "competing_nucleophile":
            rec["_grp"] = _compile_smarts_list(r.get("group_smarts", ""))
            rec["_req_prod"] = _compile_smarts_list(r.get("requires_product_smarts", ""))
        elif mode == "reagent_incompatible":
            rec["_reag"] = _compile_smarts_list(r.get("reagent_smarts", ""))
            rec["_inc"] = _compile_smarts_list(r.get("incompatible_smarts", ""))
        elif mode == "naked_ion":
            rec["_ion"] = _compile_smarts_list(r.get("ion_smarts", ""))
        elif mode == "multi_fg_crowd":
            rec["_fgs"] = [_compile_smarts_list(x) for x in (r.get("fg_smarts") or [])]
        compiled.append(rec)
    _COMPILED_RULES_CACHE[key] = (mtime, compiled)
    return compiled


def _heavy_atoms(smi: str) -> int:
    m = Chem.MolFromSmiles(str(smi or ""))
    return int(m.GetNumHeavyAtoms()) if m is not None else 0


def _chiral_count(smi: str) -> int:
    m = Chem.MolFromSmiles(str(smi or ""))
    if m is None:
        return 0
    return len(Chem.FindMolChiralCenters(m, includeUnassigned=False))


def _mol_wt(smi: str) -> float:
    m = Chem.MolFromSmiles(str(smi or ""))
    return float(Descriptors.MolWt(m)) if m is not None else 0.0


def eval_chemoselectivity_rules(
    precursors: list[str],
    product: str,
    rules_path: Path | str = DEFAULT_RULES_PATH,
) -> tuple[float, list[str], list[str]]:
    """Evaluate all declarative chemoselectivity rules on a single reaction step.

    Returns (step_penalty in [0, 0.55], triggered_rule_ids, rationales).
    """
    prod_mol = Chem.MolFromSmiles(str(product or ""))
    if prod_mol is None:
        return 0.20, ["INVALID_PRODUCT"], ["Invalid product SMILES."]
    prec_mols = [Chem.MolFromSmiles(p) for p in precursors if p]
    prec_mols = [m for m in prec_mols if m is not None]
    if not prec_mols:
        return 0.20, ["NO_PRECURSORS"], ["No valid precursor molecules."]

    rules = load_chemoselectivity_rules(rules_path)
    pen = 0.0
    hits: list[str] = []
    rationales: list[str] = []

    def _any_match(mol, qs: list[Any]) -> bool:
        return any(mol.HasSubstructMatch(q) for q in qs)

    def _count_matches(mol, qs: list[Any]) -> int:
        return sum(len(mol.GetSubstructMatches(q)) for q in qs)

    for r in rules:
        mode = r.get("mode")
        rid = str(r.get("id", "RULE"))
        rp = float(r.get("penalty", 0.20))
        triggered = False

        if mode == "naked_ion":
            if any(_any_match(pm, r["_ion"]) for pm in prec_mols):
                triggered = True
        elif mode == "radical_check":
            if any(any(a.GetNumRadicalElectrons() > 0 for a in pm.GetAtoms()) for pm in prec_mols):
                triggered = True
        elif mode == "surviving_clash" and len(prec_mols) >= 2:
            surv_elec = _any_match(prod_mol, r["_elec"]) and any(_any_match(pm, r["_elec"]) for pm in prec_mols)
            has_nuc = any(_any_match(pm, r["_nuc"]) for pm in prec_mols)
            if surv_elec and has_nuc:
                triggered = True
        elif mode == "reagent_clash" and len(prec_mols) >= 2:
            has_reag = any(_any_match(pm, r["_reag"]) for pm in prec_mols)
            has_spec = any(_any_match(pm, r["_spec"]) for pm in prec_mols)
            if has_reag and has_spec:
                triggered = True
        elif mode == "competing_halide" and len(prec_mols) >= 2:
            prec_h = sum(_count_matches(pm, r["_hal"]) for pm in prec_mols)
            prod_h = _count_matches(prod_mol, r["_hal"])
            if prec_h > prod_h and prod_h >= int(r.get("min_surviving_count", 1)):
                triggered = True
        elif mode == "competing_nucleophile" and len(prec_mols) >= 2:
            if (not r["_req_prod"] or _any_match(prod_mol, r["_req_prod"])):
                prec_n = sum(_count_matches(pm, r["_grp"]) for pm in prec_mols)
                prod_n = _count_matches(prod_mol, r["_grp"])
                if prec_n > prod_n and prod_n >= int(r.get("min_surviving_count", 1)):
                    triggered = True
        elif mode == "reagent_incompatible" and len(prec_mols) >= 2:
            if any(_any_match(pm, r["_reag"]) for pm in prec_mols):
                prod_n = _count_matches(prod_mol, r["_inc"])
                prec_n = sum(_count_matches(pm, r["_inc"]) for pm in prec_mols)
                if prod_n >= int(r.get("min_surviving_count", 1)) and prec_n >= prod_n:
                    triggered = True
        elif mode == "multi_fg_crowd" and len(prec_mols) >= 2:
            distinct_surv = sum(
                1 for qs in r["_fgs"]
                if _any_match(prod_mol, qs) and any(_any_match(pm, qs) for pm in prec_mols)
            )
            if distinct_surv >= int(r.get("min_distinct_surviving", 3)):
                triggered = True

        if triggered:
            pen += rp
            hits.append(rid)
            rationales.append(str(r.get("rationale") or rid))

    try:
        from mechet.ecritic_theory_graph import eval_theory_graph_step
        tg_pen, tg_hits, tg_rats = eval_theory_graph_step(precursors, product)
        if tg_pen > 0.0:
            pen += tg_pen
            hits.extend(tg_hits)
            rationales.extend(tg_rats)
    except Exception:
        pass

    return min(0.55, pen), hits, rationales


def _chemoselectivity_step_penalty(precursors: list[str], product: str) -> float:
    pen, _, _ = eval_chemoselectivity_rules(precursors, product)
    return pen


_DEFAULT_REWARD_POLICY_PATH = Path(__file__).resolve().parents[2] / "configs" / "reward_policy_v1.json"
_REWARD_POLICY_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def load_reward_policy(policy_path: Path | None = None) -> dict[str, Any]:
    """Hot-reload declarative reward_policy_v1.json by mtime (evolved by AutoMech-Reward Agent)."""
    p = Path(policy_path) if policy_path is not None else _DEFAULT_REWARD_POLICY_PATH
    if not p.exists():
        return {}
    mtime = p.stat().st_mtime
    key = str(p)
    cached = _REWARD_POLICY_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    data = json.loads(p.read_text(encoding="utf-8"))
    _REWARD_POLICY_CACHE[key] = (mtime, data)
    return data


def eval_strategic_step_shaping(precursors: list[str], product: str, policy_path: Path | None = None) -> dict[str, float]:
    """Evaluate hot-reloaded strategic step shaping (anti-nibble, core-split, naked-reagent blacklist)."""
    pol = load_reward_policy(policy_path)
    p_ha = _heavy_atoms(product)
    c_has = sorted((_heavy_atoms(x) for x in precursors if x), reverse=True)
    nibble_pen = 0.0
    core_bonus = 0.0
    naked_pen = 0.0

    an = pol.get("anti_nibble") or {}
    if an.get("enabled") and p_ha >= int(an.get("min_parent_heavy_atoms", 12)) and c_has:
        if (c_has[0] / max(1, p_ha)) > float(an.get("max_child_ratio_thresh", 0.85)):
            nibble_pen = float(an.get("penalty", 0.14))

    cs = pol.get("core_split") or {}
    if cs.get("enabled") and p_ha >= int(cs.get("min_parent_heavy_atoms", 14)) and len(c_has) >= 2:
        min_two = int(cs.get("min_two_children_heavy_atoms", 5))
        if c_has[0] >= min_two and c_has[1] >= min_two and (c_has[0] / max(1, p_ha)) <= float(cs.get("max_child_ratio_thresh", 0.72)):
            core_bonus = float(cs.get("bonus", 0.10))

    nr = pol.get("naked_reagent_blacklist") or {}
    if nr.get("enabled"):
        bl = set(nr.get("smiles") or [])
        if any(x in bl for x in precursors):
            naked_pen = float(nr.get("penalty", 0.22))

    return {
        "nibble_penalty": nibble_pen,
        "core_split_bonus": core_bonus,
        "naked_reagent_penalty": naked_pen,
        "net_step_delta": core_bonus - nibble_pen - naked_pen,
    }


def jepa_bottleneck_gate(
    worst_score: float | None,
    *,
    low: float = 0.40,
    high: float = 0.85,
    floor: float = 0.20,
) -> float:
    """Tightened smooth bottleneck gate in [floor, 1.0] from CRN-JEPA forward score exp(-mean_NLL)."""
    if worst_score is None or not math.isfinite(worst_score):
        return 1.0
    if worst_score >= high:
        return 1.0
    if worst_score <= low:
        return floor
    return floor + (1.0 - floor) * (worst_score - low) / max(high - low, 1e-6)


def macro_bottleneck_gate(
    worst_macro: float | None,
    *,
    low: float = 0.35,
    high: float = 0.80,
    floor: float = 0.15,
) -> float:
    """Smooth bottleneck gate in [floor, 1.0] from zero-leakage RetroChimera Top-15 macro feasibility."""
    if worst_macro is None or not math.isfinite(worst_macro):
        return 1.0
    if worst_macro >= high:
        return 1.0
    if worst_macro <= low:
        return floor
    return floor + (1.0 - floor) * (worst_macro - low) / max(high - low, 1e-6)


def _is_true_convergent(rxns: list[dict[str, Any]], min_branch_heavy: int = 6) -> bool:
    """True convergence: at least one reaction node spawns >= 2 non-trivial child reaction subtrees."""
    by_occ = {str(r.get("occurrence", "")): r for r in rxns}
    children: dict[str, list[str]] = {}
    for occ in by_occ:
        if "." in occ:
            parent = occ.rsplit(".", 1)[0]
            children.setdefault(parent, []).append(occ)
    for parent, ch_list in children.items():
        nontrivial = [
            c for c in ch_list
            if _heavy_atoms(by_occ[c].get("product", "")) >= min_branch_heavy
        ]
        if len(nontrivial) >= 2:
            return True
    return False


def compute_tree_node_credits(
    report: dict[str, Any],
    jepa_step_scores: dict[str, float | None] | None = None,
    macro_step_scores: dict[str, float | None] | None = None,
    *,
    opsd_gate_thresh: float = 0.65,
    bottleneck_gate_thresh: float = 0.45,
) -> dict[str, dict[str, Any]]:
    """Bottom-up tree-aware credit assignment using the Triple Zero-Leakage Gate."""
    rxns = report.get("reactions") or []
    if not rxns:
        return {}
    jepa_map = jepa_step_scores or {}
    macro_map = macro_step_scores or {}
    unsolved_set = set(report.get("pending_unsolved") or [])
    is_root_closed = (str(report.get("status") or "") == "stock_solved")

    by_occ: dict[str, dict[str, Any]] = {str(r.get("occurrence", str(i))): r for i, r in enumerate(rxns)}
    children: dict[str, list[str]] = {occ: [] for occ in by_occ}
    for occ in by_occ:
        if "." in occ:
            parent = occ.rsplit(".", 1)[0]
            if parent in children:
                children[parent].append(occ)

    ordered = sorted(by_occ.keys(), key=lambda o: o.count("."), reverse=True)
    node_info: dict[str, dict[str, Any]] = {}

    for occ in ordered:
        r = by_occ[occ]
        precs = list(r.get("precursors") or [])
        prod = str(r.get("product") or "")
        ch_occs = children.get(occ, [])
        ch_prods = {by_occ[c].get("product", "") for c in ch_occs}

        if is_root_closed:
            sub_closed = True
        else:
            children_closed = all(node_info[c]["subtree_closed"] for c in ch_occs)
            unexpanded_ok = all((p not in unsolved_set) for p in precs if p not in ch_prods)
            sub_closed = bool(precs) and children_closed and unexpanded_ok

        step_jepa = jepa_map.get(occ)
        step_macro = macro_map.get(occ)
        chemo_pen, chemo_hits, chemo_rats = eval_chemoselectivity_rules(precs, prod)

        step_j_gate = jepa_bottleneck_gate(step_jepa)
        step_m_gate = macro_bottleneck_gate(step_macro)
        step_c_gate = max(0.25, 1.0 - chemo_pen)
        step_triple = step_j_gate * step_m_gate * step_c_gate

        sub_gates = [step_triple] + [node_info[c]["subtree_gate"] for c in ch_occs]
        sub_gate = min(sub_gates)
        is_bottleneck = step_triple < bottleneck_gate_thresh

        if sub_closed:
            n_val = 1.0 * sub_gate
            if is_bottleneck:
                n_val -= 0.35
        else:
            n_val = 0.25 * step_triple
            if is_bottleneck:
                n_val -= 0.35

        opsd_ok = bool(sub_closed and not is_bottleneck and sub_gate >= opsd_gate_thresh)
        node_info[occ] = {
            "occurrence": occ,
            "product": prod,
            "subtree_closed": sub_closed,
            "step_jepa": float(step_jepa) if (step_jepa is not None and math.isfinite(step_jepa)) else None,
            "step_macro": float(step_macro) if (step_macro is not None and math.isfinite(step_macro)) else None,
            "chemo_penalty": round(chemo_pen, 4),
            "chemo_hits": chemo_hits,
            "chemo_rationales": chemo_rats,
            "step_gate": round(step_triple, 4),
            "subtree_gate": round(sub_gate, 4),
            "is_bottleneck": is_bottleneck,
            "node_value": round(float(n_val), 4),
            "eligible_for_opsd": opsd_ok,
        }
    return node_info


def score_multi_objective_route(
    report: dict[str, Any],
    jepa_step_scores: dict[str, float | None] | None = None,
    macro_step_scores: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Compute scalar multi-objective ReFIT-PO reward with the Triple Zero-Leakage Gate."""
    rxns = report.get("reactions") or []
    status = str(report.get("status") or "")
    is_closed = (status == "stock_solved") and len(rxns) > 0
    root_smi = str(report.get("root") or "")
    leaves = list(report.get("stock_leaves_multiset") or report.get("stock_leaves") or [])

    jepa_map = jepa_step_scores or {}
    macro_map = macro_step_scores or {}
    valid_jepa = [
        float(jepa_map[str(r.get("occurrence", i))])
        for i, r in enumerate(rxns)
        if str(r.get("occurrence", i)) in jepa_map
        and jepa_map[str(r.get("occurrence", i))] is not None
        and math.isfinite(float(jepa_map[str(r.get("occurrence", i))]))
    ]
    valid_macro = [
        float(macro_map[str(r.get("occurrence", i))])
        for i, r in enumerate(rxns)
        if str(r.get("occurrence", i)) in macro_map
        and macro_map[str(r.get("occurrence", i))] is not None
        and math.isfinite(float(macro_map[str(r.get("occurrence", i))]))
    ]
    worst_jepa = min(valid_jepa) if valid_jepa else None
    mean_jepa = (sum(valid_jepa) / len(valid_jepa)) if valid_jepa else None
    worst_macro = min(valid_macro) if valid_macro else None
    mean_macro = (sum(valid_macro) / len(valid_macro)) if valid_macro else None
    j_gate = jepa_bottleneck_gate(worst_jepa)
    m_gate = macro_bottleneck_gate(worst_macro)

    if not is_closed:
        n_valid = len(rxns)
        if n_valid == 0:
            # Anti-refusal penalty: emitting 0 reactions must strictly lose to attempting synthesis
            return {
                "total_reward": -0.35,
                "closed": False,
                "n_rxns": 0,
                "lls": 0,
                "convergent": False,
                "atom_economy": 0.0,
                "stereo_factor": 1.0,
                "chemo_penalty": 0.0,
                "jepa_gate": 0.0,
                "macro_gate": 0.0,
                "worst_jepa": None,
                "worst_macro": None,
            }
        err = str(report.get("error") or "")
        cycle_pen = -0.20 if "CYCLE" in err else 0.0
        root_ha = max(1, _heavy_atoms(root_smi))
        unsolved_ha = sum(_heavy_atoms(s) for s in (report.get("pending_unsolved") or []))
        progress_frac = max(0.0, min(1.0, 1.0 - (unsolved_ha / float(root_ha))))
        mean_gate = jepa_bottleneck_gate(mean_jepa) * macro_bottleneck_gate(mean_macro)
        partial = (0.22 * progress_frac * mean_gate) + cycle_pen
        return {
            "total_reward": round(max(-0.25, min(0.22, partial)), 4),
            "closed": False,
            "n_rxns": n_valid,
            "lls": 0,
            "convergent": False,
            "atom_economy": 0.0,
            "stereo_factor": 1.0,
            "chemo_penalty": 0.0,
            "jepa_gate": round(j_gate, 4),
            "macro_gate": round(m_gate, 4),
            "worst_jepa": round(worst_jepa, 4) if worst_jepa is not None else None,
            "worst_macro": round(worst_macro, 4) if worst_macro is not None else None,
        }

    n_rxns = len(rxns)
    lls = max((str(r.get("occurrence", "0")).count(".") + 1) for r in rxns)
    convergent = _is_true_convergent(rxns, min_branch_heavy=6)

    r_base = 1.00
    r_conv = 0.25 if convergent else 0.0
    r_lls = 0.15 * math.exp(-0.12 * max(0, lls - 3))
    mw_root = _mol_wt(root_smi)
    mw_leaves = sum(_mol_wt(s) for s in leaves)
    atom_econ = min(1.0, mw_root / max(1.0, mw_leaves)) if mw_root > 0 and mw_leaves > 0 else 0.5
    r_ae = 0.15 * atom_econ

    root_chiral = _chiral_count(root_smi)
    leaf_chiral = sum(_chiral_count(s) for s in leaves)
    stereo_factor = 1.0 if (root_chiral == 0 or leaf_chiral >= root_chiral) else 0.72

    step_chemo_pens = [_chemoselectivity_step_penalty(r.get("precursors") or [], r.get("product") or "") for r in rxns]
    step_strats = [eval_strategic_step_shaping(r.get("precursors") or [], r.get("product") or "") for r in rxns]
    chemo_pen = min(0.65, sum(step_chemo_pens) + sum(s["naked_reagent_penalty"] for s in step_strats))
    chemo_gate = max(0.25, 1.0 - max((p + s["naked_reagent_penalty"] for p, s in zip(step_chemo_pens, step_strats)), default=0.0))

    # Strategic shaping from hot-reloaded reward_policy_v1.json (anti-nibble, core-split, conciseness)
    mean_strat_delta = (sum(s["net_step_delta"] for s in step_strats) / max(1, len(step_strats)))
    pol = load_reward_policy()
    rc = pol.get("route_conciseness") or {}
    len_pen = 0.0
    if rc.get("enabled"):
        soft_max = int(rc.get("soft_max_rxns", 4))
        if n_rxns > soft_max:
            len_pen = min(0.25, float(rc.get("extra_step_penalty", 0.04)) * (n_rxns - soft_max))

    # Modern organic synthesis ideality (Baran Ideality + Protecting-Group-Free bonus, gated by triple_gate)
    pg_smarts_list = (
        "[Si]([#6])([#6])[#6]",              # silyl PG (TBS/TMS/TIPS)
        "CC(C)(C)OC(=O)[NX3]",               # Boc PG
        "O=C(OCc1ccccc1)[NX3]",              # Cbz PG
        "O=C(OCC1c2ccccc2c2ccccc12)[NX3]",   # Fmoc PG
    )
    pg_q = [q for q in (Chem.MolFromSmarts(s) for s in pg_smarts_list) if q is not None]
    root_mol = Chem.MolFromSmiles(root_smi)
    root_has_pg = bool(root_mol is not None and any(root_mol.HasSubstructMatch(q) for q in pg_q))
    pg_used_in_route = False
    constructive_steps = 0
    for r in rxns:
        precs_r = [p for p in (r.get("precursors") or []) if p]
        if len(precs_r) >= 2 and sum(1 for p in precs_r if _heavy_atoms(p) >= 4) >= 2:
            constructive_steps += 1
        elif len(precs_r) == 1:
            pm = Chem.MolFromSmiles(precs_r[0])
            prod_m = Chem.MolFromSmiles(str(r.get("product") or ""))
            if pm is not None and prod_m is not None and prod_m.GetRingInfo().NumRings() > pm.GetRingInfo().NumRings():
                constructive_steps += 1
        if not root_has_pg and pg_q:
            for p in precs_r:
                pm = Chem.MolFromSmiles(p)
                if pm is not None and any(pm.HasSubstructMatch(q) for q in pg_q):
                    pg_used_in_route = True
    baran_ideality = constructive_steps / float(max(1, n_rxns))
    bi_cfg = pol.get("baran_ideality") or {}
    bi_weight = float(bi_cfg.get("weight", 0.08)) if bi_cfg.get("enabled", True) else 0.0
    pg_bonus_val = float(bi_cfg.get("pg_free_bonus", 0.04)) if bi_cfg.get("enabled", True) else 0.0
    pg_free_bonus = pg_bonus_val if (not root_has_pg and not pg_used_in_route) else 0.0
    r_ideality = bi_weight * baran_ideality + pg_free_bonus
    chemo_scale = float(pol.get("chemo_penalty_scale", 0.50))

    # Triple Zero-Leakage Gate: CRN-JEPA x RetroChimera Macro x Extensible Chemoselectivity Rules!
    # Plus AutoReward-Tree v4 multi-scale executable programs (step bonuses/penalties + route-level DAG programs)
    ar_step_bonus = 0.0
    ar_step_pen = 0.0
    ar_route_delta = 0.0
    ar_hits: list[str] = []
    try:
        from mechet.autoreward_tree import eval_autoreward_route, eval_autoreward_step
        for r in rxns:
            sb, sp, sh = eval_autoreward_step(r.get("precursors") or [], r.get("product") or "")
            ar_step_bonus += sb
            ar_step_pen += sp
            ar_hits.extend(sh)
        ar_step_bonus = min(0.18, ar_step_bonus / max(1, len(rxns)))
        ar_step_pen = min(0.35, ar_step_pen)
        ar_route_delta, rh = eval_autoreward_route(rxns, root_smi, leaves)
        ar_hits.extend(rh)
    except Exception:
        pass

    triple_gate = j_gate * m_gate * chemo_gate
    # Strict closure floor (0.35) strictly above unclosed ceiling (0.22) so closed routes always win
    total = max(
        0.35,
        (
            r_base + r_conv + r_lls + r_ae + r_ideality
            + mean_strat_delta + ar_step_bonus + ar_route_delta
            - len_pen - chemo_scale * chemo_pen - 0.5 * ar_step_pen
        ) * stereo_factor * triple_gate,
    )
    return {
        "total_reward": round(float(total), 4),
        "closed": True,
        "n_rxns": n_rxns,
        "lls": lls,
        "convergent": convergent,
        "atom_economy": round(atom_econ, 4),
        "baran_ideality": round(baran_ideality, 4),
        "pg_free": not pg_used_in_route,
        "stereo_factor": stereo_factor,
        "chemo_penalty": round(chemo_pen, 4),
        "autoreward_step_bonus": round(ar_step_bonus, 4),
        "autoreward_route_delta": round(ar_route_delta, 4),
        "autoreward_hits": ar_hits[:12],
        "jepa_gate": round(j_gate, 4),
        "macro_gate": round(m_gate, 4),
        "triple_gate": round(triple_gate, 4),
        "worst_jepa": round(worst_jepa, 4) if worst_jepa is not None else None,
        "worst_macro": round(worst_macro, 4) if worst_macro is not None else None,
    }
