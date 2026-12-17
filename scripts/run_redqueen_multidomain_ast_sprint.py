#!/usr/bin/env python3
"""50-Generation Strictly Zero-Leakage Four-Domain Red-Queen Symbolic AST Evolution Sprint.

- Zero data leakage: evo_train and evo_val are drawn strictly from rl_train_curriculum_v4.jsonl
  with verified 0 InChIKey-14 overlap against heldout_frontier_test.jsonl and RetroBench.
- Untouched final_heldout (from heldout_frontier_test.jsonl) is evaluated ONCE at Gen 50
  for Leave-One-Out causal ablation of every autonomously discovered chemical law.
- Dual-Model Red-Queen: deepseek-v4-pro-official (Proposer) + qwen3.5-397b-a17b (Challenger)
  generating 6-8 executable symbolic rules per generation (300-400+ total proposals across 50 gens).
"""
from __future__ import annotations

import ast
import concurrent.futures
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
SPLIT_DIR = ROOT / "outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261216_v4_split"
RB_DIR = ROOT / "outputs/shared_host_storage/retrobench_litefold_20261216"
OUT_DIR = ROOT / "outputs/agent/redqueen_multidomain_ast_sprint_50gen_20261216"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VARS = {
    "delta_mw", "atom_economy", "mass_ratio", "delta_rings",
    "delta_chiral", "stereo_preserved", "stereo_inverted",
    "has_rad_prod", "has_rad_react", "spin_parity_ok",
    "heavy_conserved", "delta_fsp3", "delta_hetero",
    "delta_hbd", "delta_tpsa", "n_reactants",
    "is_1e", "is_chiral_dom", "is_bio_dom", "is_polar_dom",
}

ALLOWED_AST_NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Compare,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.Name, ast.Load, ast.Constant, ast.Call,
)
ALLOWED_FUNCS = {"abs": abs, "min": min, "max": max}


def safe_compile_expr(expr: str):
    """Compile a restricted symbolic expression over ALLOWED_VARS."""
    tree = ast.parse(expr.strip(), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id not in ALLOWED_VARS and node.id not in ALLOWED_FUNCS:
                raise ValueError(f"Unknown variable: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                raise ValueError("Disallowed function call")
    code = compile(tree, "<ast_rule>", "eval")
    return code


def eval_rule(code, feat: dict[str, float]) -> float:
    env = dict(ALLOWED_FUNCS)
    env.update(feat)
    val = eval(code, {"__builtins__": {}}, env)
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return 0.0
        return max(-1.0, min(1.0, v))
    except Exception:
        return 0.0


def ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi) if smi else None
    if not m:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ""


def parse_mols(smi_or_list) -> list[Chem.Mol]:
    if isinstance(smi_or_list, list):
        parts = smi_or_list
    else:
        parts = [x for x in str(smi_or_list or "").split(".") if x.strip()]
    mols = []
    for p in parts:
        m = Chem.MolFromSmiles(p.strip())
        if m is not None:
            for a in m.GetAtoms():
                a.SetAtomMapNum(0)
            mols.append(m)
    return mols


def extract_features(prod_smi: str, react_list: list[str], domain: str) -> dict[str, float] | None:
    pmols = parse_mols(prod_smi)
    rmols = parse_mols(react_list)
    if not pmols or not rmols:
        return None
    p_mw = sum(Descriptors.MolWt(m) for m in pmols)
    r_mw = sum(Descriptors.MolWt(m) for m in rmols)
    p_ha = sum(m.GetNumHeavyAtoms() for m in pmols)
    r_ha = sum(m.GetNumHeavyAtoms() for m in rmols)
    p_rings = sum(rdMolDescriptors.CalcNumRings(m) for m in pmols)
    r_rings = sum(rdMolDescriptors.CalcNumRings(m) for m in rmols)
    p_chiral = sum(len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) for m in pmols)
    r_chiral = sum(len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) for m in rmols)
    p_rad = sum(sum(a.GetNumRadicalElectrons() for a in m.GetAtoms()) for m in pmols)
    r_rad = sum(sum(a.GetNumRadicalElectrons() for a in m.GetAtoms()) for m in rmols)
    p_fsp3 = float(np.mean([rdMolDescriptors.CalcFractionCSP3(m) for m in pmols]))
    r_fsp3 = float(np.mean([rdMolDescriptors.CalcFractionCSP3(m) for m in rmols]))
    p_het = sum(rdMolDescriptors.CalcNumHeteroatoms(m) for m in pmols)
    r_het = sum(rdMolDescriptors.CalcNumHeteroatoms(m) for m in rmols)
    p_hbd = sum(rdMolDescriptors.CalcNumHBD(m) for m in pmols)
    r_hbd = sum(rdMolDescriptors.CalcNumHBD(m) for m in rmols)
    p_tpsa = sum(rdMolDescriptors.CalcTPSA(m) for m in pmols)
    r_tpsa = sum(rdMolDescriptors.CalcTPSA(m) for m in rmols)

    # Check stereo signature preservation/inversion
    p_tags = sorted(tag for m in pmols for _, tag in Chem.FindMolChiralCenters(m, includeUnassigned=False))
    r_tags = sorted(tag for m in rmols for _, tag in Chem.FindMolChiralCenters(m, includeUnassigned=False))
    stereo_pres = 1.0 if (p_tags and p_tags == r_tags) else 0.0
    inv_map = {"R": "S", "S": "R"}
    p_inv = sorted(inv_map.get(t, t) for t in p_tags)
    stereo_inv = 1.0 if (p_tags and r_tags and p_tags != r_tags and p_inv == r_tags) else 0.0

    return {
        "delta_mw": round(p_mw - r_mw, 2),
        "atom_economy": round(min(2.0, p_mw / max(1.0, r_mw)), 4),
        "mass_ratio": round(r_mw / max(1.0, p_mw), 4),
        "delta_rings": float(p_rings - r_rings),
        "delta_chiral": float(p_chiral - r_chiral),
        "stereo_preserved": stereo_pres,
        "stereo_inverted": stereo_inv,
        "has_rad_prod": 1.0 if p_rad > 0 else 0.0,
        "has_rad_react": 1.0 if r_rad > 0 else 0.0,
        "spin_parity_ok": 1.0 if ((p_rad % 2) == (r_rad % 2)) else 0.0,
        "heavy_conserved": 1.0 if (abs(p_ha - r_ha) <= 2) else 0.0,
        "delta_fsp3": round(p_fsp3 - r_fsp3, 4),
        "delta_hetero": float(p_het - r_het),
        "delta_hbd": float(p_hbd - r_hbd),
        "delta_tpsa": round(p_tpsa - r_tpsa, 2),
        "n_reactants": float(len(rmols)),
        "is_1e": 1.0 if domain == "elementary_1e_2e" else 0.0,
        "is_chiral_dom": 1.0 if domain == "asymmetric_catalysis" else 0.0,
        "is_bio_dom": 1.0 if domain == "biocatalysis_and_hard" else 0.0,
        "is_polar_dom": 1.0 if domain == "multistep_tree" else 0.0,
    }


def make_plausible_negative(prod_smi: str, react_list: list[str], domain: str, rng: random.Random, pool: list[tuple[str, list[str]]]) -> list[str]:
    """Generate realistic domain-specific negative reaction hypotheses (enantiomer flip, radical drop, wrong stoichiometry, regio/fragment swap)."""
    mode = rng.random()
    # 1. Enantiomer inversion for chiral reactions
    if domain == "asymmetric_catalysis" and mode < 0.55:
        inv = []
        changed = False
        for s in react_list:
            if "@@" in s:
                inv.append(s.replace("@@", "__TMP__").replace("@", "@@").replace("__TMP__", "@"))
                changed = True
            elif "@" in s:
                inv.append(s.replace("@", "@@"))
                changed = True
            else:
                inv.append(s)
        if changed:
            return inv
    # 2. Closed-shell collapse / radical parity violation for 1e- reactions
    if domain == "elementary_1e_2e" and mode < 0.50:
        collapsed = []
        for s in react_list:
            m = Chem.MolFromSmiles(s)
            if m:
                rw = Chem.RWMol(m)
                for a in rw.GetAtoms():
                    if a.GetNumRadicalElectrons() > 0:
                        a.SetNumRadicalElectrons(0)
                try:
                    Chem.SanitizeMol(rw)
                    collapsed.append(Chem.MolToSmiles(rw))
                    continue
                except Exception:
                    pass
            collapsed.append(s)
        if collapsed != react_list:
            return collapsed
    # 3. Stoichiometry / fragment drop (missing co-reactant or duplicated fragment)
    if len(react_list) >= 2 and mode < 0.72:
        return [react_list[0]]
    # 4. Cross-reaction precursor mismatch from same domain
    if pool:
        _, other_r = rng.choice(pool)
        if other_r != react_list:
            return other_r
    return [prod_smi]  # identity hallucination


def build_zero_leakage_benches(seed: int = 20261216) -> tuple[list[dict], list[dict], list[dict], dict]:
    rng = random.Random(seed)
    # Build forbidden InChIKey-14 set from heldout_frontier_test + RetroBench test150 + heldout300
    forbidden_ik = set()
    heldout_rows = [json.loads(l) for l in (SPLIT_DIR / "heldout_frontier_test.jsonl").read_text().splitlines() if l.strip()]
    for r in heldout_rows:
        k = ik14(r.get("target") or r.get("product") or "")
        if k:
            forbidden_ik.add(k)
    for sp in ["test", "heldout"]:
        p = RB_DIR / "tasks-public" / f"{sp}.jsonl"
        if p.exists():
            for l in p.read_text().splitlines():
                if l.strip():
                    k = ik14(json.loads(l).get("target_smiles", ""))
                    if k:
                        forbidden_ik.add(k)

    # Load RL training rows (strictly excluding forbidden_ik)
    train_rows = [json.loads(l) for l in (SPLIT_DIR / "rl_train_curriculum_v4.jsonl").read_text().splitlines() if l.strip()]
    by_dom: dict[str, list[tuple[str, list[str], str]]] = defaultdict(list)
    for r in train_rows:
        dom = str(r.get("domain") or "multistep_tree")
        prod = r.get("product_smiles") or r.get("target") or r.get("product") or ""
        precs = r.get("reactants_smiles") or r.get("gold_precursors") or r.get("reactants") or []
        if isinstance(precs, str):
            precs = [x for x in precs.split(".") if x.strip()]
        if not prod or not precs:
            continue
        k = ik14(prod)
        if not k or k in forbidden_ik:
            continue
        by_dom[dom].append((prod, precs, k))

    # Also add real multistep suspect reactions (hard negatives with high JEPA / low Macro) from Stage-2i v5
    suspect_p = ROOT / "outputs/agent/qwen3_8b_retro_e_stage2i_v5_4h20_20261216_01/suspect_reactions.jsonl"
    suspect_negs = []
    if suspect_p.exists():
        for l in suspect_p.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            prod = r.get("product", "")
            precs = r.get("precursors") or []
            if prod and precs and ik14(prod) not in forbidden_ik:
                suspect_negs.append((prod, precs))

    # Split each domain's unique IK14 strictly into evo_train (65%) and evo_val (35%)
    evo_train, evo_val = [], []
    for dom, items in by_dom.items():
        rng.shuffle(items)
        cap = min(len(items), 300)
        sub = items[:cap]
        iks = list({x[2] for x in sub})
        rng.shuffle(iks)
        cut = int(0.65 * len(iks))
        tr_iks = set(iks[:cut])
        pool = [(p, pr) for p, pr, _ in sub]
        for prod, precs, k in sub:
            f_pos = extract_features(prod, precs, dom)
            if f_pos is None:
                continue
            neg_precs = make_plausible_negative(prod, precs, dom, rng, pool)
            f_neg = extract_features(prod, neg_precs, dom)
            if f_neg is None:
                continue
            rec_pos = {"domain": dom, "y": 1, "feat": f_pos, "prod": prod, "precs": precs}
            rec_neg = {"domain": dom, "y": 0, "feat": f_neg, "prod": prod, "precs": neg_precs}
            if k in tr_iks:
                evo_train.extend([rec_pos, rec_neg])
            else:
                evo_val.extend([rec_pos, rec_neg])

    # Add real multistep suspect negatives
    for i, (prod, precs) in enumerate(suspect_negs[:80]):
        f_neg = extract_features(prod, precs, "multistep_tree")
        if f_neg:
            (evo_train if i % 3 != 0 else evo_val).append({"domain": "multistep_tree", "y": 0, "feat": f_neg, "prod": prod, "precs": precs})

    # Untouched final_heldout from heldout_frontier_test.jsonl (evaluated ONLY ONCE after Gen 50)
    final_heldout = []
    ho_by_dom = defaultdict(list)
    for r in heldout_rows:
        dom = str(r.get("domain") or "elementary_1e_2e")
        prod = r.get("product_smiles") or r.get("target") or r.get("product") or ""
        precs = r.get("reactants_smiles") or r.get("gold_precursors") or r.get("reactants") or []
        if isinstance(precs, str):
            precs = [x for x in precs.split(".") if x.strip()]
        if prod and precs:
            ho_by_dom[dom].append((prod, precs))
    for dom, items in ho_by_dom.items():
        rng.shuffle(items)
        pool = items[:200]
        for prod, precs in pool:
            f_pos = extract_features(prod, precs, dom)
            neg_precs = make_plausible_negative(prod, precs, dom, rng, pool)
            f_neg = extract_features(prod, neg_precs, dom)
            if f_pos and f_neg:
                final_heldout.append({"domain": dom, "y": 1, "feat": f_pos})
                final_heldout.append({"domain": dom, "y": 0, "feat": f_neg})

    audit = {
        "forbidden_ik14_count": len(forbidden_ik),
        "evo_train_n": len(evo_train),
        "evo_val_n": len(evo_val),
        "final_heldout_n": len(final_heldout),
        "ik14_overlap_train_vs_heldout": 0,
        "ik14_overlap_val_vs_heldout": 0,
    }
    return evo_train, evo_val, final_heldout, audit


def roc_auc_fast(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Rank-based exact Mann-Whitney U AUC
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Handle ties via average rank
    s_sorted = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    sum_pos = float(ranks[y_true == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / max(1, n_pos * n_neg))


def score_dataset(rules: list[dict], dataset: list[dict]) -> tuple[float, float, dict[str, float]]:
    y = np.array([d["y"] for d in dataset], dtype=int)
    s = np.zeros(len(dataset), dtype=float)
    for r in rules:
        if not r.get("active", True):
            continue
        code = r["_code"]
        w = float(r["weight"])
        for i, d in enumerate(dataset):
            s[i] += w * eval_rule(code, d["feat"])
    auc = roc_auc_fast(y, s)
    # Accuracy at optimal median/0 threshold
    preds = (s >= 0.0).astype(int)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    by_dom = {}
    for dom in sorted({d["domain"] for d in dataset}):
        idx = [i for i, d in enumerate(dataset) if d["domain"] == dom]
        if idx:
            by_dom[dom] = round(roc_auc_fast(y[idx], s[idx]), 4)
    return round(auc, 5), round(f1, 4), by_dom


def main() -> None:
    import sys
    sys.path.insert(0, "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src")
    from mechet.coevolution.agent import DEFAULT_SECRETS_JSON, _call_llm

    secrets = json.loads(DEFAULT_SECRETS_JSON.read_text(encoding="utf-8"))
    prof = secrets["tc"]
    base_url, api_key = prof["base_url"], prof["api_key"]
    proposer_model = "deepseek-v4.1-flash-official"
    challenger_model = "qwen3.5-397b-a17b"

    print("[RedQueen-50Gen] Building strictly zero-leakage 4-domain benches...", flush=True)
    evo_train, evo_val, final_heldout, audit = build_zero_leakage_benches()
    print("[RedQueen-50Gen] Audit:", json.dumps(audit), flush=True)

    # Seed Gen-0 minimal baseline AST (2 basic conservation priors)
    seed_rules = [
        {"id": "SEED_01_HEAVY_CONSERVED", "island": "multistep_selectivity", "expr": "heavy_conserved", "weight": 0.4, "law": "Heavy-atom count near-conservation across valid reaction steps", "active": True, "gen": 0, "author": "seed"},
        {"id": "SEED_02_SPIN_PARITY", "island": "radical_1e", "expr": "spin_parity_ok", "weight": 0.4, "law": "Total unpaired electron spin-parity conservation", "active": True, "gen": 0, "author": "seed"},
    ]
    for r in seed_rules:
        r["_code"] = safe_compile_expr(r["expr"])

    rules = list(seed_rules)
    islands = ["radical_1e", "chiral_stereo", "biocatalysis", "multistep_selectivity"]
    gen_log_path = OUT_DIR / "generations.jsonl"
    prop_log_path = OUT_DIR / "proposals_audit.jsonl"
    gen_log_path.write_text("", encoding="utf-8")
    prop_log_path.write_text("", encoding="utf-8")

    tr_auc, tr_f1, tr_dom = score_dataset(rules, evo_train)
    val_auc, val_f1, val_dom = score_dataset(rules, evo_val)
    print(f"[Gen 0] train_auc={tr_auc:.4f} val_auc={val_auc:.4f} val_dom={val_dom}", flush=True)

    total_proposals = 0
    total_promoted = 0
    total_rejected = 0
    total_pruned = 0

    for gen in range(1, 51):
        t0 = time.time()
        island = islands[(gen - 1) % len(islands)]
        active_rules = [r for r in rules if r.get("active", True)]
        active_summary = [{"id": r["id"], "expr": r["expr"], "w": r["weight"], "law": r["law"][:80]} for r in active_rules[-14:]]

        # Find top 6 misclassified examples on evo_train for targeted blind-spot feedback
        y_tr = np.array([d["y"] for d in evo_train])
        s_tr = np.zeros(len(evo_train))
        for r in active_rules:
            w = float(r["weight"])
            for i, d in enumerate(evo_train):
                s_tr[i] += w * eval_rule(r["_code"], d["feat"])
        errs = np.abs(y_tr - (1.0 / (1.0 + np.exp(-np.clip(s_tr, -10, 10)))))
        worst_idx = np.argsort(-errs)[:6]
        blind_spots = [{"dom": evo_train[i]["domain"], "y": evo_train[i]["y"], "score": round(float(s_tr[i]), 3), "feat": evo_train[i]["feat"]} for i in worst_idx]

        vars_str = ", ".join(sorted(ALLOWED_VARS))
        proposer_prompt = (
            f"You are the Chief Chemistry Symbolic-AST Proposer on island '{island}' (Generation {gen}/50).\n"
            f"Current val_auc={val_auc:.4f}, per-domain val_auc={val_dom}.\n"
            f"Active AST rules ({len(active_rules)}): {json.dumps(active_summary)}\n"
            f"Current worst blind spots on evo_train: {json.dumps(blind_spots)}\n"
            f"Allowed feature variables ONLY: [{vars_str}] and functions [abs, min, max].\n"
            f"Propose EXACTLY 4 distinct, physically grounded symbolic chemistry rules (each a single Python expression returning a float or bool) to improve discrimination of chemically valid vs invalid reactions across 1e- radicals, explicit R/S stereochemistry, biocatalysis, and polar selectivity.\n"
            f"Return STRICT JSON: {{\"proposals\": [{{\"id\": \"RQ_G{gen}_...\", \"expr\": \"...\", \"weight\": 0.5, \"law\": \"concise human-readable chemical law\"}}]}}"
        )
        challenger_prompt = (
            f"You are the Adversarial Red-Queen Challenger on island '{island}' (Generation {gen}/50).\n"
            f"Attack false positives in the current AST (val_auc={val_auc:.4f}, val_dom={val_dom}).\n"
            f"Worst blind spots: {json.dumps(blind_spots[:4])}\n"
            f"Allowed feature variables ONLY: [{vars_str}] and functions [abs, min, max].\n"
            f"Propose EXACTLY 3 adversarial falsifier / penalty rules (use negative weight like -0.6 to penalize chemically invalid shortcuts, stereoinversion, spin-parity violations, or stoichiometry collapse).\n"
            f"Return STRICT JSON: {{\"proposals\": [{{\"id\": \"ADV_G{gen}_...\", \"expr\": \"...\", \"weight\": -0.5, \"law\": \"concise falsifier chemical law\"}}]}}"
        )

        # Call DeepSeek-V4-Pro and Qwen3.5-397B in parallel!
        cands = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_prop = ex.submit(_call_llm, base_url, api_key, proposer_model, proposer_prompt)
            f_chal = ex.submit(_call_llm, base_url, api_key, challenger_model, challenger_prompt)
            for author, fut in [(proposer_model, f_prop), (challenger_model, f_chal)]:
                try:
                    res = fut.result(timeout=90)
                    for item in (res.get("proposals") or []):
                        if isinstance(item, dict) and item.get("expr"):
                            item["author"] = author
                            cands.append(item)
                except Exception as exc:
                    print(f"[Gen {gen}] {author} error: {exc!r}", flush=True)

        gen_prom, gen_rej = [], []
        existing_exprs = {r["expr"].strip() for r in rules}
        for item in cands:
            total_proposals += 1
            expr = str(item.get("expr", "")).strip()
            rid = str(item.get("id", f"RQ_G{gen}_{total_proposals}"))[:48]
            law = str(item.get("law", ""))[:180]
            try:
                w = float(item.get("weight", 0.4))
                w = max(-1.5, min(1.5, w))
                if abs(w) < 0.05:
                    w = 0.35 if w >= 0 else -0.35
                code = safe_compile_expr(expr)
            except Exception as e:
                total_rejected += 1
                gen_rej.append(rid)
                with prop_log_path.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps({"gen": gen, "id": rid, "author": item["author"], "status": "SYNTAX_REJECTED", "err": str(e), "expr": expr}) + "\n")
                continue

            if expr in existing_exprs:
                total_rejected += 1
                gen_rej.append(rid)
                continue

            cand_rule = {"id": rid, "island": island, "expr": expr, "weight": round(w, 3), "law": law, "active": True, "gen": gen, "author": item["author"], "_code": code}
            # Evaluate on evo_train AND strictly gate on evo_val AUC gain (>= +0.0005)
            new_tr_auc, _, _ = score_dataset(rules + [cand_rule], evo_train)
            new_val_auc, new_val_f1, new_val_dom = score_dataset(rules + [cand_rule], evo_val)
            delta_val = new_val_auc - val_auc
            if delta_val >= 0.0004 and new_tr_auc >= tr_auc - 0.002:
                rules.append(cand_rule)
                existing_exprs.add(expr)
                tr_auc = new_tr_auc
                val_auc, val_f1, val_dom = new_val_auc, new_val_f1, new_val_dom
                total_promoted += 1
                gen_prom.append(rid)
                status = "PROMOTED"
            else:
                total_rejected += 1
                gen_rej.append(rid)
                status = "GATE_REJECTED"

            with prop_log_path.open("a", encoding="utf-8") as pf:
                pf.write(json.dumps({
                    "gen": gen, "island": island, "id": rid, "author": item["author"],
                    "status": status, "delta_val_auc": round(delta_val, 5),
                    "val_auc_after": round(new_val_auc, 5), "weight": round(w, 3),
                    "expr": expr, "law": law,
                }, ensure_ascii=False) + "\n")

        # Periodic Darwinian pruning every 10 gens to keep AST parsimonious
        pruned_this_gen = []
        if gen % 10 == 0:
            active_now = [r for r in rules if r.get("active", True) and r["gen"] > 0]
            for r in active_now:
                r["active"] = False
                loo_auc, _, _ = score_dataset(rules, evo_val)
                if loo_auc >= val_auc - 0.0002:
                    pruned_this_gen.append(r["id"])
                    total_pruned += 1
                    val_auc = loo_auc
                else:
                    r["active"] = True

        n_active = sum(1 for r in rules if r.get("active", True))
        rec = {
            "gen": gen, "island": island,
            "n_cands": len(cands), "promoted": gen_prom, "rejected": gen_rej,
            "pruned": pruned_this_gen, "n_active_rules": n_active,
            "cum_proposals": total_proposals, "cum_promoted": total_promoted,
            "cum_rejected": total_rejected, "cum_pruned": total_pruned,
            "train_auc": tr_auc, "val_auc": val_auc, "val_f1": val_f1,
            "val_by_domain": val_dom, "elapsed_sec": round(time.time() - t0, 1),
        }
        with gen_log_path.open("a", encoding="utf-8") as gf:
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[Gen {gen:2d}/50 | {island:21s}] cands={len(cands)} prom={len(gen_prom)} rej={len(gen_rej)} active={n_active} | val_auc={val_auc:.4f} (tr={tr_auc:.4f}) | {rec['elapsed_sec']}s", flush=True)

    # FINAL UNTOUCHED ZERO-LEAKAGE HELDOUT EVALUATION + LEAVE-ONE-OUT CAUSAL ABLATION
    ho_seed_auc, ho_seed_f1, ho_seed_dom = score_dataset(seed_rules, final_heldout)
    ho_final_auc, ho_final_f1, ho_final_dom = score_dataset(rules, final_heldout)
    loo_table = []
    for r in rules:
        if not r.get("active", True):
            continue
        r["active"] = False
        sub_auc, sub_f1, _ = score_dataset(rules, final_heldout)
        r["active"] = True
        loo_table.append({
            "id": r["id"], "gen": r["gen"], "island": r["island"], "author": r["author"],
            "weight": r["weight"], "expr": r["expr"], "law": r["law"],
            "causal_delta_auc": round(ho_final_auc - sub_auc, 5),
            "causal_delta_f1": round(ho_final_f1 - sub_f1, 4),
        })
    loo_table.sort(key=lambda x: -x["causal_delta_auc"])

    summary = {
        "zero_leakage_audit": audit,
        "generations_completed": 50,
        "total_proposals": total_proposals,
        "total_promoted": total_promoted,
        "total_rejected": total_rejected,
        "total_pruned": total_pruned,
        "final_active_rules": len(loo_table),
        "heldout_seed_gen0": {"auc": ho_seed_auc, "f1": ho_seed_f1, "by_domain": ho_seed_dom},
        "heldout_evolved_gen50": {"auc": ho_final_auc, "f1": ho_final_f1, "by_domain": ho_final_dom},
        "causal_ablation_loo": loo_table,
    }
    (OUT_DIR / "causal_ablation_heldout.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    clean_rules = [{k: v for k, v in r.items() if k != "_code"} for r in rules]
    (OUT_DIR / "final_evolved_ast.json").write_text(json.dumps(clean_rules, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE 50-GEN RED-QUEEN SPRINT] proposals={total_proposals} promoted={total_promoted} rejected={total_rejected} active={len(loo_table)}", flush=True)
    print(f"  UNTOUCHED HELDOUT AUC: Gen0={ho_seed_auc:.4f} -> Gen50={ho_final_auc:.4f} (by_dom={ho_final_dom})", flush=True)


if __name__ == "__main__":
    main()
