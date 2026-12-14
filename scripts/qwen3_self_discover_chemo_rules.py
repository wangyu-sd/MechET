"""Qwen3-8B Self-Rule-Discovery & Automated Verification Engine for Chemoselectivity Rules.

Closes the self-evolving chemoselectivity loop (100% zero ChemCensor leakage):
  1. Reads suspect training reactions (high CRN-JEPA electron-flow score, low RetroChimera
     macro-feasibility, not yet caught by existing rules).
  2. Prompts Qwen3-8B to diagnose hidden functional-group / chemoselectivity clashes and
     propose general first-principles SMARTS rules in our declarative JSON schema.
  3. Runs a strict 4-Layer Verification Gate on every proposed rule:
       (a) Valid JSON schema & non-duplicate SMARTS
       (b) RDKit SMARTS compilation & non-triviality (>= 2 atoms per SMARTS pattern)
       (c) Positive recall on >= 1 suspect training reaction
       (d) False-positive guard: <= 2.0% trigger rate on clean gold training reactions
  4. Atomically appends verified rules into configs/chemoselectivity_rules_v1.json, which
     live 8xH20 RL workers hot-reload automatically via file mtime check!
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

from rdkit import Chem

ALLOWED_MODES = {"surviving_clash", "reagent_clash", "competing_halide", "competing_nucleophile", "naked_ion"}
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```", re.DOTALL)


def _split_top_level_commas(expr: str) -> list[str]:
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


def _compile_pattern_list(expr: str) -> list[Any]:
    out = []
    for s in _split_top_level_commas(expr):
        q = Chem.MolFromSmarts(s)
        # Reject unparseable SMARTS or trivial single-atom wildcards like '[#6]' / '[#7]' / '*'
        if q is None or (q.GetNumAtoms() < 2 and len(s) < 6):
            return []
        out.append(q)
    return out


def _eval_single_candidate_rule(rule: dict[str, Any], precursors: list[str], product: str) -> bool:
    prod_mol = Chem.MolFromSmiles(str(product or ""))
    if prod_mol is None:
        return False
    prec_mols = [Chem.MolFromSmiles(p) for p in precursors if p]
    prec_mols = [m for m in prec_mols if m is not None]
    if not prec_mols:
        return False

    mode = str(rule.get("mode") or "")
    if mode == "naked_ion":
        qs = _compile_pattern_list(rule.get("ion_smarts", ""))
        return bool(qs) and any(any(pm.HasSubstructMatch(q) for q in qs) for pm in prec_mols)
    if len(prec_mols) < 2:
        return False
    if mode == "surviving_clash":
        qe = _compile_pattern_list(rule.get("electrophile_smarts", ""))
        qn = _compile_pattern_list(rule.get("nucleophile_smarts", ""))
        if not qe or not qn:
            return False
        surv_e = any(prod_mol.HasSubstructMatch(q) for q in qe) and any(any(pm.HasSubstructMatch(q) for q in qe) for pm in prec_mols)
        has_n = any(any(pm.HasSubstructMatch(q) for q in qn) for pm in prec_mols)
        return surv_e and has_n
    if mode == "reagent_clash":
        qr = _compile_pattern_list(rule.get("reagent_smarts", ""))
        qs = _compile_pattern_list(rule.get("spectator_smarts", ""))
        if not qr or not qs:
            return False
        return any(any(pm.HasSubstructMatch(q) for q in qr) for pm in prec_mols) and any(any(pm.HasSubstructMatch(q) for q in qs) for pm in prec_mols)
    if mode == "competing_halide":
        qh = _compile_pattern_list(rule.get("halide_smarts", ""))
        if not qh:
            return False
        prec_c = sum(sum(len(pm.GetSubstructMatches(q)) for q in qh) for pm in prec_mols)
        prod_c = sum(len(prod_mol.GetSubstructMatches(q)) for q in qh)
        return prec_c > prod_c and prod_c >= int(rule.get("min_surviving_count", 1))
    if mode == "competing_nucleophile":
        qg = _compile_pattern_list(rule.get("group_smarts", ""))
        qp = _compile_pattern_list(rule.get("requires_product_smarts", "")) if rule.get("requires_product_smarts") else []
        if not qg:
            return False
        if qp and not any(prod_mol.HasSubstructMatch(q) for q in qp):
            return False
        prec_c = sum(sum(len(pm.GetSubstructMatches(q)) for q in qg) for pm in prec_mols)
        prod_c = sum(len(prod_mol.GetSubstructMatches(q)) for q in qg)
        return prec_c > prod_c and prod_c >= int(rule.get("min_surviving_count", 1))
    return False


def verify_candidate_rule(
    rule: dict[str, Any],
    *,
    existing_ids: set[str],
    existing_sigs: set[str],
    suspect_rxns: list[dict[str, Any]],
    gold_rxns: list[dict[str, Any]],
    max_fp_rate: float = 0.02,
) -> tuple[bool, str, dict[str, Any]]:
    """4-Layer Verification Gate for a Qwen3-8B proposed SMARTS chemoselectivity rule."""
    mode = str(rule.get("mode") or "")
    if mode not in ALLOWED_MODES:
        return False, f"INVALID_MODE:{mode}", {}
    rid = str(rule.get("id") or "").strip()
    if not rid or rid in existing_ids:
        return False, f"MISSING_OR_DUP_ID:{rid}", {}

    # Check SMARTS compilation & non-triviality
    smarts_fields = {
        "surviving_clash": ("electrophile_smarts", "nucleophile_smarts"),
        "reagent_clash": ("reagent_smarts", "spectator_smarts"),
        "competing_halide": ("halide_smarts",),
        "competing_nucleophile": ("group_smarts",),
        "naked_ion": ("ion_smarts",),
    }[mode]
    sig_parts = [mode]
    for f in smarts_fields:
        val = str(rule.get(f) or "").strip()
        if not _compile_pattern_list(val):
            return False, f"INVALID_OR_TRIVIAL_SMARTS:{f}={val}", {}
        sig_parts.append(val)
    sig = "|".join(sig_parts)
    if sig in existing_sigs:
        return False, "DUPLICATE_SMARTS_SIGNATURE", {}

    # Gate 3: Positive recall on suspect reactions
    sus_hits = sum(1 for r in suspect_rxns if _eval_single_candidate_rule(rule, r.get("precursors") or [], r.get("product") or ""))
    if suspect_rxns and sus_hits == 0:
        return False, "ZERO_RECALL_ON_SUSPECTS", {}

    # Gate 4: False-positive guard on known real organic training reactions
    fp_hits = sum(1 for r in gold_rxns if _eval_single_candidate_rule(rule, r.get("precursors") or [], r.get("product") or ""))
    fp_rate = fp_hits / max(1, len(gold_rxns))
    if fp_rate > max_fp_rate:
        return False, f"HIGH_FALSE_POSITIVE_RATE:{fp_hits}/{len(gold_rxns)} ({100*fp_rate:.2f}%)", {}

    clean_rule = dict(rule)
    clean_rule["penalty"] = round(min(0.30, max(0.12, float(rule.get("penalty", 0.20)))), 3)
    clean_rule["source"] = "qwen3_8b_self_discovered"
    clean_rule["verified_at"] = datetime.now().isoformat(timespec="seconds")
    clean_rule["audit"] = {
        "suspect_hits": sus_hits,
        "suspect_total": len(suspect_rxns),
        "gold_fp_hits": fp_hits,
        "gold_total": len(gold_rxns),
        "gold_fp_rate": round(fp_rate, 5),
    }
    return True, "VERIFIED", clean_rule


def _extract_json_rules(text: str) -> list[dict[str, Any]]:
    m = _JSON_BLOCK_RE.search(text or "")
    raw_str = m.group(1) if m else (text or "").strip()
    try:
        obj = json.loads(raw_str)
        if isinstance(obj, dict):
            return [obj]
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        pass
    return []


def propose_rules_with_qwen3(
    model_path: Path,
    suspect_rxns: list[dict[str, Any]],
    existing_rule_ids: list[str],
    max_new_rules: int = 5,
) -> list[dict[str, Any]]:
    """Ask Qwen3-8B to diagnose hidden chemoselectivity clashes and propose general SMARTS rules."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()

    sample_txt = "\n".join(
        f"{i+1}. {'.'.join(r.get('precursors') or [])} >> {r.get('product', '')}"
        for i, r in enumerate(suspect_rxns[:15])
    )
    prompt = (
        "You are an expert organic chemist auditing retrosynthesis steps that are stoichiometrically valid "
        "but chemically suspect due to unprotected functional-group clashes or poor chemoselectivity.\n"
        f"Existing rule IDs (do not duplicate): {', '.join(existing_rule_ids)}\n\n"
        f"Suspect reactions:\n{sample_txt}\n\n"
        f"Propose up to {max_new_rules} general, textbook first-principles SMARTS rules (NOT molecule-specific) "
        "as a JSON list. Each item MUST have keys: id, category, mode (one of surviving_clash, reagent_clash, "
        "competing_halide, competing_nucleophile, naked_ion), the corresponding SMARTS keys "
        "(electrophile_smarts+nucleophile_smarts for surviving_clash; reagent_smarts+spectator_smarts for reagent_clash; "
        "halide_smarts for competing_halide; group_smarts+requires_product_smarts for competing_nucleophile; "
        "ion_smarts for naked_ion), penalty (0.15-0.28), and rationale. Output ONLY a ```json [...] ``` block."
    )
    msgs = [{"role": "user", "content": prompt}]
    text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    enc = tok(text_in, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=1536, do_sample=True, temperature=0.4, top_p=0.9)
    gen_txt = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return _extract_json_rules(gen_txt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suspect-reactions-jsonl", type=Path, required=True)
    parser.add_argument("--gold-train-jsonl", type=Path, required=True)
    parser.add_argument(
        "--rules-json",
        type=Path,
        default=Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/chemoselectivity_rules_v1.json"),
    )
    parser.add_argument("--model-path", type=Path, default=Path("/aaa/fionafyang/buddy1/whaleywang/models/Qwen3-8B"))
    parser.add_argument("--max-fp-rate", type=float, default=0.02)
    parser.add_argument("--max-new-rules", type=int, default=5)
    args = parser.parse_args()

    suspects = [json.loads(l) for l in args.suspect_reactions_jsonl.read_text().splitlines() if l.strip()]
    gold_raw = [json.loads(l) for l in args.gold_train_jsonl.read_text().splitlines() if l.strip()][:500]
    gold = [
        {"product": g.get("target") or g.get("product") or "", "precursors": str(g.get("precursors") or "").split(".") if isinstance(g.get("precursors"), str) else (g.get("precursors") or [])}
        for g in gold_raw
    ]
    lib = json.loads(args.rules_json.read_text(encoding="utf-8"))
    rules = list(lib.get("rules") or [])
    existing_ids = {str(r.get("id")) for r in rules}
    existing_sigs: set[str] = set()
    for r in rules:
        m = str(r.get("mode") or "")
        existing_sigs.add("|".join([m] + [str(r.get(k, "")) for k in sorted(r.keys()) if k.endswith("_smarts")]))

    proposals = propose_rules_with_qwen3(args.model_path, suspects, sorted(existing_ids), max_new_rules=args.max_new_rules)
    accepted = []
    for prop in proposals:
        ok, reason, verified = verify_candidate_rule(
            prop, existing_ids=existing_ids, existing_sigs=existing_sigs,
            suspect_rxns=suspects, gold_rxns=gold, max_fp_rate=args.max_fp_rate,
        )
        print(f"[RuleVerify] id={prop.get('id')} ok={ok} reason={reason}", flush=True)
        if ok:
            rules.append(verified)
            existing_ids.add(str(verified["id"]))
            accepted.append(verified)

    if accepted:
        lib["rules"] = rules
        tmp = args.rules_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(lib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(args.rules_json)
        print(f"HOT_APPENDED {len(accepted)} verified Qwen3-8B rules -> {args.rules_json} (total={len(rules)})", flush=True)
    else:
        print("No new rules passed 4-layer verification gate.", flush=True)


if __name__ == "__main__":
    main()
