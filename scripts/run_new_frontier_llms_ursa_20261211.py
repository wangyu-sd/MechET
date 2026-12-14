#!/usr/bin/env python3
"""Zero-GPU Standalone Frontier LLM Retrosynthesis Evaluator (100% Matched URSA / ChemCensor-DB-U3 Protocol).

Identical prompt, stock check, and output schema to `eval_frontier_llm_ursa_baseline.py` (no torch import),
evaluating 5 additional strong frontier LLMs on frozen URSA-drugs-100 + URSA-expert-100:
  - kimi-k3.1-pro-external
  - qwen3.7-plus-external
  - qwen4-35b-a3b
  - qwen3-235b-a22b-2507-fp8
  - doubao-seed-2-0-lite-260428
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEFAULT_SECRETS_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/secrets/api_keys.json")

SYSTEM_PROMPT = """You are an expert organic chemist performing multi-step retrosynthesis planning.
Given a target molecule SMILES, design a concise, chemically feasible multi-step synthesis route
starting from simple, commercially available building blocks (standard reagents, simple aryl halides,
boronic acids, amines, carboxylic acids, alcohols, heterocycles, etc.).

Return STRICT JSON ONLY (no markdown prose outside JSON):
{
  "reactions": [
    {
      "product": "TARGET_OR_INTERMEDIATE_SMILES",
      "precursors": ["REACTANT1_SMILES", "REACTANT2_SMILES"]
    }
  ]
}

Rules:
- Step 1 MUST have `product` equal to the target molecule.
- Every non-commercial intermediate introduced in `precursors` MUST be broken down further in a subsequent step so the full tree terminates in commercially available building blocks.
- Use valid, canonical RDKit SMILES for every molecule.
- Keep routes concise (typically 1-6 steps) and avoid chemoselectivity clashes.
"""


def _call_llm(base_url: str, api_key: str, model: str, system: str, user: str, max_tokens: int = 4096) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return str(msg.get("content") or msg.get("reasoning_content") or "")


def _extract_json_block(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    i = s.find("{")
    j = s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i : j + 1])
        except Exception:
            return None
    return None


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def _canon_no_stereo(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def _load_stock(path: Path) -> tuple[set[str], set[str]]:
    exact, nostereo = set(), set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip().split()[0] if ln.strip() else ""
        if not s:
            continue
        c = _canon(s)
        if c:
            exact.add(c)
            ns = _canon_no_stereo(c)
            if ns:
                nostereo.add(ns)
    return exact, nostereo


def _load_targets(path: Path) -> list[dict[str, str]]:
    rows = []
    for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines()):
        ln = ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        tid = str(obj.get("task_id") or obj.get("id") or f"t{i:04d}")
        tgt = str(
            obj.get("target")
            or obj.get("product_unmapped")
            or obj.get("source_product_smiles")
            or obj.get("target_smiles")
            or obj.get("smiles")
            or ""
        ).strip()
        if tgt:
            rows.append({"task_id": tid, "target": _canon(tgt) or tgt})
    return rows


def _verify_and_extract_tree(
    root_smi: str,
    raw_rxns: list[dict[str, Any]],
    stock_exact: set[str],
    stock_ns: set[str],
) -> tuple[bool, list[dict[str, Any]], list[str], list[str]]:
    if not raw_rxns:
        return False, [], [], [root_smi]

    by_prod: dict[str, list[str]] = {}
    by_prod_ns: dict[str, tuple[str, list[str]]] = {}
    for r in raw_rxns:
        p = _canon(str(r.get("product") or ""))
        precs = [_canon(x) for x in (r.get("precursors") or []) if _canon(x)]
        if not p or not precs or p in precs:
            continue
        if p not in by_prod:
            by_prod[p] = precs
            by_prod_ns[_canon_no_stereo(p)] = (p, precs)

    def _in_stock(s: str) -> bool:
        return s in stock_exact or _canon_no_stereo(s) in stock_ns

    rxn_out: list[dict[str, Any]] = []
    leaves: list[str] = []
    unsolved: list[str] = []
    visited: set[str] = set()

    def _dfs(mol: str, occ: str, depth: int) -> bool:
        if depth > 10 or mol in visited:
            unsolved.append(mol)
            return False
        if mol != root_smi and _in_stock(mol):
            leaves.append(mol)
            return True
        precs = by_prod.get(mol)
        if precs is None:
            hit = by_prod_ns.get(_canon_no_stereo(mol))
            if hit is not None:
                precs = hit[1]
        if not precs:
            if _in_stock(mol):
                leaves.append(mol)
                return True
            unsolved.append(mol)
            return False
        visited.add(mol)
        rxn_out.append({"product": mol, "precursors": precs, "occurrence": occ})
        ok_all = True
        for ci, pr in enumerate(precs):
            if not _dfs(pr, f"{occ}.{ci}", depth + 1):
                ok_all = False
        visited.remove(mol)
        return ok_all

    closed = _dfs(root_smi, "0", 0) and len(rxn_out) > 0 and len(unsolved) == 0
    return closed, rxn_out, leaves, unsolved


def run_one_arm(
    base_url: str,
    api_key: str,
    model: str,
    label: str,
    targets: list[dict[str, str]],
    stock_exact: set[str],
    stock_ns: set[str],
    out_dir: Path,
    workers: int,
    max_tokens: int,
) -> dict[str, Any]:
    t0 = time.time()
    out_root = out_dir / label
    groups_dir = out_root / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)
    print(f"[FrontierV3] START model={model} label={label} targets={len(targets)}", flush=True)

    def _solve_one(row: dict[str, str]) -> dict[str, Any]:
        tid = row["task_id"]
        root = row["target"]
        ep_id = f"{tid}__b00"
        gdir = groups_dir / ep_id
        gdir.mkdir(parents=True, exist_ok=True)
        out_file = gdir / "scored_group.json"
        if out_file.exists():
            rep = json.loads(out_file.read_text(encoding="utf-8"))
            return {"task_id": tid, "closed": rep.get("status") == "stock_solved", "cached": True}

        user_prompt = f"Target molecule SMILES:\n{root}\n\nProvide a complete multi-step retrosynthesis route terminating in commercially available building blocks."
        raw_rxns = []
        err = ""
        for _attempt in range(2):
            try:
                raw = _call_llm(base_url, api_key, model, SYSTEM_PROMPT, user_prompt, max_tokens=max_tokens)
                parsed = _extract_json_block(raw)
                if isinstance(parsed, dict) and isinstance(parsed.get("reactions"), list):
                    raw_rxns = parsed["reactions"]
                    break
                err = "json_parse_failed"
            except Exception as exc:
                err = str(exc)
                time.sleep(1.5)

        closed, rxns, leaves, unsolved = _verify_and_extract_tree(root, raw_rxns, stock_exact, stock_ns)
        rep = {
            "task_id": ep_id,
            "root": root,
            "status": "stock_solved" if closed else "unsolved",
            "error": err,
            "reactions": rxns,
            "stock_leaves": sorted(set(leaves)),
            "stock_leaves_multiset": list(leaves),
            "pending_unsolved": unsolved,
            "reward_evidence": {"structural_stock_closed": bool(closed)},
            "model": model,
        }
        out_file.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return {"task_id": tid, "closed": closed, "n_rxns": len(rxns)}

    solved = 0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_solve_one, r) for r in targets]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res.get("closed"):
                solved += 1
            if done % 25 == 0 or done == len(targets):
                print(f"  [{label}] {done}/{len(targets)} done | stock_closed={solved}/{done} ({time.time()-t0:.1f}s)", flush=True)

    summary = {
        "label": label,
        "model": model,
        "num_targets": len(targets),
        "stock_closed_targets": solved,
        "solv0_pct": round(100.0 * solved / max(1, len(targets)), 2),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[FrontierV3] DONE {label}: {summary}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out-dir", type=Path, default=Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v3_20261211"))
    args = ap.parse_args()

    secrets = json.loads(DEFAULT_SECRETS_JSON.read_text(encoding="utf-8"))
    prof = secrets["tc"]
    base_url, api_key = prof["base_url"], prof["api_key"]

    stock_path = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_benchmarks/r1r2_stock_rdkit2026_20261103_01/ursa_bbs_v1.guarded.stock.smi")
    stock_exact, stock_ns = _load_stock(stock_path)
    print(f"[FrontierV3] Loaded URSA stock: {len(stock_exact)} exact, {len(stock_ns)} nostereo", flush=True)

    drugs = _load_targets(Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl"))
    expert = _load_targets(Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl"))

    models = [
        ("kimi-k3.1-pro-external", "kimi_k31_pro"),
        ("qwen3.7-plus-external", "qwen37_plus"),
        ("qwen4-35b-a3b", "qwen4_35b"),
        ("qwen3-235b-a22b-2507-fp8", "qwen3_235b"),
        ("doubao-seed-2-0-lite-260428", "doubao_seed2"),
    ]
    for m_id, tag in models:
        run_one_arm(base_url, api_key, m_id, f"{tag}_ursa_drugs100", drugs, stock_exact, stock_ns, args.out_dir, args.workers, args.max_tokens)
        run_one_arm(base_url, api_key, m_id, f"{tag}_ursa_expert100", expert, stock_exact, stock_ns, args.out_dir, args.workers, args.max_tokens)


if __name__ == "__main__":
    main()
