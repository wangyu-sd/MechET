#!/usr/bin/env python3
"""Fast deterministic verifier for Retro-E routes on LiteFold/RetroEnv-Curated (RetroBench).

Verifies:
  1. All leaf molecules belong to official 102,915 paroutes-archive-leaves.smi stock
  2. Tree depth <= task max_depth
  3. Every reaction step is supported by:
     (a) verbatim frozen patent library (library/reactions.jsonl.gz), OR
     (b) official 28,619 RDChiral templates (library/templates.json)
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_G_TEMPLATES: list[tuple[Chem.Mol, str]] = []


def canon(smi: str) -> str:
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def canon_flat(smi: str) -> str:
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)


def _init_tpl_worker(tpl_smarts_list: list[str]) -> None:
    global _G_TEMPLATES
    RDLogger.DisableLog("rdApp.*")
    parsed: list[tuple[Chem.Mol, str]] = []
    for sm in tpl_smarts_list:
        lhs = sm.split(">>")[0]
        q = Chem.MolFromSmarts(lhs)
        if q is not None:
            parsed.append((q, sm))
    _G_TEMPLATES = parsed


def _check_step_templates(item: tuple[str, tuple[str, ...]]) -> tuple[tuple[str, tuple[str, ...]], bool]:
    prod, precs_iso = item
    pmol = Chem.MolFromSmiles(prod)
    if pmol is None:
        return item, False
    precs_flat = tuple(sorted(canon_flat(x) for x in precs_iso))
    from rdchiral.main import rdchiralRunText

    for q, sm in _G_TEMPLATES:
        if not pmol.HasSubstructMatch(q):
            continue
        try:
            outs = rdchiralRunText(sm, prod)
        except Exception:
            continue
        for out in outs:
            parts_iso = tuple(sorted(c for c in (canon(x) for x in out.split(".")) if c))
            if parts_iso == precs_iso:
                return item, True
            parts_flat = tuple(sorted(c for c in (canon_flat(x) for x in out.split(".")) if c))
            if parts_flat == precs_flat:
                return item, True
    return item, False


def compute_tree_depth(root_smi: str, reactions: list[dict]) -> int:
    prod_to_precs: dict[str, list[str]] = {}
    for rxn in reactions:
        p = canon(rxn.get("product", ""))
        precs = [canon(x) for x in (rxn.get("precursors") or []) if canon(x)]
        if p and p not in prod_to_precs:
            prod_to_precs[p] = precs
    memo: dict[str, int] = {}

    def dfs(node: str, visiting: set[str]) -> int:
        if node in memo:
            return memo[node]
        if node in visiting or node not in prod_to_precs:
            return 0
        visiting.add(node)
        best = max((1 + dfs(ch, visiting) for ch in prod_to_precs[node]), default=0)
        visiting.remove(node)
        memo[node] = best
        return best

    return dfs(canon(root_smi), set())


def load_fast_stock(stock_path: Path) -> set[str]:
    return {l.strip().split()[0] for l in stock_path.read_text(encoding="utf-8").splitlines() if l.strip()}


def load_fast_rxn_lib(rxn_gz: Path) -> set[tuple[str, tuple[str, ...]]]:
    rxns: set[tuple[str, tuple[str, ...]]] = set()
    with gzip.open(rxn_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            p = r.get("product_smiles") or r.get("product") or ""
            precs = tuple(sorted(r.get("reactant_smiles") or r.get("reactants") or []))
            if p and precs:
                rxns.add((p, precs))
    return rxns


def evaluate_split(
    split_name: str,
    tasks_jsonl: Path,
    eval_dir: Path,
    stock: set[str],
    rxn_lib: set[tuple[str, tuple[str, ...]]],
    tpl_smarts_list: list[str],
    workers: int = 16,
) -> dict:
    tasks = [json.loads(l) for l in tasks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    task_map = {t["task_id"]: t for t in tasks}

    routes_by_task: dict[str, list[dict]] = defaultdict(list)
    groups_dir = eval_dir / "groups"
    if groups_dir.exists():
        for gdir in sorted(groups_dir.iterdir()):
            sg = gdir / "scored_group.json"
            if not sg.exists():
                continue
            base_tid = gdir.name.split("__")[0]
            try:
                items = json.loads(sg.read_text(encoding="utf-8"))
                if isinstance(items, list):
                    routes_by_task[base_tid].extend(items)
            except Exception:
                continue

    # First pass: collect unique non-verbatim steps from depth+stock-valid routes (top-4 only for speed, or top-12)
    unknown_steps: set[tuple[str, tuple[str, ...]]] = set()
    parsed_routes: dict[str, list[tuple[bool, bool, list[tuple[str, tuple[str, ...]]]]]] = {}

    for tid, t in task_map.items():
        md = int(t.get("max_depth", 8))
        target_smi = t["target_smiles"]
        entries = []
        for route in routes_by_task.get(tid, []):
            rxns = route.get("reactions") or []
            leaves = route.get("stock_leaves") or []
            ok_s = bool(rxns) and not route.get("pending_unsolved") and bool(leaves) and all(
                (x in stock or canon(x) in stock) for x in leaves
            )
            ok_d = ok_s and (1 <= compute_tree_depth(target_smi, rxns) <= md)
            steps = []
            if ok_d:
                for rxn in rxns:
                    p = canon(rxn.get("product", ""))
                    precs = tuple(sorted(c for c in (canon(x) for x in (rxn.get("precursors") or [])) if c))
                    steps.append((p, precs))
                    if (p, precs) not in rxn_lib:
                        unknown_steps.add((p, precs))
            entries.append((ok_s, ok_d, steps))
        parsed_routes[tid] = entries

    # Verify unknown steps against 28,619 RDChiral templates in parallel
    tpl_ok: dict[tuple[str, tuple[str, ...]], bool] = {}
    if unknown_steps and tpl_smarts_list:
        print(f"[{split_name}] Checking {len(unknown_steps)} novel steps against {len(tpl_smarts_list)} RDChiral templates ({workers} workers)...")
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_tpl_worker, initargs=(tpl_smarts_list,)) as ex:
            for key, ok in ex.map(_check_step_templates, list(unknown_steps), chunksize=8):
                tpl_ok[key] = ok
        print(f"[{split_name}] Novel steps verified by templates: {sum(tpl_ok.values())}/{len(unknown_steps)}")

    stats = {
        "split": split_name,
        "n_tasks": len(tasks),
        "n_with_routes": sum(1 for tid in task_map if routes_by_task.get(tid)),
        "stock_closed_pass1": 0,
        "stock_closed_pass4": 0,
        "depth_stock_pass1": 0,
        "depth_stock_pass4": 0,
        "exact_patent_pass1": 0,
        "exact_patent_pass4": 0,
        "retrobench_official_pass1": 0,
        "retrobench_official_pass4": 0,
        "retrobench_official_pass_any": 0,
    }

    for tid, entries in parsed_routes.items():
        sf, df, ef, of = [], [], [], []
        for ok_s, ok_d, steps in entries:
            ok_e = ok_d and bool(steps) and all(st in rxn_lib for st in steps)
            ok_o = ok_d and bool(steps) and all((st in rxn_lib or tpl_ok.get(st, False)) for st in steps)
            sf.append(ok_s)
            df.append(ok_d)
            ef.append(ok_e)
            of.append(ok_o)

        stats["stock_closed_pass1"] += int(any(sf[:1]))
        stats["stock_closed_pass4"] += int(any(sf[:4]))
        stats["depth_stock_pass1"] += int(any(df[:1]))
        stats["depth_stock_pass4"] += int(any(df[:4]))
        stats["exact_patent_pass1"] += int(any(ef[:1]))
        stats["exact_patent_pass4"] += int(any(ef[:4]))
        stats["retrobench_official_pass1"] += int(any(of[:1]))
        stats["retrobench_official_pass4"] += int(any(of[:4]))
        stats["retrobench_official_pass_any"] += int(any(of))

    n = max(1, stats["n_tasks"])
    for k in list(stats.keys()):
        if "pass" in k:
            stats[k + "_pct"] = round(100.0 * stats[k] / n, 2)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rb-dir", type=Path, default=Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retrobench_litefold_20261216"))
    ap.add_argument("--eval-root", type=Path, default=Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/retrobench_litefold_20261216_full"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    stock = load_fast_stock(args.rb_dir / "stocks/paroutes-archive-leaves.smi")
    rxn_lib = load_fast_rxn_lib(args.rb_dir / "library/reactions.jsonl.gz")
    tpl_dict = json.loads((args.rb_dir / "library/templates.json").read_text(encoding="utf-8"))
    # Sort templates by frequency descending so common templates match immediately
    tpl_list = [k for k, _ in sorted(tpl_dict.items(), key=lambda kv: -kv[1])]
    print(f"Loaded stock={len(stock)}, frozen_rxns={len(rxn_lib)}, templates={len(tpl_list)}")

    results = {}
    for split, subdir in [
        ("test", "retrobench_test150_retroe_stage2g"),
        ("heldout", "retrobench_heldout300_retroe_stage2g"),
    ]:
        ev_dir = args.eval_root / subdir
        if not ev_dir.exists():
            print(f"Skipping {split} (not found: {ev_dir})")
            continue
        res = evaluate_split(split, args.rb_dir / "tasks-public" / f"{split}.jsonl", ev_dir, stock, rxn_lib, tpl_list, workers=args.workers)
        results[split] = res
        print(json.dumps(res, indent=2))

    out_json = args.eval_root / "retrobench_official_verifier_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved official summary ->", out_json)


if __name__ == "__main__":
    main()
