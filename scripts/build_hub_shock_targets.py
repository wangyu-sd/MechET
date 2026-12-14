#!/usr/bin/env python3
"""Extract Top-K supply-chain hub starting materials from solved FDA drug routes and build hub-deletion shock test."""
import argparse
import concurrent.futures
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


def extract_leaves_from_route(route_entry: dict) -> set[str]:
    """Extract starting-material leaf SMILES from a solved route entry."""
    leaves = set()
    # Try multiple known schema fields in scored_group.json
    for key in ("stock_leaves", "starting_materials", "leaves"):
        val = route_entry.get(key)
        if isinstance(val, list) and val:
            leaves.update(str(x) for x in val if x)
    if leaves:
        return leaves
    ev = route_entry.get("reward_evidence") or {}
    for key in ("stock_leaves", "starting_materials", "leaves"):
        val = ev.get(key)
        if isinstance(val, list) and val:
            leaves.update(str(x) for x in val if x)
    if leaves:
        return leaves
    # Fallback: infer leaves from step_reactions (reactants that are never products)
    rxns = route_entry.get("step_reactions") or route_entry.get("reactions") or []
    prods = set()
    reacts = set()
    for rxn in rxns:
        if isinstance(rxn, str) and ">>" in rxn:
            lhs, rhs = rxn.split(">>", 1)
            for s in lhs.split("."):
                if s.strip():
                    reacts.add(s.strip())
            for s in rhs.split("."):
                if s.strip():
                    prods.add(s.strip())
        elif isinstance(rxn, dict):
            p = rxn.get("product") or rxn.get("product_smiles")
            if p:
                prods.add(str(p).strip())
            for r in (rxn.get("reactants") or rxn.get("precursors") or []):
                if r:
                    reacts.add(str(r).strip())
    return reacts - prods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-dir", type=Path, required=True)
    ap.add_argument("--targets-jsonl", type=Path, required=True)
    ap.add_argument("--stock-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=50)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    target_meta = {}
    for line in args.targets_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        target_meta[r["task_id"]] = r

    def _read_one(entry_path: str):
        p = os.path.join(entry_path, "scored_group.json")
        try:
            with open(p, "r") as f:
                data = json.load(f)
        except Exception:
            return []
        entries = data if isinstance(data, list) else data.get("routes", [])
        out = []
        parent_name = os.path.basename(entry_path)
        for e in entries:
            if not (
                e.get("status") == "stock_solved"
                or (e.get("reward_evidence") or {}).get("structural_stock_closed")
            ):
                continue
            tid = str(e.get("task_id") or parent_name).split("__b")[0]
            cost = float((e.get("reward_evidence") or {}).get("triple_gate_cost", 1e9))
            out.append((tid, cost, e))
        return out

    subdirs = [de.path for de in os.scandir(args.groups_dir) if de.is_dir()]
    per_drug_best = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for items in ex.map(_read_one, subdirs):
            for tid, cost, e in items:
                prev = per_drug_best.get(tid)
                if prev is None or cost < prev[0]:
                    per_drug_best[tid] = (cost, e)

    hub_to_drugs = defaultdict(set)
    drug_to_leaves = {}
    solved_drugs = 0
    for tid, (_, best) in sorted(per_drug_best.items()):
        leaves = extract_leaves_from_route(best)
        if not leaves:
            continue
        solved_drugs += 1
        drug_to_leaves[tid] = leaves
        for lf in leaves:
            hub_to_drugs[lf].add(tid)

    ranked_hubs = sorted(hub_to_drugs.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    top_k_hubs = [h for h, _ in ranked_hubs[: args.top_k]]
    top_k_set = set(top_k_hubs)

    # Cumulative disruption curve for K = 1..200
    curve = []
    disrupted = set()
    for idx, (hub_smi, drugs) in enumerate(ranked_hubs[:200], 1):
        disrupted |= drugs
        if idx in (1, 5, 10, 20, 30, 50, 75, 100, 150, 200) or idx <= 20:
            curve.append({
                "top_k_hubs": idx,
                "hub_smiles": hub_smi,
                "single_hub_drugs": len(drugs),
                "cum_disrupted_drugs": len(disrupted),
                "cum_disrupted_pct": round(100.0 * len(disrupted) / max(1, solved_drugs), 2),
            })

    # Write stock minus Top-K hubs
    orig_stock_lines = [l.strip() for l in args.stock_path.read_text().splitlines() if l.strip()]
    shock_stock_lines = [s for s in orig_stock_lines if s not in top_k_set]
    shock_stock_path = args.out_dir / f"stock_minus_top{args.top_k}_hubs.smi"
    shock_stock_path.write_text("\n".join(shock_stock_lines) + "\n")

    # Write affected FDA targets jsonl
    affected_ids = sorted({tid for h in top_k_hubs for tid in hub_to_drugs[h]})
    affected_path = args.out_dir / f"fda_top{args.top_k}_hub_affected_targets.jsonl"
    with affected_path.open("w") as f:
        for tid in affected_ids:
            if tid in target_meta:
                f.write(json.dumps(target_meta[tid], ensure_ascii=False) + "\n")

    summary = {
        "solved_drugs_with_leaves": solved_drugs,
        "unique_hub_leaves_used": len(ranked_hubs),
        "top_k": args.top_k,
        "affected_drugs_by_top_k": len(affected_ids),
        "affected_pct": round(100.0 * len(affected_ids) / max(1, solved_drugs), 2),
        "orig_stock_size": len(orig_stock_lines),
        "shock_stock_size": len(shock_stock_lines),
        "shock_stock_path": str(shock_stock_path),
        "affected_targets_path": str(affected_path),
        "top20_hubs": [
            {"rank": i + 1, "smiles": h, "drugs_dependent": len(ds)}
            for i, (h, ds) in enumerate(ranked_hubs[:20])
        ],
        "disruption_curve": curve,
    }
    (args.out_dir / "hub_shock_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("top20_hubs", "disruption_curve")}, indent=2))


if __name__ == "__main__":
    main()
