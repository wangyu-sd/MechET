"""Cross-rollout shared proven-solvable intermediate cache and deterministic subtree stitching.

Allows linear O(B) multi-round evaluation (e.g., 2 rounds x B=8 = 16 rollouts)
to share verified stock-closed intermediate subtrees across rounds without any
combinatorial explosion, while guaranteeing every stitched route's leaves belong
100% to the original stock (e.g., URSA-BBs).
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def _is_closed(report: dict[str, Any]) -> bool:
    rxns = report.get("reactions") or []
    ev = report.get("reward_evidence") or {}
    return bool(rxns) and (
        report.get("status") == "stock_solved" or bool(ev.get("structural_stock_closed"))
    )


def _subtree_for_occ(occ: str, rxn_by_occ: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect the reaction at `occ` and all descendant reactions whose occurrence starts with `occ.`."""
    prefix = f"{occ}."
    out = []
    for k, r in sorted(rxn_by_occ.items()):
        if k == occ or k.startswith(prefix):
            out.append(r)
    return out


def extract_proven_subtrees(
    reports: list[dict[str, Any]],
    orig_stock: set[str],
    existing: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract shortest verified reaction subtrees for every closed intermediate SMILES.

    Returns a mapping:
      intermediate_smiles -> {
          "root_occ": str,
          "reactions": list[dict],   # relative to root_occ
          "leaves": list[str],       # all guaranteed in orig_stock
      }
    """
    cache: dict[str, dict[str, Any]] = dict(existing or {})
    for rep in reports:
        if not _is_closed(rep):
            continue
        rxns = rep.get("reactions") or []
        rxn_by_occ = {
            str(r.get("occurrence") if r.get("occurrence") is not None else idx): r
            for idx, r in enumerate(rxns)
        }
        for occ, rxn in rxn_by_occ.items():
            prod = str(rxn.get("product") or "").strip()
            if not prod or prod in orig_stock:
                continue
            sub = _subtree_for_occ(occ, rxn_by_occ)
            # Determine leaves of this subtree
            sub_occs = {str(r.get("occurrence")) for r in sub}
            leaves: list[str] = []
            valid = True
            for r in sub:
                r_occ = str(r.get("occurrence"))
                for idx, prec in enumerate(r.get("precursors") or []):
                    child_occ = f"{r_occ}.{idx}"
                    if child_occ not in sub_occs:
                        p_smi = str(prec).strip()
                        if p_smi in orig_stock:
                            leaves.append(p_smi)
                        else:
                            valid = False
                            break
                if not valid:
                    break
            if not valid or not sub:
                continue
            prev = cache.get(prod)
            if prev is None or len(sub) < len(prev["reactions"]):
                cache[prod] = {
                    "root_occ": occ,
                    "reactions": deepcopy(sub),
                    "leaves": sorted(set(leaves)),
                }
    return cache


def _remap_occ(sub_occ: str, old_root: str, new_root: str) -> str:
    if sub_occ == old_root:
        return new_root
    prefix = f"{old_root}."
    if sub_occ.startswith(prefix):
        return f"{new_root}.{sub_occ[len(prefix):]}"
    return f"{new_root}.{sub_occ}"


def stitch_cached_subtrees(
    report: dict[str, Any],
    proven_subtrees: dict[str, dict[str, Any]],
    orig_stock: set[str],
    max_depth: int = 8,
) -> dict[str, Any]:
    """Expand any cached intermediate leaves back into full original-stock reaction trees."""
    if not _is_closed(report) or not proven_subtrees:
        return report

    rxns = deepcopy(report.get("reactions") or [])
    rxn_by_occ = {
        str(r.get("occurrence") if r.get("occurrence") is not None else idx): r
        for idx, r in enumerate(rxns)
    }
    stitched_any = False

    for _ in range(max_depth):
        new_additions: list[dict[str, Any]] = []
        current_occs = set(rxn_by_occ.keys())
        for r_occ, r in list(rxn_by_occ.items()):
            for idx, prec in enumerate(r.get("precursors") or []):
                child_occ = f"{r_occ}.{idx}"
                if child_occ in current_occs:
                    continue
                p_smi = str(prec).strip()
                if p_smi in orig_stock:
                    continue
                cached = proven_subtrees.get(p_smi)
                if cached is None:
                    continue
                old_root = cached["root_occ"]
                for sub_r in cached["reactions"]:
                    sr = deepcopy(sub_r)
                    sr["occurrence"] = _remap_occ(str(sub_r.get("occurrence")), old_root, child_occ)
                    sr["stitched_from_cache"] = True
                    new_additions.append(sr)
                stitched_any = True
        if not new_additions:
            break
        for sr in new_additions:
            rxn_by_occ[str(sr["occurrence"])] = sr

    if not stitched_any:
        return report

    # Rebuild ordered reactions and original-stock leaves
    merged_rxns = [rxn_by_occ[k] for k in sorted(rxn_by_occ.keys())]
    merged_occs = set(rxn_by_occ.keys())
    final_leaves: list[str] = []
    for r in merged_rxns:
        r_occ = str(r.get("occurrence"))
        for idx, prec in enumerate(r.get("precursors") or []):
            if f"{r_occ}.{idx}" not in merged_occs:
                final_leaves.append(str(prec).strip())

    out = deepcopy(report)
    out["reactions"] = merged_rxns
    out["stock_leaves"] = sorted(set(final_leaves))
    out["stitched_from_shared_cache"] = True
    return out
