#!/usr/bin/env python3
"""Initialize configs/autoreward_tree_v4.json with true phylogenetic lineage:
- Root Gen-0 node
- 4 foundational Route-Level (scope='route') executable RL reward programs
- 1 foundational Positive Step-Level (scope='step') constructive reward program
- Migration of all existing verified E-Critic v3 Theory Graph nodes into their mechanistic clades
  (stored as scope='legacy_tg' metadata in tree lineage so they are never double-counted with ecritic_theory_graph_v1.json,
   while preserving the complete phylogenetic ancestry for evolutionary branching and paper visualization!).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast")
TG_PATH = ROOT / "configs" / "ecritic_theory_graph_v1.json"
OUT_PATH = ROOT / "configs" / "autoreward_tree_v4.json"

ROUTE_SEED_NODES = [
    {
        "id": "AR_R01_REDOX_ECONOMY_NO_PINGPONG",
        "parent_id": "AR00_ROOT_BASE_REWARD",
        "generation": 1,
        "mutation_type": "ROUTE_ELEVATION",
        "clade": "redox_economy",
        "scope": "route",
        "status": "active",
        "weight": 1.0,
        "axiom": "Baran Redox Economy: penalize non-monotonic oxidation-state ping-pong (oxidize then reduce or vice versa) along the main synthesis path; reward monotonic redox progression.",
        "code": """def score_route(route_rxns, root_mol, leaf_mols):
    if len(route_rxns) < 2:
        return (0.0, "")
    # Track oxidation proxy transitions from largest precursor -> product across route steps
    deltas = []
    for r in route_rxns:
        pm = r["product_mol"]
        pms = r["precursor_mols"]
        if not pms or pm is None:
            continue
        main_p = max(pms, key=lambda m: heavy_atoms(m))
        if heavy_atoms(main_p) < 5:
            continue
        d_ox = oxidation_proxy(pm) - oxidation_proxy(main_p)
        if abs(d_ox) >= 0.14:
            deltas.append(1 if d_ox > 0 else -1)
    if len(deltas) < 2:
        return (0.03, "clean_redox_neutral")
    reversals = 0
    for i in range(1, len(deltas)):
        if deltas[i] != deltas[i - 1]:
            reversals += 1
    if reversals >= 1:
        return (-min(0.16, 0.08 * reversals), f"redox_pingpong_reversals={reversals}")
    return (0.04, "monotonic_redox_economy")
""",
        "fitness": {"origin": "seed_v4_route_strategy"},
    },
    {
        "id": "AR_R02_PG_LIFECYCLE_ECONOMY",
        "parent_id": "AR00_ROOT_BASE_REWARD",
        "generation": 1,
        "mutation_type": "ROUTE_ELEVATION",
        "clade": "protecting_group_economy",
        "scope": "route",
        "status": "active",
        "weight": 1.0,
        "axiom": "Protecting-Group Lifecycle Economy: detect redundant PG install-and-remove cycles (PG absent in target and leaves, yet installed in intermediate steps) across the full synthesis tree.",
        "code": """def score_route(route_rxns, root_mol, leaf_mols):
    root_pgs = pg_tags(root_mol)
    leaf_pgs = set()
    for lm in leaf_mols:
        leaf_pgs |= pg_tags(lm)
    intermediate_pgs = set()
    for r in route_rxns:
        pm = r["product_mol"]
        if pm is not None and canonical_smiles(pm) != canonical_smiles(root_mol):
            intermediate_pgs |= pg_tags(pm)
    redundant = intermediate_pgs - root_pgs - leaf_pgs
    if redundant:
        return (-min(0.18, 0.09 * len(redundant)), f"redundant_pg_cycle={sorted(redundant)}")
    if not intermediate_pgs and not root_pgs and len(route_rxns) >= 2:
        return (0.05, "strictly_pg_free_route")
    return (0.0, "")
""",
        "fitness": {"origin": "seed_v4_route_strategy"},
    },
    {
        "id": "AR_R03_LATE_STAGE_WARHEAD_PRESERVATION",
        "parent_id": "AR00_ROOT_BASE_REWARD",
        "generation": 1,
        "mutation_type": "ROUTE_ELEVATION",
        "clade": "chemoselectivity_strategy",
        "scope": "route",
        "status": "active",
        "weight": 1.0,
        "axiom": "Late-Stage Reactive Warhead Introduction: if target carries a reactive covalent warhead (acrylamide, epoxide, azide, aldehyde, sulfonyl fluoride), reward introducing it at the final step rather than carrying it unprotected through >=2 earlier steps.",
        "code": """def score_route(route_rxns, root_mol, leaf_mols):
    w_root = warhead_tags(root_mol)
    if not w_root or len(route_rxns) < 2:
        return (0.0, "")
    root_smi = canonical_smiles(root_mol)
    # Count how many non-root intermediates already carry the same warhead
    carried_steps = 0
    for r in route_rxns:
        pm = r["product_mol"]
        if pm is None or canonical_smiles(pm) == root_smi:
            continue
        if warhead_tags(pm) & w_root:
            carried_steps += 1
    if carried_steps == 0:
        return (0.08, f"late_stage_warhead_install={sorted(w_root)}")
    if carried_steps >= 2:
        return (-min(0.16, 0.06 * carried_steps), f"early_warhead_exposure_steps={carried_steps}")
    return (0.0, "")
""",
        "fitness": {"origin": "seed_v4_route_strategy"},
    },
    {
        "id": "AR_R04_CONVERGENT_COMPLEXITY_COMPRESSION",
        "parent_id": "AR00_ROOT_BASE_REWARD",
        "generation": 1,
        "mutation_type": "ROUTE_ELEVATION",
        "clade": "skeleton_topology",
        "scope": "route",
        "status": "active",
        "weight": 1.0,
        "axiom": "Strategic Complexity Compression: reward routes that achieve high Fsp3 / ring complexity in the target via balanced bimolecular convergent couplings of substantial building blocks (>=6 heavy atoms each).",
        "code": """def score_route(route_rxns, root_mol, leaf_mols):
    if not route_rxns:
        return (0.0, "")
    root_ha = heavy_atoms(root_mol)
    if root_ha < 14:
        return (0.0, "")
    balanced_couplings = 0
    for r in route_rxns:
        pms = r["precursor_mols"]
        if len(pms) < 2:
            continue
        has = sorted([heavy_atoms(m) for m in pms], reverse=True)
        if has[0] >= 6 and has[1] >= 6 and has[1] / float(max(1, has[0])) >= 0.35:
            balanced_couplings += 1
    ratio = balanced_couplings / float(len(route_rxns))
    if balanced_couplings >= 2 or (balanced_couplings >= 1 and ratio >= 0.5):
        return (min(0.10, 0.04 * balanced_couplings + 0.03 * fsp3(root_mol)), f"convergent_couplings={balanced_couplings}")
    return (0.0, "")
""",
        "fitness": {"origin": "seed_v4_route_strategy"},
    },
]

STEP_POSITIVE_SEEDS = [
    {
        "id": "AR_S01_CONSTRUCTIVE_RING_OR_CORE_BUILD",
        "parent_id": "AR00_ROOT_BASE_REWARD",
        "generation": 1,
        "mutation_type": "DE_NOVO",
        "clade": "skeleton_topology",
        "scope": "step",
        "status": "active",
        "weight": 1.0,
        "axiom": "Constructive Skeleton-Building Bonus: reward elementary/macro steps that form a new ring or unite two substantial fragments (>=6 heavy atoms each) while preserving chiral centers.",
        "code": """def score_step(prec_mols, prod_mol):
    if prod_mol is None or not prec_mols:
        return (0.0, "")
    prod_r = ring_count(prod_mol)
    prec_r = sum(ring_count(m) for m in prec_mols)
    prod_ch = chiral_centers(prod_mol)
    prec_ch = sum(chiral_centers(m) for m in prec_mols)
    if prod_ch > 0 and prec_ch < prod_ch:
        return (0.0, "")
    if prod_r > prec_r and heavy_atoms(prod_mol) >= 8:
        return (0.06, "ring_forming_step")
    if len(prec_mols) >= 2:
        has = sorted([heavy_atoms(m) for m in prec_mols], reverse=True)
        if has[0] >= 6 and has[1] >= 6:
            return (0.04, "bimolecular_core_assembly")
    return (0.0, "")
""",
        "fitness": {"origin": "seed_v4_constructive_step"},
    },
]


def _infer_clade(nid: str) -> str:
    u = nid.upper()
    if any(k in u for k in ("REDOX", "OXIDATION", "SULFONE", "SULFIDE", "OXIDANT")):
        return "redox_economy"
    if any(k in u for k in ("SN2", "SUBSTITUTION", "ALKYLATION", "ALCOHOL_ELIMINATION", "BROMINATION")):
        return "substitution_activation"
    if any(k in u for k in ("CYCLIZATION", "HETEROCYCLE", "REARRANGEMENT")):
        return "skeleton_topology"
    if "STEREO" in u:
        return "stereochemistry"
    return "chemoselectivity_strategy"


def main():
    nodes = [
        {
            "id": "AR00_ROOT_BASE_REWARD",
            "parent_id": None,
            "generation": 0,
            "mutation_type": "ROOT",
            "clade": "root",
            "scope": "root",
            "status": "active",
            "weight": 1.0,
            "axiom": "Gen-0 Base Multi-Objective RL Reward: Stock Closure + Atom Economy + LLS + CRN-JEPA x Macro Gate + 59 Declarative SMARTS.",
            "code": "",
            "fitness": {"origin": "gen0_root"},
        }
    ]
    nodes.extend(ROUTE_SEED_NODES)
    nodes.extend(STEP_POSITIVE_SEEDS)

    # Record existing 22 verified E-Critic v3 Theory Graph nodes as phylogenetic clade ancestry
    if TG_PATH.exists():
        tg = json.loads(TG_PATH.read_text(encoding="utf-8"))
        last_in_clade: dict[str, str] = {}
        for n in tg.get("nodes") or []:
            nid = str(n.get("id"))
            clade = _infer_clade(nid)
            par = n.get("parent_id") or last_in_clade.get(clade) or "AR00_ROOT_BASE_REWARD"
            gen = 1 if par == "AR00_ROOT_BASE_REWARD" else 2
            if par != "AR00_ROOT_BASE_REWARD":
                # Increment generation from parent
                for prev in nodes:
                    if prev["id"] == par:
                        gen = int(prev.get("generation", 1)) + 1
                        break
            prov = n.get("provenance") or {}
            mut = "FALSIFIER_SPECIALIZE" if prov.get("falsifier_specialized") else "DE_NOVO"
            nodes.append({
                "id": nid,
                "parent_id": par,
                "generation": gen,
                "mutation_type": mut,
                "clade": clade,
                "scope": "legacy_tg_step",  # evaluated by ecritic_theory_graph.py to prevent double-counting
                "status": "active",
                "weight": 1.0,
                "axiom": str(n.get("axiom") or ""),
                "code": str(n.get("code") or ""),
                "fitness": {
                    "gold_fp_rate": prov.get("gold_fp_rate"),
                    "suspect_recall": prov.get("suspect_recall"),
                    "falsifier_specialized": prov.get("falsifier_specialized"),
                },
            })
            last_in_clade[clade] = nid

    doc = {
        "version": "autoreward_tree_v4",
        "owner": "E-Critic v4 AutoReward-Tree Agent",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "description": "True phylogenetic multi-scale RL reward evolutionary tree (step + route + composer) with zero test/ChemCensor leakage.",
        "composer": {
            "step_bonus_cap": 0.18,
            "step_penalty_cap": 0.35,
            "route_delta_min": -0.30,
            "route_delta_max": 0.25,
        },
        "nodes": nodes,
    }
    OUT_PATH.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Initialized {OUT_PATH} with {len(nodes)} phylogenetic nodes (active route={len(ROUTE_SEED_NODES)}, positive step={len(STEP_POSITIVE_SEEDS)}, migrated TG={len(nodes)-1-len(ROUTE_SEED_NODES)-len(STEP_POSITIVE_SEEDS)}).")


if __name__ == "__main__":
    main()
