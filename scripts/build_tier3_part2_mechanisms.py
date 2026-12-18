#!/usr/bin/env python3
"""
Build Part II of Tier 3 Expert Evaluation:
  12 real, untouched native ReFIT open-system `IMPORT` + elementary electron-flow
  (`electron_events` + `retro_moves`) pathways harvested from `fda2329_retroe_stage2g/groups/`.

Each trace renders:
  - Target product + precursors + extracted open-system `IMPORT` species (vector SVG)
  - Every elementary mechanistic step (State_k -> State_{k+1}) as pure vector SVG
    with exact `retro_moves` donor atoms highlighted in crimson (#DC2626) and
    acceptor atoms highlighted in cobalt (#1D4ED8), plus exact element-labeled
    electron-flow notation (e.g., `2e⁻: LP(N) → Bond(N–C) | 2e⁻: Bond(C=O) → O⁻`).
  - Strictly anonymized (ZERO model names, ChEMBL IDs, or author info).
"""

import glob
import json
import os
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

try:
    from rdkit.Chem import rdCoordGen
    HAS_COORDGEN = True
except ImportError:
    HAS_COORDGEN = False

RDLogger.DisableLog("rdApp.*")

GROUPS_DIR = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig4_grand_campaign_20261214/fda2329_retroe_stage2g/groups"
WEB_DIR = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/tier3_expert_blind_survey_20261217/web_survey_svg"
DATA_DIR = os.path.join(WEB_DIR, "data")
KEY_OUT = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/tier3_expert_blind_survey_20261217/part2_mech_key_PRIVATE.json"

N_TRACES = 12


def strip_maps(smi):
    m = Chem.MolFromSmiles(smi)
    if not m:
        return smi
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=True)


def mol_to_svg_highlighted(mapped_smi, donor_maps=None, acceptor_maps=None, w=420, h=230):
    """Render atom-mapped SMILES as clean vector SVG, highlighting donor/acceptor atoms from retro_moves."""
    mol = Chem.MolFromSmiles(mapped_smi)
    if mol is None:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"></svg>'
    mol = Chem.Mol(mol)
    donor_maps = set(donor_maps or [])
    acceptor_maps = set(acceptor_maps or [])

    hl_atoms = []
    hl_colors = {}
    for a in mol.GetAtoms():
        am = a.GetAtomMapNum()
        idx = a.GetIdx()
        if am in donor_maps and am in acceptor_maps:
            hl_atoms.append(idx)
            hl_colors[idx] = (0.58, 0.20, 0.92, 0.30)  # purple overlap
        elif am in donor_maps:
            hl_atoms.append(idx)
            hl_colors[idx] = (0.86, 0.15, 0.15, 0.28)  # crimson donor
        elif am in acceptor_maps:
            hl_atoms.append(idx)
            hl_colors[idx] = (0.11, 0.31, 0.85, 0.28)  # cobalt acceptor
        a.SetAtomMapNum(0)  # Hide raw map numbers for clean ACS presentation!

    try:
        if HAS_COORDGEN:
            rdCoordGen.AddCoords(mol)
        else:
            Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        Chem.rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.bondLineWidth = 2.0
    opts.minFontSize = 13
    opts.maxFontSize = 22
    opts.padding = 0.06
    opts.clearBackground = False
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer, mol,
            highlightAtoms=hl_atoms if hl_atoms else None,
            highlightAtomColors=hl_colors if hl_colors else None,
        )
    except Exception:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"width='[^']*'\s*height='[^']*'", "width='100%' height='100%'", svg, count=1)
    svg = re.sub(r'<rect[^>]*style=[\'"]opacity:1\.0;fill:#FFFFFF[^>]*/>', "", svg)
    return svg.strip()


def format_retro_moves(mapped_smi, moves):
    """Translate raw `retro_moves` into crisp bilingual element-labeled arrow notation."""
    mol = Chem.MolFromSmiles(mapped_smi)
    map_to_sym = {}
    if mol:
        for a in mol.GetAtoms():
            if a.GetAtomMapNum():
                chg = a.GetFormalCharge()
                cs = ("+" if chg > 0 else ("-" if chg < 0 else ""))
                map_to_sym[a.GetAtomMapNum()] = f"{a.GetSymbol()}{cs}"

    def fmt_end(end):
        kind = end.get("kind", "ATOM")
        atoms = end.get("atoms", [])
        syms = [map_to_sym.get(a, f"#{a}") for a in atoms]
        if kind == "LP":
            return f"LP({syms[0]})" if syms else "LP"
        if kind == "BOND" and len(syms) >= 2:
            return f"Bond({syms[0]}–{syms[1]})"
        return f"Atom({syms[0]})" if syms else kind

    donors, acceptors = set(), set()
    parts_en, parts_zh = [], []
    for mv in (moves or []):
        e = mv.get("electrons", 2)
        src = mv.get("source", {})
        snk = mv.get("sink", {})
        donors.update(src.get("atoms", []))
        acceptors.update(snk.get("atoms", []))
        s_str, k_str = fmt_end(src), fmt_end(snk)
        parts_en.append(f"{e}e⁻: {s_str} → {k_str}")
        parts_zh.append(f"{e}e⁻ 转移：{s_str} → {k_str}")

    return {
        "donors": sorted(donors),
        "acceptors": sorted(acceptors),
        "arrows_en": "  |  ".join(parts_en) if parts_en else "Elementary electron redistribution",
        "arrows_zh": "  ； ".join(parts_zh) if parts_zh else "基元电子重排",
    }


def extract_imported_species(precursors, forward_state_0):
    """Identify open-system IMPORT species present in forward_state[0] beyond main precursors."""
    prec_set = {strip_maps(p) for p in precursors}
    frags = [strip_maps(x) for x in forward_state_0.split(".") if x.strip()]
    imported = [f for f in frags if f not in prec_set]
    # Also include small inorganic/reagent precursors (<=8 heavy atoms) as reagent/import partners
    if not imported:
        for f in frags:
            m = Chem.MolFromSmiles(f)
            if m and m.GetNumHeavyAtoms() <= 8:
                imported.append(f)
    return list(dict.fromkeys(imported))


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    # Harvest diverse multi-event native ReFIT traces across the top 15 we identified + scan cleanly
    target_dirs = [
        "fda_1323_CHEMBL1200969__b00",
        "fda_0966_CHEMBL285674__b00",
        "fda_1963_CHEMBL4303525__b00",
        "fda_1544_CHEMBL344159__b00",
        "fda_0471_CHEMBL1628233__b00",
        "fda_1019_CHEMBL1201016__b00",
        "fda_1893_CHEMBL4585668__b00",
        "fda_0607_CHEMBL1201041__b00",
        "fda_2119_CHEMBL1199307__b00",
        "fda_1615_CHEMBL973__b00",
        "fda_0540_CHEMBL569713__b00",
        "fda_2149_CHEMBL1256987__b00",
        "fda_1970_CHEMBL4085457__b00",
        "fda_1185_CHEMBL93__b00",
    ]

    picked = []
    seen_rxn = set()
    for td in target_dirs:
        sg = os.path.join(GROUPS_DIR, td, "scored_group.json")
        if not os.path.exists(sg):
            continue
        arr = json.load(open(sg))
        best_r = None
        for item in arr:
            if item.get("status") != "stock_solved":
                continue
            for r in item.get("reactions", []):
                ev = r.get("electron_events")
                if ev and len(ev) >= 2 and r.get("reaction_smiles") not in seen_rxn:
                    if best_r is None or len(ev) > len(best_r["electron_events"]):
                        best_r = r
        if best_r is None:
            continue
        seen_rxn.add(best_r["reaction_smiles"])
        prod_m = Chem.MolFromSmiles(best_r["product"])
        if not prod_m:
            continue
        picked.append((td, best_r, prod_m))
        if len(picked) >= N_TRACES:
            break

    mech_index = []
    private_key = []

    for idx, (td, rxn, prod_m) in enumerate(picked, 1):
        mid = f"M{idx:02d}"
        events = rxn["electron_events"]
        precursors = rxn.get("precursors", [])
        imported = extract_imported_species(precursors, events[0]["forward_state"])

        formula = rdMolDescriptors.CalcMolFormula(prod_m)
        mw = round(Descriptors.MolWt(prod_m), 1)
        bertz = round(GraphDescriptors.BertzCT(prod_m), 1)
        chiral = len(Chem.FindMolChiralCenters(prod_m, includeUnassigned=True))
        rings = prod_m.GetRingInfo().NumRings()

        elem_steps = []
        for s_idx, ev in enumerate(events, 1):
            fs = ev["forward_state"]
            ns = ev["expected_successor"]
            mv_info = format_retro_moves(fs, ev.get("retro_moves", []))
            elem_steps.append({
                "step_num": s_idx,
                "arrows_zh": mv_info["arrows_zh"],
                "arrows_en": mv_info["arrows_en"],
                "before_svg": mol_to_svg_highlighted(fs, mv_info["donors"], mv_info["acceptors"], 440, 220),
                "after_svg": mol_to_svg_highlighted(ns, mv_info["donors"], mv_info["acceptors"], 440, 220),
            })

        import_objs = [
            {"smiles": imp, "svg": mol_to_svg_highlighted(imp, w=180, h=110)}
            for imp in imported[:4]
        ]

        case_obj = {
            "mid": mid,
            "idx": idx,
            "formula": formula,
            "mw": mw,
            "bertz": bertz,
            "chiral": chiral,
            "rings": rings,
            "n_elem_steps": len(elem_steps),
            "product_svg": mol_to_svg_highlighted(rxn["product"], w=460, h=250),
            "precursor_svgs": [mol_to_svg_highlighted(p, w=320, h=190) for p in sorted(precursors, key=len, reverse=True)],
            "imports": import_objs,
            "elem_steps": elem_steps,
        }
        with open(os.path.join(DATA_DIR, f"{mid}.json"), "w", encoding="utf-8") as f:
            json.dump(case_obj, f, ensure_ascii=False)

        mech_index.append({
            "mid": mid,
            "idx": idx,
            "formula": formula,
            "mw": mw,
            "bertz": bertz,
            "chiral": chiral,
            "n_elem_steps": len(elem_steps),
            "n_imports": len(import_objs),
        })
        private_key.append({
            "mid": mid,
            "source_task_id": td,
            "reaction_smiles": rxn["reaction_smiles"],
            "n_elem_steps": len(elem_steps),
            "imports": imported,
        })

    with open(os.path.join(WEB_DIR, "mech_public.json"), "w", encoding="utf-8") as f:
        json.dump(mech_index, f, ensure_ascii=False, indent=2)

    with open(KEY_OUT, "w", encoding="utf-8") as f:
        json.dump(private_key, f, indent=2)

    # Privacy/blinding check
    for fn in ["mech_public.json"] + [f"data/{m['mid']}.json" for m in mech_index]:
        with open(os.path.join(WEB_DIR, fn), encoding="utf-8") as f:
            txt = f.read().lower()
        for bad in ["wangyu", "whaley", "mechet", "retro-e", "retrochimera", "chemcensor", "chembl", "eplan", "fiona"]:
            assert bad not in txt, f"LEAK FOUND in {fn}: {bad}"

    print(f"SUCCESS: Built {len(mech_index)} native ReFIT IMPORT + elementary electron-flow traces (0 leaks)!")
    for m in mech_index:
        print(f"  {m['mid']} | {m['formula']:16s} | MW={m['mw']:5.1f} | Bertz={m['bertz']:6.1f} | {m['n_elem_steps']} elem steps | {m['n_imports']} IMPORT species")


if __name__ == "__main__":
    main()
