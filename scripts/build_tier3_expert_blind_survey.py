#!/usr/bin/env python3
"""
Build Tier 3 Blinded Expert Chemist Evaluation Survey (NMI Gold Standard).

Strictly unbiased curation:
  - Source: FDA-2329 paired top-1 routes (`Retro-E-Plan (Co-Evolved)` vs `Pure RetroChimera+Retro*`)
  - Selection depends ONLY on target/route complexity (BertzCT, stereocenters, rings,
    3-8 steps for both arms, distinct routes Jaccard < 0.70, unique Murcko scaffold).
  - ZERO conditioning on model scores or ChemCensor outcomes.
  - Balanced 15/15 randomized Route A / Route B assignment (seed=20261217).

Outputs (all on Ceph):
  - outputs/diagnostics/tier3_expert_blind_survey_20261217/
      expert_blind_survey.html       (single-file zero-dependency interactive survey)
      route_cards/                   (standalone ACS-1996 PNGs for 问卷星/Qualtrics)
      blind_key_PRIVATE.json         (private unblinding key -- DO NOT SHARE with raters)
      survey_manifest_PUBLIC.json    (anonymized case list without model identities)
      wjx_import_template.txt        (ready-to-paste text for 问卷星 / Qualtrics)
"""

import base64
import io
import json
import math
import os
import random
from collections import defaultdict, deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Scaffolds import MurckoScaffold

try:
    from rdkit.Chem import rdCoordGen
    HAS_COORDGEN = True
except ImportError:
    HAS_COORDGEN = False

RDLogger.DisableLog("rdApp.*")

CACHE_PATH = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig4_grand_campaign_20261214/fda2329_top4_routes_cache_20261214.json"
OUT_DIR = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/tier3_expert_blind_survey_20261217"
CARDS_DIR = os.path.join(OUT_DIR, "route_cards")

K_EPLAN = "Retro-E-Plan (Co-Evolved)"
K_BASE = "Pure RetroChimera+Retro*"
N_CASES = 30
SEED = 20261217


def canon_smi(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return Chem.MolToSmiles(m, isomericSmiles=True)


def canon_rxn(r):
    if ">>" not in r:
        return None
    lhs, rhs = r.split(">>", 1)
    ls = [canon_smi(x) for x in lhs.split(".") if x.strip()]
    rs = [canon_smi(x) for x in rhs.split(".") if x.strip()]
    if not ls or not rs or any(x is None for x in ls + rs):
        return None
    return ".".join(sorted(ls)) + ">>" + ".".join(sorted(rs))


def get_root_and_canon(rxns):
    crxns = [canon_rxn(r) for r in rxns]
    if any(x is None for x in crxns):
        return None, None
    prods = []
    reacts = set()
    for r in crxns:
        lhs, rhs = r.split(">>")
        for x in lhs.split("."):
            reacts.add(x)
        for x in rhs.split("."):
            prods.append(x)
    roots = [p for p in prods if p not in reacts]
    if not roots:
        return None, None
    return roots[0], crxns


def order_forward_steps(rxn_list, target_smi):
    """Order reactions in forward synthetic order (leaves -> intermediates -> target)."""
    parsed = []
    for idx, r in enumerate(rxn_list):
        cr = canon_rxn(r)
        if not cr:
            continue
        lhs, rhs = cr.split(">>")
        r_mols = [x for x in lhs.split(".") if x]
        p_mols = [x for x in rhs.split(".") if x]
        parsed.append({"idx": idx, "reactants": r_mols, "products": p_mols, "rxn": cr})

    # Map product -> step index
    prod_to_step = {}
    for i, st in enumerate(parsed):
        for p in st["products"]:
            prod_to_step[p] = i

    # Dependency graph: dep -> step (dep must happen before step)
    indeg = [0] * len(parsed)
    adj = defaultdict(list)
    for i, st in enumerate(parsed):
        deps = set()
        for r in st["reactants"]:
            if r in prod_to_step and prod_to_step[r] != i:
                deps.add(prod_to_step[r])
        for d in deps:
            adj[d].append(i)
            indeg[i] += 1

    # Kahn's topological sort; break ties by placing target-producing step last
    q = deque(sorted([i for i in range(len(parsed)) if indeg[i] == 0]))
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(order) < len(parsed):
        # Fallback: reverse retrosynthesis order
        order = list(range(len(parsed) - 1, -1, -1))

    # Ensure final step produces target_smi if possible
    ordered_steps = [parsed[i] for i in order]
    tgt_indices = [i for i, st in enumerate(ordered_steps) if target_smi in st["products"]]
    if tgt_indices and tgt_indices[-1] != len(ordered_steps) - 1:
        t_st = ordered_steps.pop(tgt_indices[-1])
        ordered_steps.append(t_st)
    return ordered_steps


def render_mol_acs(smiles, box_w, box_h):
    """Render a single molecule in crisp ACS-1996 monochrome with 1:1 aspect ratio."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return Image.new("RGB", (box_w, box_h), "white")
    mol = Chem.Mol(mol)
    try:
        if HAS_COORDGEN:
            rdCoordGen.AddCoords(mol)
        else:
            Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        Chem.rdDepictor.Compute2DCoords(mol)

    # 2x supersampling with exact aspect ratio preserved
    scale = 2
    w, h = int(box_w * scale), int(box_h * scale)
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.bondLineWidth = 2.4
    opts.fixedBondLength = 34.0
    opts.minFontSize = 16
    opts.maxFontSize = 26
    opts.padding = 0.08
    opts.clearBackground = True
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    except Exception:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")
    img = img.resize((box_w, box_h), Image.Resampling.LANCZOS)
    return img


def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_target_card(target_smi, case_num, info):
    """Render crisp target molecule card with anonymous metadata."""
    W, H = 760, 420
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(20, bold=True)
    f_sub = load_font(15, bold=False)

    # Header bar
    draw.rectangle([0, 0, W, 52], fill="#F4F6F9")
    draw.line([0, 52, W, 52], fill="#D8DEE9", width=2)
    draw.text((18, 14), f"Case {case_num:02d} — Target Molecule (FDA-Approved Complex Drug)", fill="#111827", font=f_title)

    mol_img = render_mol_acs(target_smi, W - 40, H - 108)
    canvas.paste(mol_img, (20, 60))

    # Footer metadata bar
    draw.line([0, H - 42, W, H - 42], fill="#E5E7EB", width=1)
    meta = (
        f"Formula: {info['formula']}   |   MW: {info['mw']:.1f} Da   |   "
        f"Stereocenters: {info['chiral']}   |   Rings: {info['rings']}   |   "
        f"BertzCT: {info['bertz']:.0f}"
    )
    draw.text((18, H - 30), meta, fill="#374151", font=f_sub)
    draw.rectangle([0, 0, W - 1, H - 1], outline="#CBD5E1", width=2)
    return canvas


def render_route_card(steps, target_smi, label_text, header_bg="#1E293B"):
    """Render a full multi-step synthesis scheme as a crisp ACS-style vertical figure."""
    n_steps = len(steps)
    W = 1120
    HEADER_H = 54
    ROW_H = 230
    PAD_X = 20
    H = HEADER_H + n_steps * ROW_H + 16

    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    f_hdr = load_font(21, bold=True)
    f_step = load_font(16, bold=True)
    f_sym = load_font(28, bold=True)
    f_tag = load_font(14, bold=True)

    # Header
    draw.rectangle([0, 0, W, HEADER_H], fill=header_bg)
    draw.text((20, 14), f"{label_text}   ({n_steps} synthetic steps, forward order)", fill="white", font=f_hdr)

    for idx, st in enumerate(steps):
        y0 = HEADER_H + idx * ROW_H
        if idx % 2 == 1:
            draw.rectangle([1, y0, W - 2, y0 + ROW_H], fill="#FAFBFC")
        draw.line([0, y0 + ROW_H, W, y0 + ROW_H], fill="#E2E8F0", width=1)

        # Step badge
        badge_x, badge_y = PAD_X, y0 + 14
        draw.rounded_rectangle([badge_x, badge_y, badge_x + 86, badge_y + 30], radius=6, fill="#EFF6FF", outline="#93C5FD", width=1)
        draw.text((badge_x + 14, badge_y + 6), f"Step {idx + 1}", fill="#1D4ED8", font=f_step)

        reacts = st["reactants"]
        prods = st["products"]
        prod_smi = prods[0]
        is_target = (prod_smi == target_smi)

        # Layout: left side for reactants (x=120..690), arrow (x=700..770), right side for product (x=780..1100)
        rx_left, rx_right = 118, 690
        arrow_x0, arrow_x1 = 702, 766
        pr_left, pr_right = 778, W - 18

        mol_y = y0 + 12
        mol_h = ROW_H - 24

        # Draw reactants
        k = len(reacts)
        if k == 1:
            r_img = render_mol_acs(reacts[0], rx_right - rx_left, mol_h)
            canvas.paste(r_img, (rx_left, mol_y))
        else:
            # Cap visual slots cleanly; sort largest molecules first
            reacts_sorted = sorted(reacts, key=lambda s: len(s), reverse=True)
            plus_w = 28
            slot_w = max(110, (rx_right - rx_left - plus_w * (k - 1)) // k)
            cur_x = rx_left
            for j, rsmi in enumerate(reacts_sorted):
                r_img = render_mol_acs(rsmi, slot_w, mol_h)
                canvas.paste(r_img, (cur_x, mol_y))
                cur_x += slot_w
                if j < k - 1:
                    draw.text((cur_x + 5, y0 + ROW_H // 2 - 18), "+", fill="#334155", font=f_sym)
                    cur_x += plus_w

        # Reaction arrow
        ay = y0 + ROW_H // 2
        draw.line([arrow_x0, ay, arrow_x1 - 8, ay], fill="#0F172A", width=3)
        draw.polygon([(arrow_x1, ay), (arrow_x1 - 12, ay - 7), (arrow_x1 - 12, ay + 7)], fill="#0F172A")

        # Draw product
        p_img = render_mol_acs(prod_smi, pr_right - pr_left, mol_h)
        canvas.paste(p_img, (pr_left, mol_y))

        if is_target:
            tx, ty = pr_right - 92, y0 + 12
            draw.rounded_rectangle([tx, ty, tx + 82, ty + 26], radius=5, fill="#DCFCE7", outline="#16A34A", width=1)
            draw.text((tx + 14, ty + 4), "TARGET", fill="#15803D", font=f_tag)

    draw.rectangle([0, 0, W - 1, H - 1], outline="#CBD5E1", width=2)
    return canvas


def img_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    os.makedirs(CARDS_DIR, exist_ok=True)
    with open(CACHE_PATH) as f:
        cache = json.load(f)

    # 1. Unbiased candidate curation purely by target + route difficulty
    cands = []
    for cid in sorted(set(cache[K_EPLAN].keys()) & set(cache[K_BASE].keys())):
        r1_l, r2_l = cache[K_EPLAN][cid], cache[K_BASE][cid]
        if not r1_l or not r2_l:
            continue
        r1, r2 = r1_l[0], r2_l[0]
        n1, n2 = len(r1["rxn_smiles"]), len(r2["rxn_smiles"])
        if not (3 <= n1 <= 8 and 3 <= n2 <= 8):
            continue
        root1, cr1 = get_root_and_canon(r1["rxn_smiles"])
        root2, cr2 = get_root_and_canon(r2["rxn_smiles"])
        if not root1 or not root2 or root1 != root2:
            continue
        s1, s2 = set(cr1), set(cr2)
        jacc = len(s1 & s2) / max(1, len(s1 | s2))
        if jacc >= 0.70:
            continue
        mol = Chem.MolFromSmiles(root1)
        if not mol:
            continue
        mw = Descriptors.MolWt(mol)
        bertz = GraphDescriptors.BertzCT(mol)
        chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        rings = mol.GetRingInfo().NumRings()
        if not (350 <= mw <= 980 and rings >= 3 and bertz >= 850):
            continue
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        diff_score = (bertz / 1000.0) + 0.35 * chiral + 0.25 * rings + 0.20 * min(n1, n2)
        cands.append({
            "cid": cid,
            "target_smi": root1,
            "scaf": scaf,
            "formula": formula,
            "mw": round(mw, 1),
            "bertz": round(bertz, 1),
            "chiral": chiral,
            "rings": rings,
            "n_eplan": n1,
            "n_base": n2,
            "jaccard": round(jacc, 3),
            "diff_score": round(diff_score, 3),
            "eplan_rxns": r1["rxn_smiles"],
            "base_rxns": r2["rxn_smiles"],
        })

    cands.sort(key=lambda x: x["diff_score"], reverse=True)
    selected = []
    seen_scaf = set()
    for c in cands:
        if c["scaf"] in seen_scaf:
            continue
        seen_scaf.add(c["scaf"])
        selected.append(c)
        if len(selected) >= N_CASES:
            break

    # 2. Balanced 15/15 random blinding (A vs B)
    rng = random.Random(SEED)
    a_is_eplan_flags = [True] * (len(selected) // 2) + [False] * (len(selected) - len(selected) // 2)
    rng.shuffle(a_is_eplan_flags)

    blind_key = []
    public_cases = []
    wjx_lines = [
        "================================================================",
        "盲评问卷文本模板（可直接导入问卷星 / 腾讯问卷 / Qualtrics）",
        "每道题请插入对应的 route_cards/QXX_target.png, QXX_routeA.png, QXX_routeB.png",
        "================================================================\n",
    ]

    for idx, (c, a_is_eplan) in enumerate(zip(selected, a_is_eplan_flags), 1):
        qid = f"Q{idx:02d}"
        steps_eplan = order_forward_steps(c["eplan_rxns"], c["target_smi"])
        steps_base = order_forward_steps(c["base_rxns"], c["target_smi"])

        if a_is_eplan:
            steps_a, steps_b = steps_eplan, steps_base
            arm_a, arm_b = K_EPLAN, K_BASE
        else:
            steps_a, steps_b = steps_base, steps_eplan
            arm_a, arm_b = K_BASE, K_EPLAN

        img_tgt = render_target_card(c["target_smi"], idx, c)
        img_a = render_route_card(steps_a, c["target_smi"], f"Case {idx:02d} — Route A", header_bg="#1E3A5F")
        img_b = render_route_card(steps_b, c["target_smi"], f"Case {idx:02d} — Route B", header_bg="#334155")

        img_tgt.save(os.path.join(CARDS_DIR, f"{qid}_target.png"))
        img_a.save(os.path.join(CARDS_DIR, f"{qid}_routeA.png"))
        img_b.save(os.path.join(CARDS_DIR, f"{qid}_routeB.png"))

        blind_key.append({
            "qid": qid,
            "case_num": idx,
            "cid": c["cid"],
            "target_smi": c["target_smi"],
            "formula": c["formula"],
            "mw": c["mw"],
            "bertz": c["bertz"],
            "chiral": c["chiral"],
            "rings": c["rings"],
            "diff_score": c["diff_score"],
            "jaccard": c["jaccard"],
            "route_A_model": arm_a,
            "route_B_model": arm_b,
            "route_A_steps": len(steps_a),
            "route_B_steps": len(steps_b),
            "eplan_is": "A" if a_is_eplan else "B",
        })

        public_cases.append({
            "qid": qid,
            "case_num": idx,
            "formula": c["formula"],
            "mw": c["mw"],
            "bertz": c["bertz"],
            "chiral": c["chiral"],
            "rings": c["rings"],
            "steps_A": len(steps_a),
            "steps_B": len(steps_b),
            "target_b64": img_to_b64(img_tgt),
            "routeA_b64": img_to_b64(img_a),
            "routeB_b64": img_to_b64(img_b),
        })

        wjx_lines.append(
            f"[{qid}] 目标分子：Formula {c['formula']} | MW {c['mw']} | {c['chiral']}个手性中心 | {c['rings']}个环 | BertzCT={c['bertz']:.0f}\n"
            f"  图片: {qid}_target.png, {qid}_routeA.png ({len(steps_a)}步), {qid}_routeB.png ({len(steps_b)}步)\n"
            f"  1) Route A 实验可执行性 (1=不可行/致命机理缺陷 ~ 5=可直接进实验室尝试)\n"
            f"  2) Route B 实验可执行性 (1=不可行/致命机理缺陷 ~ 5=可直接进实验室尝试)\n"
            f"  3) Route A 存在的致命缺陷 [多选]: 无明显缺陷 / 化学选择性冲突 / 区域选择性错误 / 立体化学失控 / 机理电子流不通 / 保护基或氧化还原冗余\n"
            f"  4) Route B 存在的致命缺陷 [多选]: 无明显缺陷 / 化学选择性冲突 / 区域选择性错误 / 立体化学失控 / 机理电子流不通 / 保护基或氧化还原冗余\n"
            f"  5) 综合优先推荐 (单选): 强烈推荐 Route A / 倾向 Route A / 相当(Tie) / 倾向 Route B / 强烈推荐 Route B\n"
        )

    # Save private key and public manifest
    with open(os.path.join(OUT_DIR, "blind_key_PRIVATE.json"), "w") as f:
        json.dump({
            "seed": SEED,
            "selection_protocol": "Unbiased top-30 unique-Murcko-scaffold FDA drugs ranked purely by composite complexity score (BertzCT/1000 + 0.35*chiral + 0.25*rings + 0.20*min_steps) among distinct multi-step pairs (3-8 steps each, Jaccard < 0.70, MW 350-980, Rings >= 3, BertzCT >= 850). Zero conditioning on model scores or ChemCensor outcomes.",
            "n_cases": len(blind_key),
            "cases": blind_key,
        }, f, indent=2)

    with open(os.path.join(OUT_DIR, "survey_manifest_PUBLIC.json"), "w") as f:
        json.dump([
            {k: v for k, v in p.items() if not k.endswith("_b64")}
            for p in public_cases
        ], f, indent=2)

    with open(os.path.join(OUT_DIR, "wjx_import_template.txt"), "w") as f:
        f.write("\n".join(wjx_lines))

    # 3. Build single-file interactive HTML questionnaire (strictly NO unblinding info!)
    cases_json = json.dumps(public_cases)
    html = build_html(cases_json, len(public_cases))
    html_path = os.path.join(OUT_DIR, "expert_blind_survey.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    # Summary stats
    bertzs = sorted(c["bertz"] for c in blind_key)
    chirals = sorted(c["chiral"] for c in blind_key)
    rings = sorted(c["rings"] for c in blind_key)
    print(f"SUCCESS: Built {len(blind_key)} ultra-hard blinded cases.")
    print(f"  BertzCT median={bertzs[len(bertzs)//2]:.1f} (range {bertzs[0]:.1f}-{bertzs[-1]:.1f})")
    print(f"  Chiral  median={chirals[len(chirals)//2]} (range {chirals[0]}-{chirals[-1]})")
    print(f"  Rings   median={rings[len(rings)//2]} (range {rings[0]}-{rings[-1]})")
    print(f"  Balanced A/B split: E-Plan in A = {sum(1 for x in blind_key if x['eplan_is']=='A')}, in B = {sum(1 for x in blind_key if x['eplan_is']=='B')}")
    print(f"  HTML size: {os.path.getsize(html_path)/1024/1024:.2f} MB -> {html_path}")


def build_html(cases_json, n_cases):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>有机合成路线双盲专家评审问卷 | Blinded Retrosynthesis Expert Evaluation</title>
<style>
  :root {{
    --bg: #F8FAFC; --card: #FFFFFF; --border: #CBD5E1; --text: #0F172A; --muted: #475569;
    --accent: #1D4ED8; --accent-light: #EFF6FF; --green: #15803D; --red: #B91C1C;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.55;
  }}
  .topbar {{
    position: sticky; top: 0; z-index: 50; background: #0F172A; color: #FFF;
    padding: 12px 24px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.15);
  }}
  .topbar h1 {{ margin: 0; font-size: 17px; font-weight: 700; }}
  .progress-wrap {{ display: flex; align-items: center; gap: 12px; font-size: 13px; }}
  .progress-bar {{ width: 180px; height: 8px; background: #334155; border-radius: 99px; overflow: hidden; }}
  .progress-fill {{ height: 100%; background: #38BDF8; width: 0%; transition: width 0.25s; }}
  .btn {{
    border: none; border-radius: 6px; padding: 8px 14px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: opacity 0.15s;
  }}
  .btn:hover {{ opacity: 0.9; }}
  .btn-primary {{ background: #2563EB; color: #FFF; }}
  .btn-success {{ background: #16A34A; color: #FFF; }}
  .btn-outline {{ background: #FFF; color: #1E293B; border: 1px solid #CBD5E1; }}
  .container {{ max-width: 1360px; margin: 22px auto; padding: 0 18px 80px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 20px 24px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }}
  .intro-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-top: 14px; }}
  label.field {{ display: flex; flex-direction: column; font-size: 13px; font-weight: 600; color: #334155; gap: 5px; }}
  label.field input, label.field select {{
    padding: 8px 10px; border: 1px solid #CBD5E1; border-radius: 6px; font-size: 14px; font-weight: 400;
  }}
  .nav-pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }}
  .pill {{
    width: 36px; height: 32px; border-radius: 6px; border: 1px solid #CBD5E1; background: #FFF;
    font-size: 12px; font-weight: 600; cursor: pointer; color: #334155;
  }}
  .pill.active {{ border: 2px solid #1D4ED8; background: #EFF6FF; color: #1D4ED8; }}
  .pill.done {{ background: #DCFCE7; border-color: #16A34A; color: #15803D; }}
  .pill.done.active {{ border: 2px solid #1D4ED8; }}
  .target-box {{ text-align: center; margin-bottom: 16px; }}
  .target-box img {{ max-width: 680px; width: 100%; border-radius: 8px; cursor: zoom-in; }}
  .routes-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 980px) {{ .routes-grid {{ grid-template-columns: 1fr; }} }}
  .route-col {{ border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px; background: #FFFFFF; }}
  .route-col img {{ width: 100%; height: auto; display: block; border-radius: 6px; cursor: zoom-in; }}
  .zoom-hint {{ font-size: 12px; color: #64748B; text-align: right; margin-top: 4px; }}
  .q-block {{ margin-top: 14px; padding-top: 12px; border-top: 1px dashed #CBD5E1; }}
  .q-title {{ font-size: 14px; font-weight: 700; margin-bottom: 8px; color: #0F172A; }}
  .likert {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .likert label {{
    flex: 1; min-width: 54px; text-align: center; border: 1px solid #CBD5E1; border-radius: 6px;
    padding: 7px 4px; cursor: pointer; font-size: 13px; background: #F8FAFC;
  }}
  .likert input {{ display: none; }}
  .likert label.selected {{ background: #1D4ED8; color: #FFF; border-color: #1D4ED8; font-weight: 700; }}
  .flaws {{ display: flex; flex-wrap: wrap; gap: 7px; }}
  .flaws label {{
    border: 1px solid #CBD5E1; border-radius: 99px; padding: 5px 11px; font-size: 12px;
    cursor: pointer; background: #F8FAFC; user-select: none;
  }}
  .flaws input {{ margin-right: 4px; }}
  .flaws label.checked {{ background: #FEE2E2; border-color: #DC2626; color: #991B1B; font-weight: 600; }}
  .flaws label.checked.none-flaw {{ background: #DCFCE7; border-color: #16A34A; color: #166534; }}
  .pref-bar {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 8px; }}
  @media (max-width: 720px) {{ .pref-bar {{ grid-template-columns: 1fr; }} }}
  .pref-bar label {{
    text-align: center; border: 1.5px solid #CBD5E1; border-radius: 8px; padding: 10px 6px;
    cursor: pointer; font-size: 13px; font-weight: 600; background: #F8FAFC;
  }}
  .pref-bar input {{ display: none; }}
  .pref-bar label.selected {{ background: #0F172A; color: #FFF; border-color: #0F172A; }}
  .pager {{ display: flex; justify-content: space-between; align-items: center; margin-top: 20px; }}
  .lightbox {{
    display: none; position: fixed; inset: 0; z-index: 999; background: rgba(15,23,42,0.88);
    align-items: center; justify-content: center; padding: 20px; cursor: zoom-out;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 96vw; max-height: 94vh; border-radius: 8px; background: #FFF; }}
  .note-input {{ width: 100%; padding: 8px 10px; border: 1px solid #CBD5E1; border-radius: 6px; font-size: 13px; margin-top: 6px; }}
  .badge-info {{ display: inline-block; background: #EFF6FF; color: #1E40AF; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
</style>
</head>
<body>

<div class="topbar">
  <h1>复杂药物多步逆合成路线双盲专家评审问卷 (Blinded Organic Synthesis Evaluation, N={n_cases})</h1>
  <div class="progress-wrap">
    <span id="progText">已完成 0 / {n_cases}</span>
    <div class="progress-bar"><div class="progress-fill" id="progFill"></div></div>
    <button class="btn btn-success" onclick="exportJSON()">导出结果 JSON</button>
    <button class="btn btn-primary" onclick="exportCSV()">导出 CSV</button>
  </div>
</div>

<div class="container">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong style="font-size:16px;">评审说明 / Evaluation Instructions</strong>
      <span class="badge-info">自动本地保存进度 · 点击任意化学结构图可放大查看</span>
    </div>
    <p style="margin:8px 0 6px;font-size:13.5px;color:#334155;">
      本问卷精选 <b>{n_cases} 个高复杂度 FDA 批准药物</b>（高 BertzCT、多环系、多手性中心），每个目标分子提供两条匿名的多步合成路线（<b>Route A</b> 与 <b>Route B</b>，顺序已随机打乱，已按正向合成顺序 Step 1 → Target 排列）。
      请您以一线有机合成化学家的专业判断，对每组路线进行快速盲评（每题约 30–45 秒，总计约 15–20 分钟）。完成后点击右上角 <b>“导出结果 JSON”</b> 发回即可。
    </p>
    <div class="intro-grid">
      <label class="field">评审专家姓名/代号 (Rater Name / ID)
        <input id="rater_name" placeholder="例如: Prof. Zhang" oninput="saveMeta()" />
      </label>
      <label class="field">单位与职称 (Affiliation & Title)
        <input id="rater_affil" placeholder="例如: XX大学 化学系 教授" oninput="saveMeta()" />
      </label>
      <label class="field">有机合成研究年限 (Years of Experience)
        <select id="rater_years" onchange="saveMeta()">
          <option value="">请选择 / Select</option>
          <option value="3-5">3–5 年 (PhD / Postdoc)</option>
          <option value="5-10">5–10 年 (PI / Senior Chemist)</option>
          <option value="10+">10 年以上 (Professor / Principal Scientist)</option>
        </select>
      </label>
      <label class="field">主要研究方向 (Specialty)
        <input id="rater_area" placeholder="例如: 全合成 / 药物化学 / 方法学" oninput="saveMeta()" />
      </label>
    </div>
  </div>

  <div class="card" style="padding:14px 18px;">
    <div style="font-size:12.5px;color:#475569;margin-bottom:8px;">题目导航（绿色表示已完成当前题全部必选项）：</div>
    <div class="nav-pills" id="navPills"></div>
  </div>

  <div class="card" id="caseCard"></div>
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightboxImg" src="" alt="Zoomed view" />
</div>

<script>
const CASES = {cases_json};
const STORAGE_KEY = "tier3_blind_retrosynth_survey_v1";

const FLAWS = [
  {{id: "none", label: "无明显致命缺陷 (None)"}},
  {{id: "chemo", label: "化学选择性/官能团冲突 (Chemoselectivity)"}},
  {{id: "regio", label: "区域选择性错误 (Regioselectivity)"}},
  {{id: "stereo", label: "立体化学失控/消旋 (Stereochemistry)"}},
  {{id: "mech", label: "电子流/机理不可行 (Invalid Mechanism)"}},
  {{id: "pg_redox", label: "保护基或氧化还原冗余 (PG/Redox)"}}
];

const PREFS = [
  {{val: "strong_A", label: "强烈推荐 Route A"}},
  {{val: "lean_A", label: "倾向 Route A"}},
  {{val: "tie", label: "两者相当 (Tie)"}},
  {{val: "lean_B", label: "倾向 Route B"}},
  {{val: "strong_B", label: "强烈推荐 Route B"}}
];

let state = loadState();
let curIdx = 0;

function loadState() {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw);
  }} catch(e) {{}}
  return {{ meta: {{}}, answers: {{}} }};
}}

function persist() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch(e) {{}}
  updateProgress();
}}

function saveMeta() {{
  state.meta = {{
    name: document.getElementById("rater_name").value.trim(),
    affiliation: document.getElementById("rater_affil").value.trim(),
    years: document.getElementById("rater_years").value,
    area: document.getElementById("rater_area").value.trim()
  }};
  persist();
}}

function getAns(qid) {{
  if (!state.answers[qid]) {{
    state.answers[qid] = {{ exec_A: null, exec_B: null, flaws_A: [], flaws_B: [], pref: null, note: "" }};
  }}
  return state.answers[qid];
}}

function isDone(qid) {{
  const a = state.answers[qid];
  return a && a.exec_A !== null && a.exec_B !== null && a.pref !== null;
}}

function updateProgress() {{
  const doneCount = CASES.filter(c => isDone(c.qid)).length;
  document.getElementById("progText").textContent = `已完成 ${{doneCount}} / ${{CASES.length}}`;
  document.getElementById("progFill").style.width = `${{(doneCount / CASES.length) * 100}}%`;
  renderPills();
}}

function renderPills() {{
  const el = document.getElementById("navPills");
  el.innerHTML = CASES.map((c, i) => {{
    const cls = ["pill", i === curIdx ? "active" : "", isDone(c.qid) ? "done" : ""].join(" ");
    return `<button class="${{cls}}" onclick="goTo(${{i}})">${{c.case_num}}</button>`;
  }}).join("");
}}

function zoomImg(src) {{
  document.getElementById("lightboxImg").src = src;
  document.getElementById("lightbox").classList.add("open");
}}

function setExec(qid, side, val) {{
  getAns(qid)["exec_" + side] = val;
  persist();
  renderCase();
}}

function toggleFlaw(qid, side, fid) {{
  const key = "flaws_" + side;
  const arr = getAns(qid)[key];
  if (fid === "none") {{
    getAns(qid)[key] = arr.includes("none") ? [] : ["none"];
  }} else {{
    const filtered = arr.filter(x => x !== "none");
    if (filtered.includes(fid)) {{
      getAns(qid)[key] = filtered.filter(x => x !== fid);
    }} else {{
      filtered.push(fid);
      getAns(qid)[key] = filtered;
    }}
  }}
  persist();
  renderCase();
}}

function setPref(qid, val) {{
  getAns(qid).pref = val;
  persist();
  renderCase();
}}

function setNote(qid, val) {{
  getAns(qid).note = val;
  persist();
}}

function goTo(i) {{
  curIdx = Math.max(0, Math.min(CASES.length - 1, i));
  renderCase();
  window.scrollTo({{ top: 180, behavior: "smooth" }});
}}

function renderSideControls(qid, side, ans) {{
  const execVal = ans["exec_" + side];
  const flawsArr = ans["flaws_" + side] || [];
  const likertHtml = [1,2,3,4,5].map(v => {{
    const lbls = {{1:"1 不可行", 2:"2 较差", 3:"3 一般", 4:"4 较可行", 5:"5 可直接做"}};
    return `<label class="${{execVal===v?'selected':''}}" onclick="setExec('${{qid}}','${{side}}',${{v}})"><input type="radio" />${{lbls[v]}}</label>`;
  }}).join("");
  const flawsHtml = FLAWS.map(f => {{
    const chk = flawsArr.includes(f.id);
    const cls = (chk ? "checked " : "") + (f.id === "none" ? "none-flaw" : "");
    return `<label class="${{cls}}"><input type="checkbox" ${{chk?'checked':''}} onchange="toggleFlaw('${{qid}}','${{side}}','${{f.id}}')" />${{f.label}}</label>`;
  }}).join("");
  return `
    <div class="q-block">
      <div class="q-title">Route ${{side}} 实验可执行性 (Lab Executability, 1–5) *</div>
      <div class="likert">${{likertHtml}}</div>
    </div>
    <div class="q-block">
      <div class="q-title">Route ${{side}} 主要机理/选择性缺陷 (Fatal Flaws, 可多选)</div>
      <div class="flaws">${{flawsHtml}}</div>
    </div>`;
}}

function renderCase() {{
  const c = CASES[curIdx];
  const ans = getAns(c.qid);
  const tgtSrc = "data:image/png;base64," + c.target_b64;
  const aSrc = "data:image/png;base64," + c.routeA_b64;
  const bSrc = "data:image/png;base64," + c.routeB_b64;

  const prefHtml = PREFS.map(p => `
    <label class="${{ans.pref===p.val?'selected':''}}" onclick="setPref('${{c.qid}}','${{p.val}}')">
      <input type="radio" />${{p.label}}
    </label>`).join("");

  document.getElementById("caseCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px;">
      <h2 style="margin:0;font-size:19px;">Case ${{c.case_num}} / ${{CASES.length}} &nbsp;<span class="badge-info">${{c.qid}}</span></h2>
      <span style="font-size:13px;color:#475569;">Formula: <b>${{c.formula}}</b> · MW: <b>${{c.mw}}</b> · Stereocenters: <b>${{c.chiral}}</b> · Rings: <b>${{c.rings}}</b> · BertzCT: <b>${{c.bertz}}</b></span>
    </div>
    <div class="target-box">
      <img src="${{tgtSrc}}" onclick="zoomImg(this.src)" title="点击放大查看目标分子" />
    </div>
    <div class="routes-grid">
      <div class="route-col">
        <img src="${{aSrc}}" onclick="zoomImg(this.src)" title="点击放大查看 Route A" />
        <div class="zoom-hint">点击图片可放大检查手性中心与官能团</div>
        ${{renderSideControls(c.qid, "A", ans)}}
      </div>
      <div class="route-col">
        <img src="${{bSrc}}" onclick="zoomImg(this.src)" title="点击放大查看 Route B" />
        <div class="zoom-hint">点击图片可放大检查手性中心与官能团</div>
        ${{renderSideControls(c.qid, "B", ans)}}
      </div>
    </div>
    <div class="q-block" style="margin-top:20px;background:#F8FAFC;padding:16px;border-radius:8px;border:1px solid #CBD5E1;">
      <div class="q-title">综合优先推荐：如果必须在实验室合成该目标分子，您优先选择哪条路线？(Overall Preference) *</div>
      <div class="pref-bar">${{prefHtml}}</div>
      <input class="note-input" placeholder="可选简评（例如：Route A 第2步化学选择性更好 / Route B 某步会消旋或副反应严重）" value="${{(ans.note||'').replace(/"/g,'&quot;')}}" oninput="setNote('${{c.qid}}', this.value)" />
    </div>
    <div class="pager">
      <button class="btn btn-outline" onclick="goTo(curIdx-1)" ${{curIdx===0?'disabled':''}}>← 上一题 (Prev)</button>
      <span style="font-size:13px;color:#64748B;">第 ${{curIdx+1}} / ${{CASES.length}} 题</span>
      ${{curIdx < CASES.length - 1
        ? `<button class="btn btn-primary" onclick="goTo(curIdx+1)">下一题 (Next) →</button>`
        : `<button class="btn btn-success" onclick="exportJSON()">全部完成 · 导出评审结果 JSON</button>`}}
    </div>
  `;
  renderPills();
}}

function exportJSON() {{
  const payload = {{
    survey_version: "tier3_fda_ultrahard_30_v1",
    exported_at: new Date().toISOString(),
    rater: state.meta,
    n_completed: CASES.filter(c => isDone(c.qid)).length,
    n_total: CASES.length,
    responses: state.answers
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  const safeName = (state.meta.name || "expert").replace(/[^a-zA-Z0-9_\u4e00-\u9fa5]/g, "_");
  a.href = URL.createObjectURL(blob);
  a.download = `retrosynth_blind_eval_${{safeName}}.json`;
  a.click();
}}

function exportCSV() {{
  const rows = [["qid","rater","exec_A","exec_B","flaws_A","flaws_B","pref","note"]];
  CASES.forEach(c => {{
    const a = getAns(c.qid);
    rows.push([
      c.qid, state.meta.name || "", a.exec_A ?? "", a.exec_B ?? "",
      (a.flaws_A||[]).join(";"), (a.flaws_B||[]).join(";"), a.pref ?? "",
      (a.note||"").replace(/"/g,'""')
    ]);
  }});
  const csv = rows.map(r => r.map(x => `"${{x}}"`).join(",")).join("\\n");
  const blob = new Blob(["\\uFEFF" + csv], {{type: "text/csv;charset=utf-8"}});
  const a = document.createElement("a");
  const safeName = (state.meta.name || "expert").replace(/[^a-zA-Z0-9_\u4e00-\u9fa5]/g, "_");
  a.href = URL.createObjectURL(blob);
  a.download = `retrosynth_blind_eval_${{safeName}}.csv`;
  a.click();
}}

// Initialize metadata inputs
document.getElementById("rater_name").value = state.meta.name || "";
document.getElementById("rater_affil").value = state.meta.affiliation || "";
document.getElementById("rater_years").value = state.meta.years || "";
document.getElementById("rater_area").value = state.meta.area || "";
updateProgress();
renderCase();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
