#!/usr/bin/env python3
"""
Upgrade Tier 3 Blinded Expert Survey to:
  1. 100% INFINITE-RESOLUTION VECTOR SVG molecules (rdMolDraw2D.MolDraw2DSVG + rdCoordGen,
     crisp monochrome ACS-1996 bonds, zero pixelation at any zoom level!)
  2. Rich BILINGUAL (中文 + English) Route Strategy Overview (convergent vs linear topology,
     starting building blocks, PG count, key bond-forming steps) — strictly objective & blinded.
  3. Rich BILINGUAL (中文 + English) Per-Step Chemical Explanation (reaction class + concise
     chemical purpose + heavy-atom stoichiometry) on every single step.
  4. Per-case lazy-loaded JSON (`data/Q01.json` .. `data/Q30.json`) so page opens in <0.2s
     and deploys cleanly to Cloudflare Pages (`https://mechet.pages.dev`) with `/api/submit` intact.
"""

import json
import os
import re
from collections import defaultdict, deque

from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

try:
    from rdkit.Chem import rdCoordGen
    HAS_COORDGEN = True
except ImportError:
    HAS_COORDGEN = False

RDLogger.DisableLog("rdApp.*")

CACHE_PATH = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig4_grand_campaign_20261214/fda2329_top4_routes_cache_20261214.json"
BASE = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/tier3_expert_blind_survey_20261217"
WEB_DIR = os.path.join(BASE, "web_survey_svg")
DATA_DIR = os.path.join(WEB_DIR, "data")

FG_SMARTS = [
    ("羟基/酚羟基 (Alcohol/Phenol -OH)", "[OX2H]"),
    ("羧酸 (Carboxylic Acid -COOH)", "C(=O)[OX2H1]"),
    ("酯/内酯 (Ester/Lactone)", "[#6][CX3](=O)[OX2H0][#6]"),
    ("酰胺/内酰胺 (Amide/Lactam)", "[NX3][CX3](=[OX1])[#6]"),
    ("酮羰基 (Ketone)", "[#6][CX3](=O)[#6]"),
    ("醛基 (Aldehyde)", "[CX3H1](=O)[#6]"),
    ("伯/仲胺 (1°/2° Amine)", "[NX3;H2,H1;!$(NC=O)]"),
    ("叔胺 (Tertiary Amine)", "[NX3;H0;!$(NC=O);!$(N=O);!$([n])]"),
    ("芳基卤化物 (Aryl Halide)", "[c][Cl,Br,I]"),
    ("烷基卤化物 (Alkyl Halide)", "[CX4][Cl,Br,I]"),
    ("磺酰胺/磺酸酯 (Sulfonamide/Sulfonate)", "[SX4](=O)(=O)[N,O]"),
    ("硼酸酯/硼酸 (Boronate)", "[BX3]([O])[O]"),
    ("硅醚保护基 (Silyl Ether PG)", "[Si]([C])([C])[O]"),
    ("Boc/氨基甲酸酯 (Boc/Carbamate)", "[NX3][CX3](=O)[OX2][#6]"),
    ("咪唑/苯并咪唑 (Imidazole/Benzimidazole)", "c1nc[nH]c1"),
    ("烯烃/多烯 (Alkene/Polyene)", "[CX3]=[CX3]"),
    ("含氟基团 (Fluorinated Motif)", "[F]"),
    ("硝基 (Nitro)", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("氰基 (Nitrile)", "[CX2]#[NX1]"),
]
FG_PATS = [(name, Chem.MolFromSmarts(sma)) for name, sma in FG_SMARTS]


def detect_fgs(smi):
    m = Chem.MolFromSmiles(smi)
    if not m:
        return []
    return [name for name, pat in FG_PATS if pat and m.HasSubstructMatch(pat)]


def has_fg(fg_set, key_sub):
    return any(key_sub in x for x in fg_set)


def describe_step_bilingual(reactants, prod, is_target=False):
    """Strictly objective, bilingual (ZH + EN) chemical explanation for a reaction step."""
    r_mols = [Chem.MolFromSmiles(s) for s in reactants if Chem.MolFromSmiles(s)]
    p_mol = Chem.MolFromSmiles(prod)
    if not r_mols or not p_mol:
        return {
            "title_zh": "多步化学转化",
            "title_en": "Chemical Transformation",
            "desc_zh": "多组分底物转化为目标中间体。",
            "desc_en": "Transforms reactants into the next synthetic intermediate.",
            "is_pg": False,
        }

    r_fgs = set()
    for s in reactants:
        r_fgs.update(detect_fgs(s))
    p_fgs = set(detect_fgs(prod))
    r_all = ".".join(reactants)
    r_rings = sum(m.GetRingInfo().NumRings() for m in r_mols)
    p_rings = p_mol.GetRingInfo().NumRings()
    r_heavy = sum(m.GetNumHeavyAtoms() for m in r_mols)
    p_heavy = p_mol.GetNumHeavyAtoms()

    is_pg = False
    if len(reactants) == 1:
        if has_fg(r_fgs, "Boc") and not has_fg(p_fgs, "Boc"):
            t_zh, t_en = "Boc 保护基脱除", "Boc Deprotection"
            d_zh = "脱除胺基上的 Boc 氨基甲酸酯保护基，释放游离胺供后续偶联或成环。"
            d_en = "Cleaves the N-Boc carbamate protecting group to unveil the free amine."
            is_pg = True
        elif has_fg(r_fgs, "Silyl") and not has_fg(p_fgs, "Silyl"):
            t_zh, t_en = "硅醚保护基脱除 (TBS/TMS)", "Silyl Ether Deprotection"
            d_zh = "脱除羟基上的硅醚保护基，释放游离羟基。"
            d_en = "Removes the silyl protecting group to reveal the free hydroxyl group."
            is_pg = True
        elif has_fg(r_fgs, "Ester") and not has_fg(p_fgs, "Ester") and has_fg(p_fgs, "Alcohol"):
            t_zh, t_en = "酯水解 / O-脱酰基", "Ester Hydrolysis / O-Deacylation"
            d_zh = "水解断裂酯键或脱除酰基保护基，暴露游离醇/酚羟基或羧基。"
            d_en = "Hydrolyzes an ester or cleaves an acyl protecting group to expose the free OH/COOH."
            is_pg = True
        elif has_fg(r_fgs, "Ester") and has_fg(p_fgs, "Carboxylic Acid") and not has_fg(r_fgs, "Carboxylic Acid"):
            t_zh, t_en = "酯水解制羧酸", "Ester Hydrolysis to Carboxylic Acid"
            d_zh = "将酯基水解转化为游离羧酸，用于后续酰胺化或缩合。"
            d_en = "Hydrolyzes an ester to the corresponding carboxylic acid."
        elif p_rings > r_rings:
            t_zh, t_en = "分子内关环反应", "Intramolecular Cyclization"
            d_zh = f"通过分子内成键构建新环系（环数 {r_rings} → {p_rings}）。"
            d_en = f"Constructs a new ring via intramolecular bond formation (rings {r_rings} → {p_rings})."
        elif has_fg(r_fgs, "Nitro") and has_fg(p_fgs, "Amine") and not has_fg(p_fgs, "Nitro"):
            t_zh, t_en = "硝基还原制胺", "Nitro Reduction to Amine"
            d_zh = "将硝基还原为伯胺，构建后续偶联所需的亲核氮中心。"
            d_en = "Reduces the nitro group to a primary amine nucleophile."
        elif p_heavy < r_heavy:
            t_zh, t_en = "脱保护 / 基团断裂", "Deprotection / Fragment Cleavage"
            d_zh = f"脱除保护基或断裂冗余片段（重原子数 {r_heavy} → {p_heavy}）。"
            d_en = f"Removes a protecting group or cleaves a leaving moiety (heavy atoms {r_heavy} → {p_heavy})."
            is_pg = True
        elif p_heavy == r_heavy:
            t_zh, t_en = "官能团互变 / 氧化还原或异构化", "Functional-Group Interconversion / Redox"
            d_zh = "在不改变重原子骨架的前提下进行官能团氧化还原、重排或立体构型调整。"
            d_en = "Performs redox, functional-group interconversion, or stereochemical adjustment."
        else:
            t_zh, t_en = "单分子修饰/衍生化", "Unimolecular Elaboration"
            d_zh = f"对单一中间体进行官能团修饰（重原子数 {r_heavy} → {p_heavy}）。"
            d_en = f"Elaborates a single intermediate (heavy atoms {r_heavy} → {p_heavy})."
    else:
        if has_fg(r_fgs, "Boronate") and has_fg(r_fgs, "Aryl Halide") and not has_fg(p_fgs, "Boronate"):
            t_zh, t_en = "Suzuki–Miyaura 交叉偶联", "Suzuki–Miyaura Cross-Coupling"
            d_zh = "芳基硼酸酯与芳基卤化物发生钯催化偶联，汇聚构建联芳基 C(sp²)–C(sp²) 骨架。"
            d_en = "Couples an aryl boronate with an aryl halide to forge a C(sp²)–C(sp²) biaryl bond."
        elif (has_fg(r_fgs, "Carboxylic Acid") or "CC(=O)OC(C)=O" in r_all) and has_fg(r_fgs, "1°/2° Amine") and has_fg(p_fgs, "Amide"):
            t_zh, t_en = "酰胺缩合 / N-酰化", "Amide Coupling / N-Acylation"
            d_zh = "胺片段与羧酸/酸酐缩合形成酰胺键，拼接核心结构单元。"
            d_en = "Joins an amine and a carboxylic acid/anhydride to form an amide linkage."
        elif has_fg(p_fgs, "Sulfonamide/Sulfonate") and not has_fg(r_fgs, "Sulfonamide/Sulfonate"):
            t_zh, t_en = "磺酰化活化 / 磺酸酯或磺酰胺构建", "Sulfonylation / Triflate Activation"
            d_zh = "引入磺酰基/三氟甲磺酸酯（-OTf），用于活化羟基为离去基或构建磺酰胺药效团。"
            d_en = "Installs a sulfonate/triflate leaving group or constructs a sulfonamide motif."
        elif has_fg(r_fgs, "Silyl") and has_fg(r_fgs, "Alcohol") and has_fg(p_fgs, "Silyl"):
            t_zh, t_en = "O-烷基化 / 硅醚保护片段偶联", "O-Alkylation / Silyl-Protected Fragment Coupling"
            d_zh = "羟基与含硅醚保护基的活化片段发生亲核取代偶联，引入侧链。"
            d_en = "Couples a hydroxyl nucleophile with an activated silyl-protected fragment."
        elif has_fg(p_fgs, "Imidazole") and not has_fg(r_fgs, "Imidazole"):
            t_zh, t_en = "咪唑 / 苯并咪唑杂环缩合", "Imidazole / Benzimidazole Ring Formation"
            d_zh = f"多组分环合构建芳香含氮杂环（环数 {r_rings} → {p_rings}）。"
            d_en = f"Condenses precursors to construct an imidazole or benzimidazole heterocycle (rings {r_rings} → {p_rings})."
        elif has_fg(p_fgs, "Amide") and not has_fg(r_fgs, "Amide"):
            t_zh, t_en = "酰化 / 酰胺键构建", "Acylation / Amide Bond Formation"
            d_zh = "通过酰化反应构建酰胺键连接两个片段。"
            d_en = "Forms an amide linkage connecting two building blocks."
        elif has_fg(p_fgs, "Ester") and not has_fg(r_fgs, "Ester"):
            t_zh, t_en = "酯化 / O-酰化", "Esterification / O-Acylation"
            d_zh = "通过酯化或 O-酰化将羧酸/酸酐与羟基连接（或引入酰基保护）。"
            d_en = "Forms an ester bond via O-acylation of a hydroxyl group."
        elif p_rings > r_rings:
            t_zh, t_en = "成环缩合反应", "Ring-Forming Condensation"
            d_zh = f"两个片段发生分子间环合，构建核心环系（环数 {r_rings} → {p_rings}）。"
            d_en = f"Constructs a new ring system via intermolecular cyclocondensation (rings {r_rings} → {p_rings})."
        elif has_fg(r_fgs, "Alkyl Halide") and (has_fg(p_fgs, "Amine") or has_fg(p_fgs, "Tertiary Amine")):
            t_zh, t_en = "亲核胺化 / N-烷基化", "Nucleophilic Amination / N-Alkylation"
            d_zh = "以卤代烷为亲电试剂与胺/氨发生亲核取代，构建 C–N 键。"
            d_en = "Forms a C–N bond via nucleophilic displacement of an alkyl halide."
        elif has_fg(r_fgs, "Aryl Halide") and not has_fg(p_fgs, "Aryl Halide"):
            t_zh, t_en = "芳基卤化物偶联 / 芳香亲核取代", "Aryl Cross-Coupling / SNAr"
            d_zh = "活化芳基卤键并与配对片段偶联，构建芳基 C–C 或 C–杂原子键。"
            d_en = "Replaces an aryl halide via cross-coupling or nucleophilic aromatic substitution."
        elif "CC(=O)OC(C)=O" in r_all:
            t_zh, t_en = "乙酰化保护 / 酰化修饰", "Acetylation / Acyl Protection"
            d_zh = "使用乙酸酐对羟基或胺基进行乙酰化修饰或保护。"
            d_en = "Acetylates a nucleophilic hydroxyl or amine using acetic anhydride."
            is_pg = True
        else:
            t_zh, t_en = f"{len(reactants)} 组分片段偶联/官能团转化", f"{len(reactants)}-Component Fragment Coupling"
            d_zh = f"将 {len(reactants)} 个底物片段偶联构建下游中间体（重原子数 {r_heavy} → {p_heavy}）。"
            d_en = f"Couples {len(reactants)} precursors into the downstream intermediate (heavy atoms {r_heavy} → {p_heavy})."

    if is_target:
        d_zh += " 本步直接得到最终目标药物分子。"
        d_en += " Directly yields the final target drug."

    return {
        "title_zh": t_zh,
        "title_en": t_en,
        "desc_zh": d_zh,
        "desc_en": d_en,
        "stoich": f"{len(reactants)} → 1 | 重原子 Heavy atoms: {r_heavy} → {p_heavy}",
        "is_pg": is_pg,
    }


def summarize_route_bilingual(steps, step_infos):
    """Strictly objective, bilingual (ZH + EN) high-level strategy overview of a route."""
    n = len(steps)
    prods = {st["products"][0] for st in steps}
    leaves = set()
    convergent_steps = 0
    for st in steps:
        n_int_inputs = sum(1 for r in st["reactants"] if r in prods)
        if n_int_inputs >= 2:
            convergent_steps += 1
        for r in st["reactants"]:
            if r not in prods:
                leaves.add(r)

    pg_count = sum(1 for info in step_infos if info["is_pg"])
    is_conv = convergent_steps > 0
    topo_zh = "汇聚式合成 (Convergent)" if is_conv else "线性合成 (Linear)"
    topo_en = "convergent" if is_conv else "linear"

    key_zh = []
    key_en = []
    for info in step_infos:
        if not info["is_pg"] and info["title_zh"] not in key_zh:
            key_zh.append(info["title_zh"])
            key_en.append(info["title_en"])
    key_zh_str = "、".join(key_zh[:3]) if key_zh else "多步骨架修饰"
    key_en_str = ", ".join(key_en[:3]) if key_en else "stepwise scaffold elaboration"

    zh = (
        f"本路线共 {n} 步，采用{topo_zh}策略，由 {len(leaves)} 种起始原料出发"
        + (f"（含 {pg_count} 步保护/脱保护操作）" if pg_count > 0 else "（无显式保护基操作）")
        + f"。整体思路以 {key_zh_str} 为核心逐步拼装目标骨架。"
    )
    en = (
        f"{n}-step {topo_en} strategy starting from {len(leaves)} building blocks"
        + (f" ({pg_count} protecting-group step{'s' if pg_count>1 else ''})" if pg_count > 0 else " (protecting-group-free)")
        + f"; key transformations: {key_en_str}."
    )
    return {"zh": zh, "en": en, "n_steps": n, "n_leaves": len(leaves), "pg_steps": pg_count, "convergent": is_conv}


def canon_smi(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m, isomericSmiles=True) if m else None


def canon_rxn(r):
    lhs, rhs = r.split(">>", 1)
    ls = [canon_smi(x) for x in lhs.split(".") if x.strip()]
    rs = [canon_smi(x) for x in rhs.split(".") if x.strip()]
    return ".".join(sorted(ls)) + ">>" + ".".join(sorted(rs))


def order_forward_steps(rxn_list, target_smi):
    parsed = []
    for r in rxn_list:
        cr = canon_rxn(r)
        lhs, rhs = cr.split(">>")
        parsed.append({"reactants": [x for x in lhs.split(".") if x], "products": [x for x in rhs.split(".") if x]})
    prod_to_step = {p: i for i, st in enumerate(parsed) for p in st["products"]}
    indeg = [0] * len(parsed)
    adj = defaultdict(list)
    for i, st in enumerate(parsed):
        for d in {prod_to_step[r] for r in st["reactants"] if r in prod_to_step and prod_to_step[r] != i}:
            adj[d].append(i)
            indeg[i] += 1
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
        order = list(range(len(parsed) - 1, -1, -1))
    ordered = [parsed[i] for i in order]
    tgt_idx = [i for i, st in enumerate(ordered) if target_smi in st["products"]]
    if tgt_idx and tgt_idx[-1] != len(ordered) - 1:
        ordered.append(ordered.pop(tgt_idx[-1]))
    return ordered


def mol_to_clean_svg(smiles, w=420, h=240):
    """Render a single molecule as pure infinite-resolution monochrome ACS-1996 SVG."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"></svg>'
    mol = Chem.Mol(mol)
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
    opts.padding = 0.05
    opts.clearBackground = False
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    except Exception:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Strip xml header & make responsive via viewBox
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"width='[^']*'\s*height='[^']*'", f"width='100%' height='100%'", svg, count=1)
    svg = re.sub(r'<rect[^>]*style=[\'"]opacity:1\.0;fill:#FFFFFF[^>]*/>', "", svg)
    return svg.strip()


def build_index_html():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>复杂药物多步逆合成路线双盲专家评审 | Blinded Retrosynthesis Evaluation</title>
<style>
  :root {
    --bg:#F8FAFC; --card:#FFFFFF; --border:#CBD5E1; --text:#0F172A; --muted:#475569;
    --blue:#1D4ED8; --blue-bg:#EFF6FF; --slate:#334155; --green:#15803D; --red:#B91C1C;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }
  .topbar {
    position:sticky; top:0; z-index:50; background:#0F172A; color:#FFF;
    padding:12px 20px; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;
    box-shadow:0 2px 10px rgba(0,0,0,0.18);
  }
  .topbar h1 { margin:0; font-size:15.5px; font-weight:700; }
  .bar-right { display:flex; align-items:center; gap:10px; flex-wrap:wrap; font-size:13px; }
  .pbar { width:140px; height:8px; background:#334155; border-radius:99px; overflow:hidden; }
  .pfill { height:100%; background:#38BDF8; width:0%; transition:width 0.25s; }
  .btn { border:none; border-radius:6px; padding:8px 13px; font-size:13px; font-weight:600; cursor:pointer; }
  .btn:hover { opacity:0.9; }
  .btn-blue { background:#2563EB; color:#FFF; }
  .btn-green { background:#16A34A; color:#FFF; }
  .btn-dark { background:#334155; color:#FFF; }
  .btn-outline { background:#FFF; color:#1E293B; border:1px solid #CBD5E1; }
  .wrap { max-width:1360px; margin:18px auto; padding:0 16px 80px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px 22px; margin-bottom:18px; box-shadow:0 1px 3px rgba(15,23,42,0.05); }
  .meta-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-top:12px; }
  label.fld { display:flex; flex-direction:column; font-size:13px; font-weight:600; color:#334155; gap:4px; }
  label.fld input, label.fld select { padding:8px 10px; border:1px solid #CBD5E1; border-radius:6px; font-size:14px; }
  .pills { display:flex; flex-wrap:wrap; gap:6px; }
  .pill { width:34px; height:30px; border-radius:6px; border:1px solid #CBD5E1; background:#FFF; font-size:12px; font-weight:600; cursor:pointer; color:#334155; }
  .pill.active { border:2px solid var(--blue); background:#EFF6FF; color:var(--blue); }
  .pill.done { background:#DCFCE7; border-color:#16A34A; color:#15803D; }
  .pill.done.active { border:2px solid var(--blue); }

  /* Target panel */
  .tgt-row { display:grid; grid-template-columns:1.15fr 1fr; gap:18px; align-items:center; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:10px; padding:14px 18px; margin-bottom:18px; }
  @media (max-width:860px) { .tgt-row { grid-template-columns:1fr; } }
  .svg-target { width:100%; height:290px; background:#FFF; border:1px solid #E2E8F0; border-radius:8px; padding:8px; cursor:zoom-in; display:flex; align-items:center; justify-content:center; }
  .fg-tags { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .fg-tag { background:#EFF6FF; color:#1E40AF; border:1px solid #BFDBFE; border-radius:99px; padding:2px 9px; font-size:12px; font-weight:600; }

  /* Routes container */
  .routes-wrap.stack { display:grid; grid-template-columns:1fr; gap:20px; }
  .routes-wrap.side { display:grid; grid-template-columns:1fr 1fr; gap:18px; align-items:start; }
  @media (max-width:1050px) { .routes-wrap.side { grid-template-columns:1fr; } }

  .route-panel { border:1.5px solid #CBD5E1; border-radius:10px; overflow:hidden; background:#FFF; }
  .route-hdr { padding:12px 16px; color:#FFF; font-weight:700; font-size:16px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; }
  .route-hdr.A { background:#1D4ED8; }
  .route-hdr.B { background:#334155; }
  .strategy-box { padding:12px 16px; background:#F8FAFC; border-bottom:1px solid #CBD5E1; font-size:13.5px; }
  .strategy-zh { color:#0F172A; font-weight:600; margin-bottom:3px; }
  .strategy-en { color:#475569; font-size:12.5px; font-style:italic; }

  /* Individual Step Card */
  .step-card { padding:12px 16px; border-bottom:1px solid #E2E8F0; }
  .step-card:nth-child(even) { background:#FAFBFD; }
  .step-card:last-child { border-bottom:none; }
  .step-top { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:6px; }
  .step-badge { display:inline-block; padding:2px 10px; border-radius:6px; font-size:12.5px; font-weight:700; }
  .step-badge.A { background:#DBEAFE; color:#1E40AF; border:1px solid #93C5FD; }
  .step-badge.B { background:#E2E8F0; color:#0F172A; border:1px solid #94A3B8; }
  .step-title { font-size:14px; font-weight:700; color:#0F172A; }
  .step-title span.en { font-weight:500; color:#475569; font-size:13px; margin-left:6px; }
  .step-stoich { font-size:12px; color:#64748B; background:#F1F5F9; padding:2px 8px; border-radius:4px; }
  .step-desc { font-size:12.8px; color:#334155; margin-bottom:8px; }
  .step-desc .en { color:#64748B; font-size:12px; display:block; margin-top:2px; }
  .tgt-badge { background:#DCFCE7; color:#15803D; border:1px solid #16A34A; border-radius:5px; padding:2px 8px; font-size:11.5px; font-weight:700; }

  /* Vector Reaction Row */
  .rxn-row { display:flex; align-items:center; gap:8px; width:100%; }
  .rxn-reacts { flex:1.45; display:flex; align-items:center; gap:6px; min-width:0; }
  .rxn-prod { flex:1; display:flex; align-items:center; min-width:0; }
  .mol-box { flex:1; height:190px; background:#FFF; border:1px solid #E2E8F0; border-radius:6px; padding:4px; cursor:zoom-in; display:flex; align-items:center; justify-content:center; min-width:0; transition:border-color 0.15s; }
  .mol-box:hover { border-color:#2563EB; }
  .mol-box.small { flex:0.65; }
  .rxn-plus { font-size:22px; font-weight:700; color:#334155; padding:0 2px; flex-shrink:0; }
  .rxn-arrow { flex-shrink:0; width:46px; display:flex; align-items:center; justify-content:center; }
  @media (max-width:720px) {
    .rxn-row { flex-direction:column; }
    .rxn-reacts, .rxn-prod { width:100%; }
    .rxn-arrow { transform:rotate(90deg); height:32px; }
    .mol-box { height:160px; }
  }

  /* Evaluation Form */
  .qsec { margin-top:18px; padding:16px 18px; background:#F8FAFC; border:1.5px solid #CBD5E1; border-radius:10px; }
  .qtitle { font-size:14px; font-weight:700; margin-bottom:8px; color:#0F172A; }
  .qtitle small { font-weight:400; color:#475569; margin-left:6px; }
  .matrix-row { display:grid; grid-template-columns:86px 1fr; gap:10px; align-items:center; margin-bottom:8px; }
  @media (max-width:640px) { .matrix-row { grid-template-columns:1fr; } }
  .rlabel { font-weight:700; font-size:13.5px; }
  .likert { display:grid; grid-template-columns:repeat(5,1fr); gap:6px; }
  .likert label { text-align:center; border:1px solid #CBD5E1; border-radius:6px; padding:7px 4px; cursor:pointer; font-size:12.5px; background:#FFF; }
  .likert input { display:none; }
  .likert label.sel { background:var(--blue); color:#FFF; border-color:var(--blue); font-weight:700; }
  .flaws { display:flex; flex-wrap:wrap; gap:6px; }
  .flaws label { border:1px solid #CBD5E1; border-radius:99px; padding:5px 10px; font-size:12px; cursor:pointer; background:#FFF; user-select:none; }
  .flaws input { margin-right:4px; }
  .flaws label.chk { background:#FEE2E2; border-color:#DC2626; color:#991B1B; font-weight:600; }
  .flaws label.chk.nonef { background:#DCFCE7; border-color:#16A34A; color:#166534; }
  .pref { display:grid; grid-template-columns:repeat(5,1fr); gap:8px; }
  @media (max-width:720px) { .pref { grid-template-columns:1fr; } }
  .pref label { text-align:center; border:1.5px solid #CBD5E1; border-radius:8px; padding:9px 6px; cursor:pointer; font-size:13px; font-weight:600; background:#FFF; }
  .pref input { display:none; }
  .pref label.sel { background:#0F172A; color:#FFF; border-color:#0F172A; }
  .note { width:100%; padding:8px 10px; border:1px solid #CBD5E1; border-radius:6px; font-size:13px; margin-top:10px; }
  .pager { display:flex; justify-content:space-between; align-items:center; margin-top:18px; flex-wrap:wrap; gap:10px; }

  /* Vector Lightbox (infinite crisp zoom!) */
  .lightbox { display:none; position:fixed; inset:0; z-index:999; background:rgba(15,23,42,0.9); align-items:center; justify-content:center; padding:24px; cursor:zoom-out; }
  .lightbox.open { display:flex; }
  .lightbox-inner { width:min(92vw, 1000px); height:min(86vh, 720px); background:#FFF; border-radius:12px; padding:24px; display:flex; flex-direction:column; align-items:center; justify-content:center; }
  .lightbox-inner svg { width:100% !important; height:100% !important; }
  .modal { display:none; position:fixed; inset:0; z-index:1000; background:rgba(15,23,42,0.7); align-items:center; justify-content:center; padding:16px; }
  .modal.open { display:flex; }
  .modal-box { background:#FFF; border-radius:12px; padding:24px; max-width:540px; width:100%; box-shadow:0 12px 32px rgba(0,0,0,0.25); }
  .badge { display:inline-block; background:#EFF6FF; color:#1E40AF; padding:2px 8px; border-radius:4px; font-size:12px; font-weight:600; }
</style>
</head>
<body>

<div class="topbar">
  <h1>复杂药物多步逆合成路线双盲专家评审 | Blinded Retrosynthesis Expert Evaluation</h1>
  <div class="bar-right">
    <span id="progText">已完成 0 / 30</span>
    <div class="pbar"><div class="pfill" id="progFill"></div></div>
    <button class="btn btn-dark" id="layoutBtn" onclick="toggleLayout()">切换：左右并排对照</button>
    <button class="btn btn-green" onclick="openSubmitModal()">提交答卷 / Submit</button>
  </div>
</div>

<div class="wrap">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong style="font-size:15.5px;">评审说明 / Evaluation Guide</strong>
      <span class="badge">纯矢量 SVG 无限高清 · 中英双语路线思路与分步注释 · 点击任意分子可全屏放大</span>
    </div>
    <p style="margin:8px 0 4px;font-size:13.5px;color:#334155;">
      本双盲问卷精选 <b>30 个高复杂度 FDA 批准药物</b>（高 BertzCT、多环、多手性中心）。每题给出两条匿名多步路线（<b>Route A</b> 与 <b>Route B</b>，顺序已随机打乱，按正向合成顺序 <b>Step 1 → Target</b> 排列），并附<b>整体合成思路</b>与<b>每步转化中英双语说明</b>。
      评分锚点：<b>1 分</b>=存在致命机理/选择性缺陷不可行；<b>3 分</b>=一般需较大改动；<b>5 分</b>=可直接进实验室尝试。全程约 15 分钟，进度自动保存。
    </p>
    <p style="margin:0 0 8px;font-size:12.5px;color:#64748B;">
      <i>Each of the 30 anonymized FDA drugs is paired with two blinded forward-ordered multi-step routes (Route A vs. Route B, randomized). All structures are rendered as lossless vector SVGs (click any molecule to zoom). Rate lab executability (1–5), flag fatal mechanistic/selectivity flaws, and choose your overall preferred route.</i>
    </p>
    <div class="meta-grid">
      <label class="fld">专家姓名或代号 / Name or ID（可匿名）<input id="m_name" placeholder="例如：张教授 / Prof. Zhang" oninput="saveMeta()" /></label>
      <label class="fld">单位与职称 / Affiliation & Title<input id="m_affil" placeholder="例如：XX大学 化学系 教授" oninput="saveMeta()" /></label>
      <label class="fld">有机合成研究年限 / Experience
        <select id="m_years" onchange="saveMeta()">
          <option value="">请选择 / Select</option>
          <option value="3-5">3–5 年（PhD / Postdoc）</option>
          <option value="5-10">5–10 年（PI / Senior Chemist）</option>
          <option value="10+">10 年以上（Professor / Principal Scientist）</option>
        </select>
      </label>
      <label class="fld">主要研究方向 / Specialty<input id="m_area" placeholder="例如：全合成 / 药物化学 / 方法学" oninput="saveMeta()" /></label>
    </div>
  </div>

  <div class="card" style="padding:12px 16px;">
    <div style="font-size:12.5px;color:#475569;margin-bottom:8px;">题目快速导航 / Question Navigator（绿色 = 已完成 / Done）：</div>
    <div class="pills" id="navPills"></div>
  </div>

  <div class="card" id="caseCard">正在加载矢量分子数据... / Loading vector structures...</div>
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <div class="lightbox-inner" id="lightboxInner"></div>
</div>

<div class="modal" id="submitModal">
  <div class="modal-box">
    <h3 style="margin:0 0 10px;">提交双盲评审结果 / Submit Evaluation</h3>
    <p id="submitStatus" style="font-size:14px;color:#334155;margin:0 0 16px;"></p>
    <div style="display:flex;flex-wrap:wrap;gap:10px;justify-content:flex-end;">
      <button class="btn btn-blue" id="cloudSubmitBtn" onclick="submitToCloud()">一键云端提交 / Submit Online</button>
      <button class="btn btn-green" onclick="exportJSON()">下载备份 (.json)</button>
      <button class="btn btn-outline" onclick="copyJSON()">复制文本</button>
      <button class="btn btn-outline" onclick="document.getElementById('submitModal').classList.remove('open')">关闭</button>
    </div>
  </div>
</div>

<script>
const CLOUD_ENDPOINT = "/api/submit";
const STORAGE_KEY = "retrosynth_nmi_tier3_web_v2";
const FLAWS = [
  {id:"none", label:"无明显缺陷 (None)"},
  {id:"chemo", label:"化学选择性/官能团冲突 (Chemoselectivity)"},
  {id:"regio", label:"区域选择性错误 (Regioselectivity)"},
  {id:"stereo", label:"立体化学失控/消旋 (Stereochemistry)"},
  {id:"mech", label:"电子流/机理不通 (Invalid Mechanism)"},
  {id:"pg_redox", label:"保护基/氧化还原冗余 (PG/Redox)"}
];
const PREFS = [
  {val:"strong_A", label:"强烈推荐 Route A (Strong A)"},
  {val:"lean_A", label:"倾向 Route A (Lean A)"},
  {val:"tie", label:"两者相当 (Tie)"},
  {val:"lean_B", label:"倾向 Route B (Lean B)"},
  {val:"strong_B", label:"强烈推荐 Route B (Strong B)"}
];

let INDEX = [];
const CASE_CACHE = {};
let curIdx = 0;
let layoutMode = "stack";
let state = loadState();

function loadState() {
  try { const r = localStorage.getItem(STORAGE_KEY); if (r) return JSON.parse(r); } catch(e) {}
  return { meta:{}, answers:{} };
}
function persist() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch(e) {}
  updateProgress();
}
function saveMeta() {
  state.meta = {
    name: document.getElementById("m_name").value.trim(),
    affiliation: document.getElementById("m_affil").value.trim(),
    years: document.getElementById("m_years").value,
    area: document.getElementById("m_area").value.trim()
  };
  persist();
}
function getAns(qid) {
  if (!state.answers[qid]) state.answers[qid] = {exec_A:null, exec_B:null, flaws_A:[], flaws_B:[], pref:null, note:""};
  return state.answers[qid];
}
function isDone(qid) {
  const a = state.answers[qid];
  return a && a.exec_A !== null && a.exec_B !== null && a.pref !== null;
}
function updateProgress() {
  const done = INDEX.filter(c => isDone(c.qid)).length;
  document.getElementById("progText").textContent = `已完成 ${done} / ${INDEX.length}`;
  document.getElementById("progFill").style.width = INDEX.length ? `${(done/INDEX.length)*100}%` : "0%";
  document.getElementById("navPills").innerHTML = INDEX.map((c,i) => {
    const cls = ["pill", i===curIdx?"active":"", isDone(c.qid)?"done":""].join(" ");
    return `<button class="${cls}" onclick="goTo(${i})">${c.case_num}</button>`;
  }).join("");
}
function toggleLayout() {
  layoutMode = (layoutMode === "stack") ? "side" : "stack";
  document.getElementById("layoutBtn").textContent = (layoutMode === "stack") ? "切换：左右并排对照" : "切换：上下满宽大图";
  renderCurrent();
}
function zoomSvg(el) {
  document.getElementById("lightboxInner").innerHTML = el.innerHTML;
  document.getElementById("lightbox").classList.add("open");
}
function setExec(qid, side, v) { getAns(qid)["exec_"+side] = v; persist(); renderCurrent(); }
function toggleFlaw(qid, side, fid) {
  const k = "flaws_"+side, arr = getAns(qid)[k];
  if (fid === "none") getAns(qid)[k] = arr.includes("none") ? [] : ["none"];
  else {
    const f = arr.filter(x => x !== "none");
    getAns(qid)[k] = f.includes(fid) ? f.filter(x => x !== fid) : [...f, fid];
  }
  persist(); renderCurrent();
}
function setPref(qid, v) { getAns(qid).pref = v; persist(); renderCurrent(); }
function setNote(qid, v) { getAns(qid).note = v; persist(); }

async function goTo(i) {
  curIdx = Math.max(0, Math.min(INDEX.length - 1, i));
  await renderCurrent();
  window.scrollTo({top:150, behavior:"smooth"});
}

async function fetchCase(qid) {
  if (!CASE_CACHE[qid]) {
    const r = await fetch(`data/${qid}.json`);
    CASE_CACHE[qid] = await r.json();
  }
  return CASE_CACHE[qid];
}

function renderRouteHTML(side, routeObj) {
  const arrowSvg = `<svg width="42" height="20" viewBox="0 0 42 20"><line x1="2" y1="10" x2="32" y2="10" stroke="#0F172A" stroke-width="2.6"/><polygon points="40,10 29,4 29,16" fill="#0F172A"/></svg>`;
  const stepsHtml = routeObj.steps.map((st, idx) => {
    const reactsHtml = st.reactant_svgs.map((svg, j) => {
      const smallCls = (st.reactant_svgs.length >= 2 && j > 0) ? "small" : "";
      const plus = (j < st.reactant_svgs.length - 1) ? `<span class="rxn-plus">+</span>` : "";
      return `<div class="mol-box ${smallCls}" onclick="zoomSvg(this)" title="点击全屏高清放大 / Click to zoom">${svg}</div>${plus}`;
    }).join("");
    const tgtTag = st.is_target ? `<span class="tgt-badge">TARGET 目标产物</span>` : "";
    return `
      <div class="step-card">
        <div class="step-top">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="step-badge ${side}">Step ${idx+1}</span>
            <span class="step-title">${st.info.title_zh}<span class="en">${st.info.title_en}</span></span>
            ${tgtTag}
          </div>
          <span class="step-stoich">${st.info.stoich}</span>
        </div>
        <div class="step-desc">
          ${st.info.desc_zh}
          <span class="en">${st.info.desc_en}</span>
        </div>
        <div class="rxn-row">
          <div class="rxn-reacts">${reactsHtml}</div>
          <div class="rxn-arrow">${arrowSvg}</div>
          <div class="rxn-prod"><div class="mol-box" onclick="zoomSvg(this)" title="点击全屏高清放大 / Click to zoom">${st.product_svg}</div></div>
        </div>
      </div>`;
  }).join("");

  return `
    <div class="route-panel">
      <div class="route-hdr ${side}">
        <span>Route ${side}（共 ${routeObj.summary.n_steps} 步，正向合成顺序 / ${routeObj.summary.n_steps} steps, forward order）</span>
        <span style="font-size:12.5px;opacity:0.92;">${routeObj.summary.convergent ? "汇聚式 Convergent" : "线性 Linear"} · ${routeObj.summary.n_leaves} 起始原料</span>
      </div>
      <div class="strategy-box">
        <div class="strategy-zh">整体合成思路：${routeObj.summary.zh}</div>
        <div class="strategy-en">Route Strategy: ${routeObj.summary.en}</div>
      </div>
      ${stepsHtml}
    </div>`;
}

async function renderCurrent() {
  if (!INDEX.length) return;
  const meta = INDEX[curIdx];
  const card = document.getElementById("caseCard");
  if (!CASE_CACHE[meta.qid]) card.innerHTML = `<div style="padding:30px;text-align:center;color:#475569;">正在加载 Case ${meta.case_num} 无损矢量分子...</div>`;
  const c = await fetchCase(meta.qid);
  const ans = getAns(c.qid);
  const fgHtml = (c.fgs||[]).map(x => `<span class="fg-tag">${x}</span>`).join("");

  const likertRow = (side) => [1,2,3,4,5].map(v => {
    const t = {1:"1 不可行",2:"2 风险高",3:"3 一般",4:"4 较可行",5:"5 可直接做"}[v];
    return `<label class="${ans['exec_'+side]===v?'sel':''}" onclick="setExec('${c.qid}','${side}',${v})"><input type="radio" />${t}</label>`;
  }).join("");
  const flawRow = (side) => FLAWS.map(f => {
    const chk = (ans['flaws_'+side]||[]).includes(f.id);
    return `<label class="${chk?'chk':''} ${f.id==='none'?'nonef':''}"><input type="checkbox" ${chk?'checked':''} onchange="toggleFlaw('${c.qid}','${side}','${f.id}')" />${f.label}</label>`;
  }).join("");
  const prefHtml = PREFS.map(p => `<label class="${ans.pref===p.val?'sel':''}" onclick="setPref('${c.qid}','${p.val}')"><input type="radio" />${p.label}</label>`).join("");

  card.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px;">
      <h2 style="margin:0;font-size:19px;">Case ${c.case_num} / ${INDEX.length} &nbsp;<span class="badge">${c.qid}</span></h2>
      <span style="font-size:13px;color:#475569;">Route A: <b>${c.routeA.summary.n_steps} 步</b> &nbsp;|&nbsp; Route B: <b>${c.routeB.summary.n_steps} 步</b> &nbsp;|&nbsp; 点击任意分子矢量放大</span>
    </div>
    <div class="tgt-row">
      <div class="svg-target" onclick="zoomSvg(this)" title="点击全屏高清放大 / Click to zoom">${c.target_svg}</div>
      <div>
        <div style="font-size:15.5px;font-weight:700;margin-bottom:6px;">目标分子特征 / Target Molecular Profile</div>
        <div style="font-size:13.5px;color:#334155;">
          • 分子式 Formula：<b>${c.formula}</b> &nbsp;|&nbsp; 分子量 MW：<b>${c.mw} Da</b><br/>
          • 复杂度 BertzCT：<b>${c.bertz}</b> &nbsp;|&nbsp; 手性中心 Stereocenters：<b>${c.chiral}</b> &nbsp;|&nbsp; 环数 Rings：<b>${c.rings}</b>
        </div>
        <div style="font-size:12.5px;color:#475569;margin-top:8px;">关键官能团 / Key Functional Groups：</div>
        <div class="fg-tags">${fgHtml}</div>
      </div>
    </div>

    <div class="routes-wrap ${layoutMode}">
      ${renderRouteHTML("A", c.routeA)}
      ${renderRouteHTML("B", c.routeB)}
    </div>

    <div class="qsec">
      <div class="qtitle">1. 实验可执行性评分 * <small>Lab Executability (1 = Fatal flaw / unfeasible, 5 = Bench-ready)</small></div>
      <div class="matrix-row"><span class="rlabel" style="color:#1D4ED8;">Route A</span><div class="likert">${likertRow('A')}</div></div>
      <div class="matrix-row"><span class="rlabel" style="color:#334155;">Route B</span><div class="likert">${likertRow('B')}</div></div>

      <div class="qtitle" style="margin-top:14px;">2. 主要机理或选择性缺陷标注（可多选）<small>Fatal Mechanistic / Selectivity Flaws</small></div>
      <div class="matrix-row"><span class="rlabel" style="color:#1D4ED8;">Route A</span><div class="flaws">${flawRow('A')}</div></div>
      <div class="matrix-row"><span class="rlabel" style="color:#334155;">Route B</span><div class="flaws">${flawRow('B')}</div></div>

      <div class="qtitle" style="margin-top:14px;">3. 综合优先推荐 * <small>Overall Synthetic Preference (Which route would you execute at the bench?)</small></div>
      <div class="pref">${prefHtml}</div>
      <input class="note" placeholder="可选简评 / Optional chemist note（例如：Route A 第2步化学选择性更优 / Route B 存在多余保护基或副反应）" value="${(ans.note||'').replace(/"/g,'&quot;')}" oninput="setNote('${c.qid}',this.value)" />
    </div>

    <div class="pager">
      <button class="btn btn-outline" onclick="goTo(curIdx-1)" ${curIdx===0?'disabled':''}>← 上一题 / Prev</button>
      <span style="font-size:13px;color:#64748B;">第 ${curIdx+1} / ${INDEX.length} 题</span>
      ${curIdx < INDEX.length - 1
        ? `<button class="btn btn-blue" onclick="goTo(curIdx+1)">下一题 (Case ${curIdx+2}) →</button>`
        : `<button class="btn btn-green" onclick="openSubmitModal()">全部完成 · 提交答卷 / Submit</button>`}
    </div>
  `;
  updateProgress();
  // Prefetch next case silently
  if (curIdx + 1 < INDEX.length) fetchCase(INDEX[curIdx + 1].qid);
}

function buildPayload() {
  return {
    survey_version: "tier3_fda_ultrahard_30_svg_bilingual_v3",
    exported_at: new Date().toISOString(),
    rater: state.meta,
    n_completed: INDEX.filter(c => isDone(c.qid)).length,
    n_total: INDEX.length,
    responses: state.answers
  };
}
function openSubmitModal() {
  const done = INDEX.filter(c => isDone(c.qid)).length;
  document.getElementById("submitStatus").innerHTML =
    `您已完成 <b>${done} / ${INDEX.length}</b> 道双盲评审题（Completed ${done}/${INDEX.length}）。点击“一键云端提交”即可直接保存至云端，无需发回任何文件！`;
  document.getElementById("submitModal").classList.add("open");
}
async function submitToCloud() {
  const btn = document.getElementById("cloudSubmitBtn");
  btn.disabled = true; btn.textContent = "提交中 / Submitting...";
  try {
    const res = await fetch(CLOUD_ENDPOINT, {
      method: "POST",
      headers: {"Content-Type":"application/json", "Accept":"application/json"},
      body: JSON.stringify(buildPayload())
    });
    if (res.ok) {
      document.getElementById("submitStatus").innerHTML = "<b style='color:#15803D;'>✅ 提交成功！非常感谢您的专业评审！(Submitted successfully!)</b>";
      btn.textContent = "已提交 ✓";
    } else { throw new Error("HTTP " + res.status); }
  } catch(e) {
    document.getElementById("submitStatus").innerHTML = "<b style='color:#B91C1C;'>云端提交遇到网络波动</b>，请点“下载备份 (.json)”发回即可，进度已完整保留！";
    btn.disabled = false; btn.textContent = "重试提交";
  }
}
function exportJSON() {
  const blob = new Blob([JSON.stringify(buildPayload(), null, 2)], {type:"application/json"});
  const a = document.createElement("a");
  const nm = (state.meta.name || "expert").replace(/[^a-zA-Z0-9_\\u4e00-\\u9fa5]/g, "_");
  a.href = URL.createObjectURL(blob);
  a.download = `retrosynth_blind_eval_${nm}.json`;
  a.click();
}
function copyJSON() {
  navigator.clipboard.writeText(JSON.stringify(buildPayload())).then(() => {
    alert("已复制评审结果文本！(Copied to clipboard!)");
  });
}

document.getElementById("m_name").value = state.meta.name || "";
document.getElementById("m_affil").value = state.meta.affiliation || "";
document.getElementById("m_years").value = state.meta.years || "";
document.getElementById("m_area").value = state.meta.area || "";

fetch("cases_public.json").then(r => r.json()).then(data => {
  INDEX = data;
  renderCurrent();
});
</script>
</body>
</html>
"""


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CACHE_PATH) as f:
        cache = json.load(f)
    with open(os.path.join(BASE, "blind_key_PRIVATE.json")) as f:
        key_cases = json.load(f)["cases"]

    index_list = []
    for c in key_cases:
        cid = c["cid"]
        r_a = cache[c["route_A_model"]][cid][0]["rxn_smiles"]
        r_b = cache[c["route_B_model"]][cid][0]["rxn_smiles"]
        sa = order_forward_steps(r_a, c["target_smi"])
        sb = order_forward_steps(r_b, c["target_smi"])
        fgs = detect_fgs(c["target_smi"])

        def pack_route(steps):
            packed_steps = []
            infos = []
            for st in steps:
                reacts = sorted(st["reactants"], key=lambda s: len(s), reverse=True)
                prod = st["products"][0]
                is_tgt = (prod == c["target_smi"])
                info = describe_step_bilingual(reacts, prod, is_target=is_tgt)
                infos.append(info)
                packed_steps.append({
                    "info": info,
                    "is_target": is_tgt,
                    "reactant_svgs": [mol_to_clean_svg(s, 360, 210) for s in reacts],
                    "product_svg": mol_to_clean_svg(prod, 360, 210),
                })
            return {"summary": summarize_route_bilingual(steps, infos), "steps": packed_steps}

        case_obj = {
            "qid": c["qid"],
            "case_num": c["case_num"],
            "formula": c["formula"],
            "mw": c["mw"],
            "bertz": c["bertz"],
            "chiral": c["chiral"],
            "rings": c["rings"],
            "fgs": fgs,
            "target_svg": mol_to_clean_svg(c["target_smi"], 520, 300),
            "routeA": pack_route(sa),
            "routeB": pack_route(sb),
        }
        out_p = os.path.join(DATA_DIR, f"{c['qid']}.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(case_obj, f, ensure_ascii=False)

        index_list.append({
            "qid": c["qid"],
            "case_num": c["case_num"],
            "formula": c["formula"],
            "mw": c["mw"],
            "bertz": c["bertz"],
            "chiral": c["chiral"],
            "rings": c["rings"],
            "steps_A": len(sa),
            "steps_B": len(sb),
        })

    with open(os.path.join(WEB_DIR, "cases_public.json"), "w", encoding="utf-8") as f:
        json.dump(index_list, f, ensure_ascii=False, indent=2)

    with open(os.path.join(WEB_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(build_index_html())

    # Strict privacy & blinding leak check
    for root, _, files in os.walk(WEB_DIR):
        for fn in files:
            with open(os.path.join(root, fn), encoding="utf-8") as f:
                txt = f.read().lower()
            for bad in ["wangyu", "whaley", "mechet", "retro-e", "retrochimera", "chemcensor", "chembl", "eplan", "fiona"]:
                assert bad not in txt, f"LEAK FOUND in {fn}: {bad}"

    tot_kb = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(WEB_DIR) for fn in fs) / 1024
    print(f"SUCCESS: Pure-Vector Bilingual SVG Survey built at {WEB_DIR} (total {tot_kb/1024:.2f} MB, 0 leaks)")


if __name__ == "__main__":
    main()
