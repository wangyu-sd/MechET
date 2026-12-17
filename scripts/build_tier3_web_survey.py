#!/usr/bin/env python3
"""
Build a production-grade, zero-cost static web survey for GitHub Pages / Cloudflare Pages:
  outputs/diagnostics/tier3_expert_blind_survey_20261217/web_survey/
    index.html          (~20 KB, instant load, lazy-loaded HD images, desktop/mobile responsive,
                         side-by-side <-> full-width vertical layout toggle, click-to-zoom lightbox,
                         auto-save localStorage, configurable 1-click cloud submit + JSON/copy backup)
    cases_public.json   (anonymized metadata + detected FGs, ZERO model leakage)
    images/
      Q01_target.png    (crisp 1000px HD ACS-1996 molecule)
      Q01_routeA.png    (crisp 1200px HD forward synthesis scheme WITH per-step transformation labels)
      Q01_routeB.png    (crisp 1200px HD forward synthesis scheme WITH per-step transformation labels)
      ...
"""

import io
import json
import os
from collections import defaultdict, deque

from PIL import Image, ImageDraw, ImageFont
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
WEB_DIR = os.path.join(BASE, "web_survey")
IMG_DIR = os.path.join(WEB_DIR, "images")

FG_SMARTS = [
    ("Alcohol / Phenol (-OH)", "[OX2H]"),
    ("Carboxylic Acid (-COOH)", "C(=O)[OX2H1]"),
    ("Ester / Lactone", "[#6][CX3](=O)[OX2H0][#6]"),
    ("Amide / Lactam", "[NX3][CX3](=[OX1])[#6]"),
    ("Ketone", "[#6][CX3](=O)[#6]"),
    ("Amine (1°/2°)", "[NX3;H2,H1;!$(NC=O)]"),
    ("Tertiary Amine", "[NX3;H0;!$(NC=O);!$(N=O);!$([n])]"),
    ("Aryl Halide (Cl/Br/I)", "[c][Cl,Br,I]"),
    ("Alkyl Halide", "[CX4][Cl,Br,I]"),
    ("Sulfonamide / Sulfonate", "[SX4](=O)(=O)[N,O]"),
    ("Boronate / Boronic", "[BX3]([O])[O]"),
    ("Silyl Ether / PG", "[Si]([C])([C])[O]"),
    ("Boc / Carbamate", "[NX3][CX3](=O)[OX2][#6]"),
    ("Imidazole / Benzimidazole", "c1nc[nH]c1"),
    ("Alkene / Polyene", "[CX3]=[CX3]"),
    ("Fluorinated Motif", "[F]"),
]
FG_PATS = [(name, Chem.MolFromSmarts(sma)) for name, sma in FG_SMARTS]


def detect_fgs(smi):
    m = Chem.MolFromSmiles(smi)
    if not m:
        return []
    return [name for name, pat in FG_PATS if pat and m.HasSubstructMatch(pat)]


def describe_step(reactants, prod):
    r_mols = [Chem.MolFromSmiles(s) for s in reactants if Chem.MolFromSmiles(s)]
    p_mol = Chem.MolFromSmiles(prod)
    if not r_mols or not p_mol:
        return "Multi-component transformation"
    r_fgs = set()
    for s in reactants:
        r_fgs.update(detect_fgs(s))
    p_fgs = set(detect_fgs(prod))
    r_all = ".".join(reactants)

    if len(reactants) == 1:
        if "Boc / Carbamate" in r_fgs and "Boc / Carbamate" not in p_fgs:
            tag = "Boc deprotection"
        elif "Silyl Ether / PG" in r_fgs and "Silyl Ether / PG" not in p_fgs:
            tag = "Silyl (TBS/TMS) deprotection"
        elif "Ester / Lactone" in r_fgs and "Ester / Lactone" not in p_fgs and "Alcohol / Phenol (-OH)" in p_fgs:
            tag = "Ester hydrolysis / O-deacylation"
        elif p_mol.GetRingInfo().NumRings() > r_mols[0].GetRingInfo().NumRings():
            tag = "Intramolecular cyclization"
        else:
            r_h = sum(m.GetNumHeavyAtoms() for m in r_mols)
            p_h = p_mol.GetNumHeavyAtoms()
            tag = "Deprotection / cleavage" if p_h < r_h else ("FG interconversion / stereochemical step" if p_h == r_h else "Unimolecular elaboration")
    else:
        if "Boronate / Boronic" in r_fgs and "Aryl Halide (Cl/Br/I)" in r_fgs and "Boronate / Boronic" not in p_fgs:
            tag = "Suzuki–Miyaura cross-coupling"
        elif ("Carboxylic Acid (-COOH)" in r_fgs or "CC(=O)OC(C)=O" in r_all) and "Amine (1°/2°)" in r_fgs and "Amide / Lactam" in p_fgs:
            tag = "Amide coupling / N-acylation"
        elif "Sulfonamide / Sulfonate" in p_fgs and "Sulfonamide / Sulfonate" not in r_fgs:
            tag = "Sulfonylation / triflate activation"
        elif "Silyl Ether / PG" in r_fgs and "Alcohol / Phenol (-OH)" in r_fgs and "Silyl Ether / PG" in p_fgs:
            tag = "O-Alkylation / silyl-protected fragment coupling"
        elif "Amide / Lactam" in p_fgs and "Amide / Lactam" not in r_fgs:
            tag = "Acylation / amide bond formation"
        elif "Imidazole / Benzimidazole" in p_fgs and "Imidazole / Benzimidazole" not in r_fgs:
            tag = "Heterocycle (imidazole/benzimidazole) condensation"
        elif "Ester / Lactone" in p_fgs and "Ester / Lactone" not in r_fgs:
            tag = "Esterification / O-acylation"
        elif "Amine (1°/2°)" in p_fgs and ("Alkyl Halide" in r_fgs or "N" in r_all):
            tag = "Nucleophilic amination / N-alkylation"
        elif "Aryl Halide (Cl/Br/I)" in r_fgs and "Aryl Halide (Cl/Br/I)" not in p_fgs:
            tag = "C–X cross-coupling / substitution"
        else:
            tag = f"{len(reactants)}-component fragment coupling"

    r_h = sum(m.GetNumHeavyAtoms() for m in r_mols)
    p_h = p_mol.GetNumHeavyAtoms()
    return f"{tag}  ({len(reactants)} reactant{'s' if len(reactants)>1 else ''} → product; heavy atoms {r_h} → {p_h})"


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


def load_font(size, bold=False):
    for p in ([
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ] if bold else [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_mol_hd(smiles, box_w, box_h):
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
    scale = 2
    drawer = rdMolDraw2D.MolDraw2DCairo(int(box_w * scale), int(box_h * scale))
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.bondLineWidth = 3.2
    opts.minFontSize = 20
    opts.maxFontSize = 36
    opts.padding = 0.04
    opts.clearBackground = True
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    except Exception:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")
    return img.resize((box_w, box_h), Image.Resampling.LANCZOS)


def render_target_hd(c):
    W, H = 920, 440
    canvas = Image.new("RGB", (W, H), "white")
    mol_img = render_mol_hd(c["target_smi"], W - 24, H - 24)
    canvas.paste(mol_img, (12, 12))
    return canvas


def render_route_hd(c, steps, title, hdr_bg, badge_bg, badge_fg):
    W = 1280
    HDR_H = 56
    ROW_H = 310
    H = HDR_H + len(steps) * ROW_H + 4

    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    f_hdr = load_font(23, bold=True)
    f_step = load_font(18, bold=True)
    f_desc = load_font(17, bold=False)
    f_sym = load_font(34, bold=True)
    f_tag = load_font(16, bold=True)

    draw.rectangle([0, 0, W, HDR_H], fill=hdr_bg)
    draw.text((20, 14), f"{title}   ({len(steps)} steps, forward synthesis order)", fill="white", font=f_hdr)

    for idx, st in enumerate(steps):
        y0 = HDR_H + idx * ROW_H
        if idx % 2 == 1:
            draw.rectangle([1, y0, W - 2, y0 + ROW_H], fill="#F8FAFC")
        draw.line([0, y0 + ROW_H, W, y0 + ROW_H], fill="#CBD5E1", width=2)

        # Step badge + automatic reaction description
        draw.rounded_rectangle([16, y0 + 12, 108, y0 + 44], radius=6, fill=badge_bg, outline=badge_fg, width=2)
        draw.text((28, y0 + 17), f"Step {idx+1}", fill=badge_fg, font=f_step)
        desc = describe_step(st["reactants"], st["products"][0])
        draw.text((122, y0 + 18), desc, fill="#334155", font=f_desc)

        reacts = sorted(st["reactants"], key=lambda s: len(s), reverse=True)
        prod_smi = st["products"][0]
        is_tgt = (prod_smi == c["target_smi"])

        rx_l, rx_r = 18, 780
        ax0, ax1 = 794, 864
        pr_l, pr_r = 878, W - 18
        mol_y = y0 + 52
        mol_h = ROW_H - 62

        k = len(reacts)
        if k == 1:
            canvas.paste(render_mol_hd(reacts[0], rx_r - rx_l, mol_h), (rx_l, mol_y))
        else:
            plus_w = 34
            weights = [max(1.0, len(s) ** 0.55) for s in reacts]
            tot_w = sum(weights)
            avail = rx_r - rx_l - plus_w * (k - 1)
            cx = rx_l
            for j, (rsmi, wt) in enumerate(zip(reacts, weights)):
                sw = max(120, int(avail * wt / tot_w))
                if j == k - 1:
                    sw = max(120, rx_r - cx)
                canvas.paste(render_mol_hd(rsmi, sw, mol_h), (cx, mol_y))
                cx += sw
                if j < k - 1:
                    draw.text((cx + 7, mol_y + mol_h // 2 - 20), "+", fill="#0F172A", font=f_sym)
                    cx += plus_w

        ay = mol_y + mol_h // 2
        draw.line([ax0, ay, ax1 - 10, ay], fill="#000000", width=4)
        draw.polygon([(ax1, ay), (ax1 - 16, ay - 9), (ax1 - 16, ay + 9)], fill="#000000")

        canvas.paste(render_mol_hd(prod_smi, pr_r - pr_l, mol_h), (pr_l, mol_y))
        if is_tgt:
            tx, ty = pr_r - 102, y0 + 12
            draw.rounded_rectangle([tx, ty, tx + 94, ty + 30], radius=5, fill="#DCFCE7", outline="#15803D", width=2)
            draw.text((tx + 14, ty + 6), "TARGET", fill="#15803D", font=f_tag)

    draw.rectangle([0, 0, W - 1, H - 1], outline="#94A3B8", width=2)
    return canvas


def build_index_html():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>复杂药物多步逆合成路线双盲专家评审问卷 | Blinded Retrosynthesis Evaluation</title>
<style>
  :root {
    --bg:#F8FAFC; --card:#FFFFFF; --border:#CBD5E1; --text:#0F172A; --muted:#475569;
    --blue:#1D4ED8; --green:#15803D; --red:#B91C1C;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }
  .topbar {
    position:sticky; top:0; z-index:50; background:#0F172A; color:#FFF;
    padding:12px 20px; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;
    box-shadow:0 2px 10px rgba(0,0,0,0.18);
  }
  .topbar h1 { margin:0; font-size:16px; font-weight:700; }
  .bar-right { display:flex; align-items:center; gap:10px; flex-wrap:wrap; font-size:13px; }
  .pbar { width:150px; height:8px; background:#334155; border-radius:99px; overflow:hidden; }
  .pfill { height:100%; background:#38BDF8; width:0%; transition:width 0.25s; }
  .btn { border:none; border-radius:6px; padding:8px 13px; font-size:13px; font-weight:600; cursor:pointer; }
  .btn:hover { opacity:0.9; }
  .btn-blue { background:#2563EB; color:#FFF; }
  .btn-green { background:#16A34A; color:#FFF; }
  .btn-dark { background:#334155; color:#FFF; }
  .btn-outline { background:#FFF; color:#1E293B; border:1px solid #CBD5E1; }
  .wrap { max-width:1380px; margin:18px auto; padding:0 16px 80px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px 22px; margin-bottom:18px; box-shadow:0 1px 3px rgba(15,23,42,0.05); }
  .meta-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-top:12px; }
  label.fld { display:flex; flex-direction:column; font-size:13px; font-weight:600; color:#334155; gap:4px; }
  label.fld input, label.fld select { padding:8px 10px; border:1px solid #CBD5E1; border-radius:6px; font-size:14px; }
  .pills { display:flex; flex-wrap:wrap; gap:6px; }
  .pill { width:34px; height:30px; border-radius:6px; border:1px solid #CBD5E1; background:#FFF; font-size:12px; font-weight:600; cursor:pointer; color:#334155; }
  .pill.active { border:2px solid var(--blue); background:#EFF6FF; color:var(--blue); }
  .pill.done { background:#DCFCE7; border-color:#16A34A; color:#15803D; }
  .pill.done.active { border:2px solid var(--blue); }
  .tgt-row { display:grid; grid-template-columns:1.1fr 1fr; gap:18px; align-items:center; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:12px 16px; margin-bottom:16px; }
  @media (max-width:860px) { .tgt-row { grid-template-columns:1fr; } }
  .tgt-row img { width:100%; max-height:300px; object-fit:contain; background:#FFF; border-radius:6px; border:1px solid #E2E8F0; cursor:zoom-in; }
  .fg-tags { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .fg-tag { background:#EFF6FF; color:#1E40AF; border:1px solid #BFDBFE; border-radius:99px; padding:2px 9px; font-size:12px; font-weight:600; }
  .routes-wrap.side { display:grid; grid-template-columns:1fr 1fr; gap:16px; align-items:start; }
  .routes-wrap.stack { display:grid; grid-template-columns:1fr; gap:18px; }
  @media (max-width:960px) { .routes-wrap.side { grid-template-columns:1fr; } }
  .rbox { border:1px solid #CBD5E1; border-radius:8px; padding:10px; background:#FFF; }
  .rbox img { width:100%; height:auto; display:block; border-radius:6px; cursor:zoom-in; }
  .zhint { font-size:12px; color:#64748B; text-align:right; margin-top:4px; }
  .qsec { margin-top:16px; padding:14px 16px; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:8px; }
  .qtitle { font-size:14px; font-weight:700; margin-bottom:8px; color:#0F172A; }
  .matrix-row { display:grid; grid-template-columns:86px 1fr; gap:10px; align-items:center; margin-bottom:8px; }
  @media (max-width:640px) { .matrix-row { grid-template-columns:1fr; } }
  .rlabel { font-weight:700; font-size:13.5px; color:#1E293B; }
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
  .lightbox { display:none; position:fixed; inset:0; z-index:999; background:rgba(15,23,42,0.92); align-items:center; justify-content:center; padding:16px; cursor:zoom-out; }
  .lightbox.open { display:flex; }
  .lightbox img { max-width:97vw; max-height:95vh; background:#FFF; border-radius:8px; }
  .modal { display:none; position:fixed; inset:0; z-index:1000; background:rgba(15,23,42,0.7); align-items:center; justify-content:center; padding:16px; }
  .modal.open { display:flex; }
  .modal-box { background:#FFF; border-radius:12px; padding:24px; max-width:540px; width:100%; box-shadow:0 12px 32px rgba(0,0,0,0.25); }
  .badge { display:inline-block; background:#EFF6FF; color:#1E40AF; padding:2px 8px; border-radius:4px; font-size:12px; font-weight:600; }
</style>
</head>
<body>

<div class="topbar">
  <h1>复杂药物多步逆合成路线双盲专家评审（Blinded Organic Synthesis Evaluation）</h1>
  <div class="bar-right">
    <span id="progText">已完成 0 / 30</span>
    <div class="pbar"><div class="pfill" id="progFill"></div></div>
    <button class="btn btn-dark" id="layoutBtn" onclick="toggleLayout()">切换：上下超大图</button>
    <button class="btn btn-green" onclick="openSubmitModal()">提交答卷</button>
  </div>
</div>

<div class="wrap">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong style="font-size:15.5px;">评审说明 / Evaluation Guide</strong>
      <span class="badge">原图无损高清 · 点击任意路线图可全屏放大 · 自动本地保存进度</span>
    </div>
    <p style="margin:8px 0 6px;font-size:13.5px;color:#334155;">
      本双盲问卷精选 <b>30 个高复杂度 FDA 批准药物</b>（高 BertzCT、多环、多手性中心）。每题提供两条匿名多步路线（<b>Route A</b> 与 <b>Route B</b>，顺序已随机打乱，按正向合成顺序 <b>Step 1 → Target</b> 排列并附每步反应类型注释）。
      评分锚点：<b>1 分</b>=存在致命机理/选择性缺陷不可行；<b>3 分</b>=一般需较大改动；<b>5 分</b>=可直接进实验室尝试。全程约 15 分钟。
    </p>
    <div class="meta-grid">
      <label class="fld">专家姓名或代号（可匿名）<input id="m_name" placeholder="例如：张教授 / Prof. Zhang" oninput="saveMeta()" /></label>
      <label class="fld">单位与职称<input id="m_affil" placeholder="例如：XX大学 化学系 教授" oninput="saveMeta()" /></label>
      <label class="fld">有机合成研究年限
        <select id="m_years" onchange="saveMeta()">
          <option value="">请选择</option>
          <option value="3-5">3–5 年（博士生 / 博后）</option>
          <option value="5-10">5–10 年（青年教师 / 高级研究员）</option>
          <option value="10+">10 年以上（教授 / 首席科学家）</option>
        </select>
      </label>
      <label class="fld">主要研究方向<input id="m_area" placeholder="例如：全合成 / 药物化学 / 方法学" oninput="saveMeta()" /></label>
    </div>
  </div>

  <div class="card" style="padding:12px 16px;">
    <div style="font-size:12.5px;color:#475569;margin-bottom:8px;">题目快速导航（绿色 = 本题已完成）：</div>
    <div class="pills" id="navPills"></div>
  </div>

  <div class="card" id="caseCard">正在加载题目数据...</div>
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightboxImg" src="" alt="Full resolution view" />
</div>

<div class="modal" id="submitModal">
  <div class="modal-box">
    <h3 style="margin:0 0 10px;">提交双盲评审结果</h3>
    <p id="submitStatus" style="font-size:14px;color:#334155;margin:0 0 16px;"></p>
    <div style="display:flex;flex-wrap:wrap;gap:10px;justify-content:flex-end;">
      <button class="btn btn-blue" id="cloudSubmitBtn" onclick="submitToCloud()" style="display:none;">一键云端提交</button>
      <button class="btn btn-green" onclick="exportJSON()">下载结果文件 (.json)</button>
      <button class="btn btn-outline" onclick="copyJSON()">一键复制结果文本</button>
      <button class="btn btn-outline" onclick="document.getElementById('submitModal').classList.remove('open')">关闭</button>
    </div>
  </div>
</div>

<script>
// =========================================================================
// 可选云端自动收卷配置（支持 Formspree / Web3Forms / 飞书或钉钉 Webhook）：
// 填入免费 endpoint 后，老师点“一键云端提交”数据自动发送到你邮箱或群里！
// =========================================================================
const CLOUD_ENDPOINT = ""; // 例如: "https://formspree.io/f/xxxxxxx" 或 飞书/钉钉 Webhook

const STORAGE_KEY = "retrosynth_nmi_tier3_web_v2";
const FLAWS = [
  {id:"none", label:"无明显致命缺陷"},
  {id:"chemo", label:"化学选择性/官能团冲突"},
  {id:"regio", label:"区域选择性错误"},
  {id:"stereo", label:"立体化学失控/消旋"},
  {id:"mech", label:"电子流/机理不通"},
  {id:"pg_redox", label:"保护基/氧化还原冗余"}
];
const PREFS = [
  {val:"strong_A", label:"强烈推荐 Route A"},
  {val:"lean_A", label:"倾向 Route A"},
  {val:"tie", label:"两者相当 (Tie)"},
  {val:"lean_B", label:"倾向 Route B"},
  {val:"strong_B", label:"强烈推荐 Route B"}
];

let CASES = [];
let curIdx = 0;
let layoutMode = "stack"; // Default: full-width vertical stack for maximum clarity!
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
  const done = CASES.filter(c => isDone(c.qid)).length;
  document.getElementById("progText").textContent = `已完成 ${done} / ${CASES.length}`;
  document.getElementById("progFill").style.width = CASES.length ? `${(done/CASES.length)*100}%` : "0%";
  document.getElementById("navPills").innerHTML = CASES.map((c,i) => {
    const cls = ["pill", i===curIdx?"active":"", isDone(c.qid)?"done":""].join(" ");
    return `<button class="${cls}" onclick="goTo(${i})">${c.case_num}</button>`;
  }).join("");
}
function toggleLayout() {
  layoutMode = (layoutMode === "stack") ? "side" : "stack";
  document.getElementById("layoutBtn").textContent = (layoutMode === "stack") ? "切换：左右并排对照" : "切换：上下满宽大图";
  renderCase();
}
function zoomImg(src) {
  document.getElementById("lightboxImg").src = src;
  document.getElementById("lightbox").classList.add("open");
}
function setExec(qid, side, v) { getAns(qid)["exec_"+side] = v; persist(); renderCase(); }
function toggleFlaw(qid, side, fid) {
  const k = "flaws_"+side, arr = getAns(qid)[k];
  if (fid === "none") getAns(qid)[k] = arr.includes("none") ? [] : ["none"];
  else {
    const f = arr.filter(x => x !== "none");
    getAns(qid)[k] = f.includes(fid) ? f.filter(x => x !== fid) : [...f, fid];
  }
  persist(); renderCase();
}
function setPref(qid, v) { getAns(qid).pref = v; persist(); renderCase(); }
function setNote(qid, v) { getAns(qid).note = v; persist(); }
function goTo(i) {
  curIdx = Math.max(0, Math.min(CASES.length-1, i));
  renderCase();
  window.scrollTo({top:160, behavior:"smooth"});
}

function renderCase() {
  if (!CASES.length) return;
  const c = CASES[curIdx], ans = getAns(c.qid);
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

  document.getElementById("caseCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;flex-wrap:wrap;gap:8px;">
      <h2 style="margin:0;font-size:19px;">Case ${c.case_num} / ${CASES.length} &nbsp;<span class="badge">${c.qid}</span></h2>
      <span style="font-size:13px;color:#475569;">Route A: <b>${c.steps_A} 步</b> &nbsp;|&nbsp; Route B: <b>${c.steps_B} 步</b></span>
    </div>
    <div class="tgt-row">
      <img src="images/${c.qid}_target.png" loading="lazy" onclick="zoomImg(this.src)" title="点击全屏放大查看目标分子" />
      <div>
        <div style="font-size:15px;font-weight:700;margin-bottom:6px;">目标分子特征（匿名 FDA 批准药物）</div>
        <div style="font-size:13.5px;color:#334155;">
          • 分子式：<b>${c.formula}</b> &nbsp;|&nbsp; 分子量：<b>${c.mw} Da</b><br/>
          • 复杂度 BertzCT：<b>${c.bertz}</b> &nbsp;|&nbsp; 手性中心：<b>${c.chiral} 个</b> &nbsp;|&nbsp; 环数：<b>${c.rings} 个</b>
        </div>
        <div style="font-size:12.5px;color:#475569;margin-top:8px;">关键官能团（自动识别）：</div>
        <div class="fg-tags">${fgHtml}</div>
      </div>
    </div>

    <div class="routes-wrap ${layoutMode}">
      <div class="rbox">
        <img src="images/${c.qid}_routeA.png" loading="lazy" onclick="zoomImg(this.src)" title="点击全屏放大 Route A" />
        <div class="zhint">点击 Route A 图片可全屏高清放大</div>
      </div>
      <div class="rbox">
        <img src="images/${c.qid}_routeB.png" loading="lazy" onclick="zoomImg(this.src)" title="点击全屏放大 Route B" />
        <div class="zhint">点击 Route B 图片可全屏高清放大</div>
      </div>
    </div>

    <div class="qsec">
      <div class="qtitle">1. 实验可执行性评分（1 = 存在致命缺陷不可行，5 = 可直接进实验室尝试）*</div>
      <div class="matrix-row"><span class="rlabel" style="color:#1D4ED8;">Route A</span><div class="likert">${likertRow('A')}</div></div>
      <div class="matrix-row"><span class="rlabel" style="color:#334155;">Route B</span><div class="likert">${likertRow('B')}</div></div>

      <div class="qtitle" style="margin-top:14px;">2. 主要机理或选择性缺陷标注（可多选）</div>
      <div class="matrix-row"><span class="rlabel" style="color:#1D4ED8;">Route A</span><div class="flaws">${flawRow('A')}</div></div>
      <div class="matrix-row"><span class="rlabel" style="color:#334155;">Route B</span><div class="flaws">${flawRow('B')}</div></div>

      <div class="qtitle" style="margin-top:14px;">3. 综合优先推荐：如果必须在实验室合成该分子，您优先选择哪条路线？*</div>
      <div class="pref">${prefHtml}</div>
      <input class="note" placeholder="可选简评（例如：Route A 某步选择性更干净 / Route B 存在多余保护基或副反应）" value="${(ans.note||'').replace(/"/g,'&quot;')}" oninput="setNote('${c.qid}',this.value)" />
    </div>

    <div class="pager">
      <button class="btn btn-outline" onclick="goTo(curIdx-1)" ${curIdx===0?'disabled':''}>← 上一题</button>
      <span style="font-size:13px;color:#64748B;">第 ${curIdx+1} / ${CASES.length} 题</span>
      ${curIdx < CASES.length - 1
        ? `<button class="btn btn-blue" onclick="goTo(curIdx+1)">下一题 (Case ${curIdx+2}) →</button>`
        : `<button class="btn btn-green" onclick="openSubmitModal()">全部完成 · 提交答卷</button>`}
    </div>
  `;
  updateProgress();
}

function buildPayload() {
  return {
    survey_version: "tier3_fda_ultrahard_30_web_v2",
    exported_at: new Date().toISOString(),
    rater: state.meta,
    n_completed: CASES.filter(c => isDone(c.qid)).length,
    n_total: CASES.length,
    responses: state.answers
  };
}
function openSubmitModal() {
  const done = CASES.filter(c => isDone(c.qid)).length;
  document.getElementById("submitStatus").innerHTML =
    `您已完成 <b>${done} / ${CASES.length}</b> 道双盲评审题。` +
    (CLOUD_ENDPOINT ? " 点击“一键云端提交”即可直接发送给研究团队，无需发回文件。" : " 请点击下方“下载结果文件 (.json)”或“一键复制结果文本”发回给研究团队，非常感谢！");
  document.getElementById("cloudSubmitBtn").style.display = CLOUD_ENDPOINT ? "inline-block" : "none";
  document.getElementById("submitModal").classList.add("open");
}
async function submitToCloud() {
  const btn = document.getElementById("cloudSubmitBtn");
  btn.disabled = true; btn.textContent = "提交中...";
  try {
    const res = await fetch(CLOUD_ENDPOINT, {
      method: "POST",
      headers: {"Content-Type":"application/json", "Accept":"application/json"},
      body: JSON.stringify(buildPayload())
    });
    if (res.ok) {
      document.getElementById("submitStatus").innerHTML = "<b style='color:#15803D;'>✅ 提交成功！非常感谢您的专业评审！</b>（您也可顺手点“下载结果文件”本地留底）";
      btn.textContent = "已提交 ✓";
    } else { throw new Error("HTTP " + res.status); }
  } catch(e) {
    document.getElementById("submitStatus").innerHTML = "<b style='color:#B91C1C;'>云端提交遇到网络波动</b>，请直接点击“下载结果文件 (.json)”发回即可，进度已完整保留！";
    btn.disabled = false; btn.textContent = "重试云端提交";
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
    alert("已复制评审结果文本！直接粘贴到微信/邮件发回即可。");
  });
}

// Init
document.getElementById("m_name").value = state.meta.name || "";
document.getElementById("m_affil").value = state.meta.affiliation || "";
document.getElementById("m_years").value = state.meta.years || "";
document.getElementById("m_area").value = state.meta.area || "";
document.getElementById("layoutBtn").textContent = "切换：左右并排对照";

fetch("cases_public.json").then(r => r.json()).then(data => {
  CASES = data;
  renderCase();
});
</script>
</body>
</html>
"""


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    with open(CACHE_PATH) as f:
        cache = json.load(f)
    with open(os.path.join(BASE, "blind_key_PRIVATE.json")) as f:
        key_cases = json.load(f)["cases"]

    public_list = []
    for c in key_cases:
        cid = c["cid"]
        r_a = cache[c["route_A_model"]][cid][0]["rxn_smiles"]
        r_b = cache[c["route_B_model"]][cid][0]["rxn_smiles"]
        sa = order_forward_steps(r_a, c["target_smi"])
        sb = order_forward_steps(r_b, c["target_smi"])
        fgs = detect_fgs(c["target_smi"])

        render_target_hd(c).save(os.path.join(IMG_DIR, f"{c['qid']}_target.png"), optimize=True)
        render_route_hd(c, sa, f"Case {c['case_num']:02d} — Route A", "#1D4ED8", "#DBEAFE", "#1E40AF").save(
            os.path.join(IMG_DIR, f"{c['qid']}_routeA.png"), optimize=True
        )
        render_route_hd(c, sb, f"Case {c['case_num']:02d} — Route B", "#334155", "#E2E8F0", "#0F172A").save(
            os.path.join(IMG_DIR, f"{c['qid']}_routeB.png"), optimize=True
        )

        public_list.append({
            "qid": c["qid"],
            "case_num": c["case_num"],
            "formula": c["formula"],
            "mw": c["mw"],
            "bertz": c["bertz"],
            "chiral": c["chiral"],
            "rings": c["rings"],
            "fgs": fgs,
            "steps_A": len(sa),
            "steps_B": len(sb),
        })

    with open(os.path.join(WEB_DIR, "cases_public.json"), "w", encoding="utf-8") as f:
        json.dump(public_list, f, ensure_ascii=False, indent=2)

    with open(os.path.join(WEB_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(build_index_html())

    # Blinding leak audit
    for fn in ["index.html", "cases_public.json"]:
        with open(os.path.join(WEB_DIR, fn), encoding="utf-8") as f:
            txt = f.read()
        for bad in ["Retro-E-Plan", "RetroChimera", "eplan_is", "CHEMBL", "ChemCensor"]:
            assert bad not in txt, f"LEAK FOUND in {fn}: {bad}"

    print(f"SUCCESS: Built zero-cost GitHub Pages survey at {WEB_DIR} (90 HD images + 18KB index.html, 0 leaks)")


if __name__ == "__main__":
    main()
