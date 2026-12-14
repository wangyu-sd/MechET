#!/usr/bin/env python3
"""Parallel multi-API retrosynthesis plan generator for the 10 retro_bd targets.

Generates full competition-template Markdown plans (<= 8 steps, 20 mmol scale,
exact stereochemical control, CRO Material Input List + step-by-step procedures)
from multiple distinct frontier LLM APIs for head-to-head comparison.
"""
from __future__ import annotations

import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

SECRETS_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/secrets/api_keys.json")
TARGETS_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/retro_bd_benchmark_20261207/targets.jsonl")
TEMPLATE_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/datasets/retro_bd/STEM逆合成比赛-答卷-【火山ID】-【题目编号】.md")
OUT_ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/retro_bd_benchmark_20261207")

MODELS = [
    ("api_qwen35_397b", "tc", "qwen3.5-397b-a17b"),
    ("api_deepseek_v4_pro", "deepseek-personal", "deepseek-v4-pro"),
    ("api_deepseek_v41_flash", "tc", "deepseek-v4.1-flash"),
    ("api_minimax_m3", "tc", "minimax-m3-external"),
]

SYSTEM_PROMPT = """你是一位世界顶级的有机合成与工艺化学专家。请针对给定的目标分子，严格按照下述比赛答卷模板，设计一条高度可行、可由 CRO 实验室直接执行的完整全合成方案。

核心硬性约束（违反任意一条即为 0 分）：
1. 总步数 ≤ 8 步（任何一次独立投料反应均计 1 步；两个片段各 4 步再汇合算 9 步，禁止超限）。
2. 立体化学：除 004 题仅要求相对构型（外消旋 rac-）外，其余 9 题必须获得与目标 SMILES 完全一致的精确绝对构型（明确写出不对称催化、手性池原料或手性拆分及构型确认方法）。
3. 投料规模：首步以一种起始原料 20 mmol 为全路线基准，汇合片段需倒算投料量；每步选定一种底物为 1.00 equiv。
4. CRO 湿实验稳健性：优先采用常见、廉价、商业可得的起始原料，避免剧毒/极端条件，力争每步分离收率 ≥ 10%（理想 ≥ 60%），总收率最大化。
5. 严格使用标准 Markdown 格式输出，包含：
   - 一、题目信息与设计思路（断键逻辑、手性控制、关键风险与取舍）
   - 二、整体合成路线（Markdown 表格，含每步反应物与首次出现的 SMILES、试剂/溶剂/催化剂、温度/时间、操作与产物 SMILES）
   - 三、逐步反应方案（每步均含 CRO Material Input List 投料表 + 详细可执行操作 Procedure，含气体保护、后处理、纯化与末步 NMR/HRMS/旋光或手性 HPLC 构型确认）
"""


def _call_one(base_url: str, api_key: str, model: str, prompt: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.25,
        "max_tokens": 16384,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    if len(content) < 200 and msg.get("reasoning_content"):
        content = str(msg.get("reasoning_content") or "").strip()
    return content


def main():
    secrets = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
    template_txt = TEMPLATE_PATH.read_text(encoding="utf-8")
    targets = [json.loads(ln) for ln in TARGETS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

    jobs = []
    for folder, prof, model in MODELS:
        out_dir = OUT_ROOT / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for t in targets:
            tid = t["id"].split("_")[-1]
            out_md = out_dir / f"{tid}.md"
            if out_md.exists() and out_md.stat().st_size > 800:
                continue
            jobs.append((folder, prof, model, tid, t, out_md))

    print(f"[Multi-API] Launching {len(jobs)} generation jobs across {len(MODELS)} frontier APIs...", flush=True)

    def _run_job(item):
        folder, prof, model, tid, t, out_md = item
        base_url = secrets[prof]["base_url"]
        api_key = secrets[prof]["api_key"]
        stereo_desc = "仅要求相对构型（外消旋 rac-）" if t["stereo_req"] == "rac" else "要求与目标 SMILES 完全一致的精确绝对构型"
        prompt = (
            f"请为赛题 **{tid}** 设计完整合成方案：\n"
            f"- **目标分子编号**：{tid}\n"
            f"- **目标 SMILES**：`{t['smiles']}`\n"
            f"- **分子式**：{t['formula']}\n"
            f"- **构型要求**：{stereo_desc}\n\n"
            f"请严格按以下答卷模板结构填写完整内容（每步必须给出合法 SMILES 与可执行的 CRO 投料表和操作）：\n\n"
            f"```markdown\n{template_txt[:2200]}\n```"
        )
        t0 = time.time()
        try:
            md = _call_one(base_url, api_key, model, prompt)
            out_md.write_text(md, encoding="utf-8")
            return f"OK   {folder}/{tid}.md ({len(md)} chars, {time.time()-t0:.1f}s)"
        except Exception as exc:
            return f"FAIL {folder}/{tid}.md: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_run_job, jobs):
            print(" ", res, flush=True)
    print("[Multi-API] All done!", flush=True)


if __name__ == "__main__":
    main()
