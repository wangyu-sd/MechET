#!/usr/bin/env python3
"""Zero-GPU External Frontier LLM Evaluator on Strictly Zero-Leakage heldout_frontier_test.jsonl (n = 1,228).

Uses the EXACT same `EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E).score_precursor_set(...)`
as `eval_retro_e_stage2i_v5_final_4gpu.py` for 100% apples-to-apples comparison on Main Figure 5.
Supports concurrent execution, per-sample incremental JSONL checkpointing, and automatic resume.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (str(ROOT_DIR / "src"), str(ROOT_DIR), str(ROOT_DIR / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from automech_reward_agent import DEFAULT_SECRETS_JSON, _call_llm, _extract_json_block
from retro_e.chemistry.event_space import ElectronMode
from retro_e.rewards.endpoint_outcome import EndpointOutcomeReward

HELDOUT_JSONL = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/"
    "retro_e_stage2_unified_dataset_20261216_v4_split/heldout_frontier_test.jsonl"
)
DEFAULT_OUT_DIR = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/frontier_llms_heldout1228_20261217"
)

SYSTEM_PROMPT = """You are an expert mechanistic organic chemist performing single-step retrosynthesis across four frontier domains:
1. Open-shell 1e- radical reactions (e.g., radical C-H functionalization, HAT, radical additions) — explicitly write open-shell radical precursors with valid RDKit radical notation (e.g., C[C](C)C) when appropriate.
2. Asymmetric catalysis & explicit R/S stereochemical transformations (e.g., asymmetric hydrogenation of prochiral alkenes with [H][H], enantioselective catalysis) — preserve exact E/Z and R/S stereochemistry.
3. Polar elementary E2/SN2 reactions.
4. Enzymatic / biocatalytic reactions (including cofactors/pyrophosphate leaving groups where appropriate).

Given the target product SMILES and reaction domain hint, predict the single-step retrosynthetic precursors.
Return STRICT JSON ONLY (no markdown prose outside JSON):
{"precursors": ["PRECURSOR_1_SMILES", "PRECURSOR_2_SMILES"]}
"""

DOMAIN_HINTS = {
    "elementary_1e_2e": "Elementary 1e- radical / polar step (include explicit radical species if 1e- radical C-H/HAT).",
    "asymmetric_catalysis": "Asymmetric catalysis / explicit R/S stereochemical retrosynthesis (include [H][H] if hydrogenation).",
    "biocatalysis_and_hard": "Enzymatic / biocatalytic retrosynthesis.",
}


def _parse_precursors(raw_text: str) -> List[str]:
    if not raw_text:
        return []
    obj = _extract_json_block(raw_text)
    if isinstance(obj, dict):
        precs = obj.get("precursors") or obj.get("reactants") or []
        if isinstance(precs, str):
            precs = [s.strip() for s in precs.split(".") if s.strip()]
        if isinstance(precs, list):
            out = []
            for item in precs:
                for tok in str(item).split("."):
                    t = tok.strip()
                    if t:
                        out.append(t)
            if out:
                return out
    # Fallback: extract SMILES-like dot-separated string after "precursors"
    m = re.search(r'"precursors"\s*:\s*\[([^\]]+)\]', raw_text)
    if m:
        toks = [x.strip().strip('"').strip("'") for x in m.group(1).split(",")]
        return [t for t in toks if t]
    return []


def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(items))
    return {
        "n": len(items),
        "exact_solve_pct": round(100.0 * sum(1 for x in items if x["solved"]) / n, 2),
        "topo_exact_pct": round(100.0 * sum(1 for x in items if x["topo_exact"]) / n, 2),
        "stereo_gap_pct": round(100.0 * sum(1 for x in items if x["topo_exact"] and not x["solved"]) / n, 2),
        "valid_pred_pct": round(100.0 * sum(1 for x in items if x.get("valid_pred")) / n, 2),
        "mean_f1": round(sum(x["f1"] for x in items) / n, 4),
        "mean_reward": round(sum(x["reward"] for x in items) / n, 4),
    }


def eval_one_model(
    model_name: str,
    profile: str,
    rows: List[Dict[str, Any]],
    out_dir: Path,
    workers: int = 16,
    timeout_s: int = 45,
) -> Dict[str, Any]:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)
    out_jsonl = out_dir / f"preds_{safe_name}.jsonl"

    done_map: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.exists():
        clean_lines = []
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("error"):
                    continue  # Auto-retry transient API/429 errors!
                tid = str(rec["task_id"])
                if tid not in done_map:
                    done_map[tid] = rec
                    clean_lines.append(json.dumps(rec, ensure_ascii=False))
            except Exception:
                pass
        out_jsonl.write_text(("\n".join(clean_lines) + "\n") if clean_lines else "", encoding="utf-8")

    todo = [r for r in rows if str(r.get("task_id") or "") not in done_map]
    print(f"[{model_name}] Loaded {len(done_map)} cached, {len(todo)} remaining / {len(rows)} total (workers={workers})", flush=True)

    lock = threading.Lock()
    t0 = time.time()
    completed = 0

    secrets = json.loads(Path(DEFAULT_SECRETS_JSON).read_text(encoding="utf-8"))
    prof_cfg = secrets.get("profiles", {}).get(profile) or secrets.get(profile) or {}
    base_url = str(prof_cfg.get("base_url") or prof_cfg.get("api_base") or "")
    api_key = str(prof_cfg.get("api_key") or "")
    if not base_url or not api_key:
        raise RuntimeError(f"Missing base_url/api_key for profile={profile} in {DEFAULT_SECRETS_JSON}")

    def _run_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        tid = str(rec.get("task_id") or "")
        dom = str(rec.get("domain") or "unknown")
        src = str(rec.get("source") or "unknown")
        target = str(rec.get("product_smiles") or rec.get("target") or "")
        gold = str(rec.get("reactants_smiles") or "")
        hint = DOMAIN_HINTS.get(dom, "Single-step retrosynthesis.")
        user_prompt = (
            f"Reaction domain: {dom} ({src})\n"
            f"Domain guidance: {hint}\n"
            f"Target product SMILES: {target}\n"
            f"Return STRICT JSON: {{\"precursors\": [...]}}"
        )
        raw = ""
        err = ""
        for attempt in range(7):
            try:
                raw = _call_llm(base_url, api_key, model_name, SYSTEM_PROMPT, user_prompt, max_tokens=1024)
                if raw:
                    err = ""
                    break
            except Exception as e:
                err = str(e)[:120]
                sleep_s = (2.5 * (1.8 ** attempt)) if "429" in err else (1.5 * (attempt + 1))
                time.sleep(min(30.0, sleep_s))

        precs = _parse_precursors(raw)
        valid_pred = bool(precs) and all(Chem.MolFromSmiles(s) is not None for s in precs)
        scorer = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)
        scorer.allow_external_set = bool(rec.get("allow_external_set", False))
        r = scorer.score_precursor_set(predicted_precursors=precs, target_reactants_smiles=gold)
        return {
            "task_id": tid,
            "domain": dom,
            "source": src,
            "target": target,
            "gold": gold,
            "pred": ".".join(precs),
            "valid_pred": bool(valid_pred),
            "solved": bool(r.topology_match and r.stereo_match),
            "topo_exact": bool(r.topology_match),
            "stereo_exact": bool(r.stereo_match),
            "reward": round(float(r.total_reward), 4),
            "f1": round(float(r.topology_f1), 4),
            "error": err,
        }

    if todo:
        with out_jsonl.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run_one, rec): rec for rec in todo}
                for fut in as_completed(futs):
                    res = fut.result()
                    with lock:
                        done_map[res["task_id"]] = res
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                        completed += 1
                        if completed % 100 == 0 or completed == len(todo):
                            el = time.time() - t0
                            cur_ex = 100.0 * sum(1 for x in done_map.values() if x["solved"]) / max(1, len(done_map))
                            print(f"  [{model_name}] {len(done_map)}/{len(rows)} ({el:.0f}s) | exact={cur_ex:.2f}%", flush=True)

    ordered = [done_map[str(r.get("task_id") or "")] for r in rows if str(r.get("task_id") or "") in done_map]
    by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for x in ordered:
        by_dom[x["domain"]].append(x)
        by_src[x["source"]].append(x)
    summary = {
        "model": model_name,
        "overall": _agg(ordered),
        "by_domain": {k: _agg(v) for k, v in sorted(by_dom.items())},
        "by_source": {k: _agg(v) for k, v in sorted(by_src.items())},
    }
    (out_dir / f"summary_{safe_name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE {model_name}] Overall Exact={summary['overall']['exact_solve_pct']}% | F1={summary['overall']['mean_f1']} | Valid={summary['overall']['valid_pred_pct']}%", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--profile", default="tc")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=45)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in HELDOUT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    all_sum = {}
    for m in args.models:
        all_sum[m] = eval_one_model(m, args.profile, rows, args.out_dir, workers=args.workers, timeout_s=args.timeout)
    (args.out_dir / "all_frontier_llms_summary.json").write_text(json.dumps(all_sum, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
