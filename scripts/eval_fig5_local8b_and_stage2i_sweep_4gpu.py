#!/usr/bin/env python3
"""4-GPU DDP Complete Sweep for Main Figure 5 & Fig 4 Consistency:
1. Stage-2i v5 remaining checkpoints (r32, r48, r80, r96, r112) on heldout_frontier_test.jsonl (n=1,228)
   to verify the true global peak checkpoint across all training stages.
2. Matched FDA-99 physics-boundary audit on frontier_sft_best and the global-peak Stage-2i checkpoint (e.g. r64).
3. Local same-scale 8B open-weight baselines (Qwen3-8B, DeepSeek-R1-Distill-Llama-8B) on heldout_frontier_test.jsonl (n=1,228)
   using the exact same EndpointOutcomeReward(ElectronMode.UNIFIED_1E_2E) scorer.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
from peft import PeftModel
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src")

from retro_e.chemistry.event_space import ElectronMode
from retro_e.rewards.endpoint_outcome import EndpointOutcomeReward
from retro_e.search.endpoint_rollout import rollout_endpoint_batch

BASE_MODEL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v4_8h20_20261129_01/merged_best_bf16")
S2I_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_stage2i_v5_4h20_20261216_01")
SFT_LORA = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_frontier_sft_warmup_4h20_20261216_01/best_lora")
HELDOUT_JSONL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261216_v4_split/heldout_frontier_test.jsonl")
RL_CURR_JSONL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261216_v4_split/rl_train_curriculum_v4.jsonl")
OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/fig5_local8b_and_stage2i_sweep_20261217")

SWEEP_ARMS = [
    ("stage2i_v5_r32", S2I_DIR / "round-000032"),
    ("stage2i_v5_r48", S2I_DIR / "round-000048"),
    ("stage2i_v5_r80", S2I_DIR / "round-000080"),
    ("stage2i_v5_r96", S2I_DIR / "round-000096"),
    ("stage2i_v5_r112", S2I_DIR / "round-000112"),
]

LOCAL_OPEN_8B = [
    ("Qwen3-8B", Path("/aaa/fionafyang/buddy1/whaleywang/models/Qwen3-8B")),
    ("DeepSeek-R1-Distill-Llama-8B", Path("/aaa/fionafyang/buddy1/whaleywang/models/DeepSeek-R1-Distill-Llama-8B")),
]


def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(items))
    return {
        "n": len(items),
        "exact_solve_pct": round(100.0 * sum(1 for x in items if x["solved"]) / n, 2),
        "topo_exact_pct": round(100.0 * sum(1 for x in items if x["topo_exact"]) / n, 2),
        "stereo_gap_pct": round(100.0 * sum(1 for x in items if x["topo_exact"] and not x["solved"]) / n, 2),
        "mean_f1": round(sum(x["f1"] for x in items) / n, 4),
        "mean_reward": round(sum(x["reward"] for x in items) / n, 4),
    }


def _audit_fda99_step(target_smi: str, precs: List[str]) -> Dict[str, Any]:
    tmol = Chem.MolFromSmiles(target_smi)
    if tmol is None or not precs:
        return {"valid": False, "simplified": False, "n_precs": 0, "has_radical": False, "preserves_chiral": False, "mass_ratio": 0.0}
    pmols = []
    for s in precs:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return {"valid": False, "simplified": False, "n_precs": len(precs), "has_radical": False, "preserves_chiral": False, "mass_ratio": 0.0}
        pmols.append(m)
    t_can = Chem.MolToSmiles(tmol, isomericSmiles=True, canonical=True)
    p_cans = [Chem.MolToSmiles(m, isomericSmiles=True, canonical=True) for m in pmols]
    if t_can in p_cans:
        return {"valid": True, "simplified": False, "n_precs": len(pmols), "has_radical": False, "preserves_chiral": False, "mass_ratio": 1.0}
    t_mw = Descriptors.MolWt(tmol)
    p_mws = [Descriptors.MolWt(m) for m in pmols]
    mass_ratio = sum(p_mws) / max(1.0, t_mw)
    simplified = (max(p_mws) < 0.98 * t_mw) and (0.75 <= mass_ratio <= 1.35)
    has_rad = any(sum(a.GetNumRadicalElectrons() for a in m.GetAtoms()) > 0 for m in pmols)
    t_ch = len(Chem.FindMolChiralCenters(tmol, includeUnassigned=False))
    p_ch = sum(len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) for m in pmols)
    return {
        "valid": True,
        "simplified": bool(simplified),
        "n_precs": len(pmols),
        "has_radical": bool(has_rad),
        "preserves_chiral": bool(t_ch > 0 and p_ch > 0),
        "mass_ratio": round(float(mass_ratio), 3),
    }


def _parse_open_llm_precs(raw: str) -> List[str]:
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    m = re.search(r'"precursors"\s*:\s*\[([^\]]+)\]', text)
    if m:
        out = []
        for tok in m.group(1).split(","):
            s = tok.strip().strip('"').strip("'")
            for part in s.split("."):
                p = part.strip()
                if p:
                    out.append(p)
        if out:
            return out
    # Fallback: take last line with valid SMILES tokens
    for ln in reversed(text.splitlines()):
        cand = ln.strip().strip("`").strip()
        if not cand or " " in cand:
            continue
        parts = [p.strip() for p in cand.split(".") if p.strip()]
        if parts and all(Chem.MolFromSmiles(p) is not None for p in parts):
            return parts
    return []


def _summarize(flat: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_dom, by_src = defaultdict(list), defaultdict(list)
    for x in flat:
        by_dom[x["domain"]].append(x)
        by_src[x["source"]].append(x)
    return {
        "overall": _agg(flat),
        "by_domain": {k: _agg(v) for k, v in sorted(by_dom.items())},
        "by_source": {k: _agg(v) for k, v in sorted(by_src.items())},
    }


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    test_rows = [json.loads(l) for l in HELDOUT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    fda99_rows = [
        json.loads(l) for l in RL_CURR_JSONL.read_text(encoding="utf-8").splitlines()
        if l.strip() and '"fda_unsolved_physics_boundary"' in l
    ]
    my_test = test_rows[rank::world]
    my_fda99 = fda99_rows[rank::world]

    # ---- PART 1: Stage-2i v5 Checkpoint Peak Sweep + Matched FDA-99 ----
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), torch_dtype=torch.bfloat16, device_map={"": local_rank}, local_files_only=True
    )
    base_model.eval()

    sweep_summaries: Dict[str, Any] = {}
    fda99_summaries: Dict[str, Any] = {}
    model = None
    for idx, (arm_name, lora_path) in enumerate(SWEEP_ARMS):
        if rank == 0:
            print(f"\n[Sweep] === {arm_name} ===", flush=True)
        if model is None:
            model = PeftModel.from_pretrained(base_model, str(lora_path), adapter_name=arm_name, local_files_only=True)
        else:
            model.load_adapter(str(lora_path), adapter_name=arm_name, local_files_only=True)
        model.set_adapter(arm_name)
        model.eval()

        rollouts = rollout_endpoint_batch(
            model, tokenizer, my_test, group_size=1, temperature=0.0, top_p=1.0,
            max_new_tokens=256, rollout_chunk_size=32, device=device,
        )
        scorer = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)
        local_res = []
        for rec, _msgs, precs, _raw in rollouts:
            scorer.allow_external_set = bool(rec.get("allow_external_set", False))
            r = scorer.score_precursor_set(predicted_precursors=precs, target_reactants_smiles=str(rec.get("reactants_smiles") or ""))
            local_res.append({
                "task_id": str(rec.get("task_id") or ""),
                "domain": str(rec.get("domain") or "unknown"),
                "source": str(rec.get("source") or "unknown"),
                "target": str(rec.get("product_smiles") or rec.get("target") or ""),
                "gold": str(rec.get("reactants_smiles") or ""),
                "pred": ".".join(precs),
                "solved": bool(r.topology_match and r.stereo_match),
                "topo_exact": bool(r.topology_match),
                "stereo_exact": bool(r.stereo_match),
                "reward": round(float(r.total_reward), 4),
                "f1": round(float(r.topology_f1), 4),
            })
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, local_res)
        if rank == 0:
            flat = [x for sub in gathered for x in (sub or [])]
            (OUT_DIR / f"preds_{arm_name}.jsonl").write_text("\n".join(json.dumps(x) for x in flat) + "\n", encoding="utf-8")
            sweep_summaries[arm_name] = _summarize(flat)
            print(f"[Sweep] {arm_name}: Exact={sweep_summaries[arm_name]['overall']['exact_solve_pct']}% | F1={sweep_summaries[arm_name]['overall']['mean_f1']}", flush=True)
        dist.barrier()

    # Matched FDA-99 audit on frontier_sft_best and stage2i_v5_r64
    for fda_name, lora_path in [("frontier_sft_best", SFT_LORA), ("stage2i_v5_r64", S2I_DIR / "round-000064")]:
        model.load_adapter(str(lora_path), adapter_name=fda_name, local_files_only=True)
        model.set_adapter(fda_name)
        model.eval()
        f_rolls = rollout_endpoint_batch(
            model, tokenizer, my_fda99, group_size=1, temperature=0.0, top_p=1.0,
            max_new_tokens=256, rollout_chunk_size=16, device=device,
        )
        local_f = []
        for rec, _msgs, precs, _raw in f_rolls:
            tgt = str(rec.get("product_smiles") or rec.get("target") or "")
            aud = _audit_fda99_step(tgt, precs)
            aud.update({"task_id": str(rec.get("task_id") or ""), "target": tgt, "pred": ".".join(precs), "boundary_class": str(rec.get("boundary_class") or "unknown")})
            local_f.append(aud)
        g_f = [None for _ in range(world)]
        dist.all_gather_object(g_f, local_f)
        if rank == 0:
            flat_f = [x for sub in g_f for x in (sub or [])]
            (OUT_DIR / f"fda99_{fda_name}.jsonl").write_text("\n".join(json.dumps(x) for x in flat_f) + "\n", encoding="utf-8")
            nf = max(1, len(flat_f))
            fda99_summaries[fda_name] = {
                "n": len(flat_f),
                "valid_pct": round(100.0 * sum(1 for x in flat_f if x["valid"]) / nf, 2),
                "simplified_pct": round(100.0 * sum(1 for x in flat_f if x["simplified"]) / nf, 2),
                "chiral_pres_pct": round(100.0 * sum(1 for x in flat_f if x["preserves_chiral"]) / nf, 2),
            }
            print(f"[FDA-99] {fda_name}: {fda99_summaries[fda_name]}", flush=True)
        dist.barrier()

    del model, base_model
    torch.cuda.empty_cache()

    # ---- PART 2: Local 8B Open-Weight Baselines on heldout_1228 ----
    open8b_summaries: Dict[str, Any] = {}
    sys_msg = (
        "You are an expert organic chemist performing single-step retrosynthesis (1e- radical, asymmetric R/S, polar E2/SN2, biocatalysis). "
        "Return STRICT JSON ONLY: {\"precursors\": [\"SMILES1\", \"SMILES2\"]}"
    )
    for m_name, m_path in LOCAL_OPEN_8B:
        if rank == 0:
            print(f"\n[Open8B] === {m_name} ({m_path}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(str(m_path), local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        lm = AutoModelForCausalLM.from_pretrained(
            str(m_path), torch_dtype=torch.bfloat16, device_map={"": local_rank}, local_files_only=True
        )
        lm.eval()
        scorer = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)
        local_res = []
        bs = 16
        for start in range(0, len(my_test), bs):
            chunk = my_test[start:start + bs]
            prompts = []
            for rec in chunk:
                tgt = str(rec.get("product_smiles") or rec.get("target") or "")
                dom = str(rec.get("domain") or "")
                src = str(rec.get("source") or "")
                msgs = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"Domain: {dom} ({src})\nTarget SMILES: {tgt}\nReturn STRICT JSON: {{\"precursors\": [...]}}"},
                ]
                try:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompts.append(p_str)
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
            with torch.no_grad():
                out = lm.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for rec, seq in zip(chunk, out):
                raw = tok.decode(seq[in_len:], skip_special_tokens=True)
                precs = _parse_open_llm_precs(raw)
                scorer.allow_external_set = bool(rec.get("allow_external_set", False))
                r = scorer.score_precursor_set(predicted_precursors=precs, target_reactants_smiles=str(rec.get("reactants_smiles") or ""))
                local_res.append({
                    "task_id": str(rec.get("task_id") or ""),
                    "domain": str(rec.get("domain") or "unknown"),
                    "source": str(rec.get("source") or "unknown"),
                    "target": str(rec.get("product_smiles") or rec.get("target") or ""),
                    "gold": str(rec.get("reactants_smiles") or ""),
                    "pred": ".".join(precs),
                    "valid_pred": bool(precs) and all(Chem.MolFromSmiles(s) is not None for s in precs),
                    "solved": bool(r.topology_match and r.stereo_match),
                    "topo_exact": bool(r.topology_match),
                    "stereo_exact": bool(r.stereo_match),
                    "reward": round(float(r.total_reward), 4),
                    "f1": round(float(r.topology_f1), 4),
                })
        g_o = [None for _ in range(world)]
        dist.all_gather_object(g_o, local_res)
        if rank == 0:
            flat_o = [x for sub in g_o for x in (sub or [])]
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", m_name)
            (OUT_DIR / f"preds_{safe}.jsonl").write_text("\n".join(json.dumps(x) for x in flat_o) + "\n", encoding="utf-8")
            open8b_summaries[m_name] = _summarize(flat_o)
            print(f"[Open8B] {m_name}: Exact={open8b_summaries[m_name]['overall']['exact_solve_pct']}% | F1={open8b_summaries[m_name]['overall']['mean_f1']}", flush=True)
        del lm
        torch.cuda.empty_cache()
        dist.barrier()

    if rank == 0:
        final = {"stage2i_sweep": sweep_summaries, "fda99_matched": fda99_summaries, "local_open_8b": open8b_summaries}
        (OUT_DIR / "fig5_sweep_and_open8b_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
        print("\n[ALL DONE] Saved summary to", OUT_DIR / "fig5_sweep_and_open8b_summary.json", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
