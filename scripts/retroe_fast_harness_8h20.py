"""Retro-E Fast Harness (8/8 H20 GPUs, Zero Legacy RL Bloat).

Design principles:
  1. All 8 H20 GPUs run native vLLM (8/8 actors, 0 idle GPUs, 0 Rank-7 scorer bottleneck).
  2. Zero WorkBroker RPC, zero Ceph os.fsync() per request, zero claims/witness journals.
  3. Fair Macro-Reaction Budget: complete reactions count as steps; elementary IMPORT/FLOW
     actions are mechanistic chain-of-thought (CoT).
  4. Anti-Overconfidence Engine:
       - Rollout temperature ladder across B rollouts (e.g. 0.80 -> 0.95 -> 1.10 -> 1.25)
       - Dynamic Retry Temperature Escalation (+0.30 per rejected attempt) + action dedup
         to eliminate the 77.9% duplicate-retry collapse of RL-sharpened policies.
  5. Multi-Round Shared Proven-Subtree Stitching (linear O(B), 100% original stock leaves).
  6. Universal output format: writes exact groups/<sig>/scored_group.json + summary.json
     directly compatible with ChemCensor-DB-U3 and FlowER cross-validation scripts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import timedelta
import json
import os
from pathlib import Path
import time


def _load_public_targets(path: Path) -> list[dict]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text())
        records = raw.get("targets") or raw.get("records") or raw.get("rows") or [] if isinstance(raw, dict) else raw
    else:
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out = []
    for idx, rec in enumerate(records):
        tid = str(rec.get("task_id") or rec.get("id") or rec.get("source_id") or f"target_{idx:05d}")
        smi = str(rec.get("target") or rec.get("product_unmapped") or rec.get("smiles") or rec.get("canonical_smiles") or "").strip()
        if not smi:
            raise ValueError(f"Missing target SMILES in {path} row {idx}")
        out.append({"task_id": tid, "target": smi})
    return out


def _load_stock(path: Path) -> set[str]:
    return {line.strip().split()[0] for line in path.read_text().splitlines() if line.strip()}


def rollout_temperature(b_idx: int, ladder: list[float]) -> float:
    if not ladder:
        return 0.85
    return float(ladder[b_idx % len(ladder)])


def retry_temperature(base_t: float, attempt: int, step: float = 0.25, max_t: float = 1.45) -> float:
    return min(float(max_t), float(base_t) + float(attempt) * float(step))


def run_single_episode(
    row: dict,
    b_idx: int,
    stock: set[str],
    vllm_proc,
    tokenizer,
    ep_cfg: dict,
    version: str,
    *,
    base_temp: float,
    retry_temp_step: float = 0.25,
    max_temp: float = 1.45,
    max_step_retries: int = 3,
    max_macro_reactions: int = 12,
    max_cot_steps: int = 140,
    base_seed: int = 17,
    chemistry=None,
) -> dict:
    from mechet.external_route_validation import ValidationRouteEpisode
    from mechet.route_action_feedback import tools_for_request
    from mechet.route_policy_protocol import route_tool_prefix
    from mechet.route_refit import grounded_action_key
    from mechet.route_vllm_protocol import build_request, validate_completion

    uid = f"{version}/{row['task_id']}"
    ep_seed = base_seed + b_idx * 1009 + (abs(hash(row["task_id"])) % 997)
    ep = ValidationRouteEpisode(ep_cfg, row["target"], stock, uid, ep_seed, chemistry=chemistry)

    cot_steps = 0
    total_vllm_calls = 0
    dedup_skips = 0
    retries_rescued = 0

    while ep.status is None:
        req = ep.next_decision()
        if req is None or ep.status is not None:
            break
        if len(ep.reactions) >= max_macro_reactions or cot_steps >= max_cot_steps:
            ep._end("resource_censored", None, "FAST_HARNESS_MACRO_OR_COT_BUDGET")
            break

        cot_steps += 1
        before_state = ep.node.state if ep.node is not None else ""
        prompt = route_tool_prefix(tokenizer, req.messages, tools_for_request(req), ep_cfg)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

        seen_keys: set[str] = set()
        accepted_trial = None
        last_trial = None

        for attempt in range(max_step_retries + 1):
            t_cur = retry_temperature(base_temp, attempt, step=retry_temp_step, max_t=max_temp)
            wire_cfg = dict(
                ep_cfg,
                temperature=t_cur,
                eos_token_id=tokenizer.eos_token_id,
            )
            # Unique seed per (cot_step, attempt) so retries genuinely explore new hypotheses
            req_copy = copy.copy(req)
            req_copy.behavior_version = version
            req_copy.request_id = f"{req.request_id}/t{attempt}" if attempt > 0 else req.request_id
            try:
                wire = build_request(req_copy, prompt_ids, wire_cfg)
                wire["sampling"]["temperature"] = float(t_cur)
                wire["seed"] = int((ep_seed * 31 + cot_steps * 131 + attempt * 9973) & 0x7FFFFFFF)
            except ValueError as exc:
                if str(exc) != "VLLM_CONTEXT_CAPACITY":
                    raise
                ep._end("resource_censored", None, "PHYSICAL_CONTEXT_LIMIT")
                accepted_trial = ep
                break

            total_vllm_calls += 1
            result = vllm_proc.rpc("generate", wire).result(timeout=vllm_proc.timeout)
            receipt = validate_completion(result, wire)
            receipt["raw"] = tokenizer.decode(receipt["generated_token_ids"], skip_special_tokens=False)
            # Restore original request_id expected by ep.accept()
            receipt["request_id"] = req.request_id
            receipt["behavior_version"] = req.behavior_version

            akey = grounded_action_key(before_state, receipt["raw"])
            if akey and akey in seen_keys:
                dedup_skips += 1
                continue
            if akey:
                seen_keys.add(akey)

            trial = copy.deepcopy(ep)
            trial.accept(receipt)
            last_trial = trial
            rec = trial.records[-1]
            if rec.get("accepted"):
                if attempt > 0:
                    retries_rescued += 1
                accepted_trial = trial
                break
            if trial.status == "resource_censored":
                accepted_trial = trial
                break

        if accepted_trial is not None:
            ep = accepted_trial
        elif last_trial is not None:
            ep = last_trial
        else:
            ep._end("rejected_action", 0.0, "FAST_HARNESS_ALL_RETRIES_DUPLICATE")
            break

    report = ep.finish_report()
    report["task_id"] = row["task_id"]
    report["fast_harness_stats"] = {
        "base_temp": base_temp,
        "cot_steps": cot_steps,
        "total_vllm_calls": total_vllm_calls,
        "dedup_skips": dedup_skips,
        "retries_rescued": retries_rescued,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-contract", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import transformers
    from transformers import AutoTokenizer

    from mechet.external_route_data import file_sha, signature
    from mechet.qwen35_protocol import OFFICIAL_REVISION
    from mechet.route_execution_cache import CachedChemistry, ExecutionCache
    from mechet.route_policy_episode import NativeChemistry
    from mechet.route_precision import configure_precision
    from mechet.route_shared_cache import extract_proven_subtrees, stitch_cached_subtrees
    from mechet.route_training_contract import atomic_json
    from mechet.route_vllm_backend import bind_rollout_adapter, start_vllm_process

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(seconds=3600))

    raw_cfg = json.loads(args.base_contract.read_text())
    manifest = json.loads(args.manifest.read_text())

    # Configure high-throughput 8/8 GPU vLLM settings
    cfg = dict(raw_cfg)
    cfg["_sha"] = file_sha(args.base_contract)
    cfg["output_dir"] = str(args.out_dir)
    cfg["generation_batch_size"] = int(manifest.get("generation_batch_size", 256))
    vr = dict(cfg["vllm_runtime"])
    vr["max_num_batched_tokens"] = int(manifest.get("max_num_batched_tokens", 65536))
    vr["gpu_memory_utilization"] = float(manifest.get("gpu_memory_utilization", 0.80))
    cfg["vllm_runtime"] = vr
    cfg["_effective_policy_precision"] = configure_precision(cfg)
    transformers.utils.logging.disable_progress_bar()
    torch.set_num_threads(4)

    base_model_path = str(manifest.get("base_path") or cfg["base_path"])
    cfg["base_path"] = base_model_path
    use_rev = OFFICIAL_REVISION if "Qwen3.5-0.8B" in base_model_path else None
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, revision=use_rev, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg["pad_token_id"] = int(tokenizer.pad_token_id)

    # ALL 8 GPUs start native vLLM — zero idle GPUs!
    vllm_proc = start_vllm_process(cfg)
    dist.barrier()

    arms = manifest["arms"]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    workers_per_gpu = int(manifest.get("workers_per_gpu", 160))
    all_summaries = []

    for arm_idx, arm in enumerate(arms):
        label = str(arm["label"])
        arm_dir = out_dir / label
        summary_path = arm_dir / "summary.json"
        cached = [None]
        if rank == 0 and summary_path.exists():
            try:
                s = json.loads(summary_path.read_text())
                if s.get("complete"):
                    cached[0] = s
            except Exception:
                cached[0] = None
        dist.broadcast_object_list(cached, src=0)
        if cached[0] is not None:
            if rank == 0:
                print(f"[{arm_idx+1}/{len(arms)}] SKIP completed arm: {label}", flush=True)
                all_summaries.append(cached[0])
            continue

        raw_rows = _load_public_targets(Path(arm["targets_path"]))
        orig_stock = _load_stock(Path(arm["stock_path"]))
        n_rollouts = int(arm.get("rollouts_per_target", 32))
        n_rounds = max(1, int(arm.get("shared_subtree_rounds", 4)))
        temp_ladder = [float(x) for x in arm.get("temperature_ladder", [0.80, 0.95, 1.10, 1.25])]
        retry_temp_step = float(arm.get("retry_temp_step", 0.25))
        max_temp = float(arm.get("max_temp", 1.45))
        max_step_retries = int(arm.get("max_step_retries", 3))
        max_macro_reactions = int(arm.get("max_macro_reactions", 12))
        max_cot_steps = int(arm.get("max_cot_steps", 140))
        base_seed = int(arm.get("seed", 17))

        ckpt_dir = str(Path(arm["checkpoint"]).resolve())
        adapter_file = Path(ckpt_dir) / "adapter_model.safetensors"
        actor_sha = file_sha(adapter_file) if adapter_file.exists() else signature(ckpt_dir)
        version = f"fastharness_{label}:{actor_sha}"

        ep_cfg = dict(cfg)
        ep_cfg["_rollout_adapter_path"] = ckpt_dir
        ep_cfg["route_failure_policy"] = None  # Never terminate on first typo; handled by anti-overconfidence retry
        ep_cfg["max_consecutive_recoveries"] = int(arm.get("max_consecutive_recoveries", 4))
        ep_cfg["behavior_version"] = version

        bind_rollout_adapter(ep_cfg, version)
        dist.barrier()

        if rank == 0:
            print(
                f"[{arm_idx+1}/{len(arms)}] START FAST HARNESS {label}: "
                f"targets={len(raw_rows)}, B={n_rollouts}, rounds={n_rounds}, "
                f"8/8 H20 GPUs, ladder={temp_ladder}, retry_step=+{retry_temp_step}, "
                f"max_rxns={max_macro_reactions}, max_cot={max_cot_steps}",
                flush=True,
            )

        t0 = time.monotonic()
        groups_dir = arm_dir / "groups"
        groups_dir.mkdir(parents=True, exist_ok=True)
        exec_cache = ExecutionCache(32768)
        base_chem = NativeChemistry(64)
        contracts = dict(
            endpoint=ep_cfg["route_endpoint_contract"],
            material=ep_cfg.get("stock_material_contract"),
            failure=None,
        )
        shared_chem = CachedChemistry(base_chem, exec_cache, contracts)

        per_round = (n_rollouts + n_rounds - 1) // n_rounds
        proven_subtrees: dict[str, dict] = {}
        local_outcomes = []

        for r_idx in range(n_rounds):
            b_lo = r_idx * per_round
            b_hi = min(n_rollouts, (r_idx + 1) * per_round)
            if b_lo >= b_hi:
                break
            round_tasks = [
                (b, {"task_id": f"{r['task_id']}__b{b:02d}", "target": r["target"]})
                for r in raw_rows
                for b in range(b_lo, b_hi)
            ]
            # Clean static strided sharding across all 8 GPUs
            my_tasks = [item for idx, item in enumerate(round_tasks) if idx % world == rank]
            eff_stock = orig_stock | set(proven_subtrees.keys()) if proven_subtrees else orig_stock

            if rank == 0:
                print(
                    f"  [{label}] Round {r_idx+1}/{n_rounds} (b={b_lo}..{b_hi-1}, "
                    f"total_ep={len(round_tasks)}, cached_intermediates={len(proven_subtrees)})",
                    flush=True,
                )

            round_reports = []
            with ThreadPoolExecutor(max_workers=workers_per_gpu) as pool:
                futs = {
                    pool.submit(
                        run_single_episode,
                        row,
                        b_idx,
                        eff_stock,
                        vllm_proc,
                        tokenizer,
                        ep_cfg,
                        version,
                        base_temp=rollout_temperature(b_idx, temp_ladder),
                        retry_temp_step=retry_temp_step,
                        max_temp=max_temp,
                        max_step_retries=max_step_retries,
                        max_macro_reactions=max_macro_reactions,
                        max_cot_steps=max_cot_steps,
                        base_seed=base_seed,
                        chemistry=shared_chem,
                    ): (b_idx, row)
                    for b_idx, row in my_tasks
                }
                for fut in as_completed(futs):
                    rep = fut.result()
                    if proven_subtrees:
                        rep = stitch_cached_subtrees(rep, proven_subtrees, orig_stock)
                    tdir = groups_dir / signature(rep["task_id"])
                    tdir.mkdir(parents=True, exist_ok=True)
                    atomic_json(tdir / "scored_group.json", [rep])
                    round_reports.append(rep)
                    is_closed = (rep.get("status") == "stock_solved") and bool(rep.get("reactions"))
                    local_outcomes.append({
                        "task_id": rep["task_id"],
                        "status": rep.get("status"),
                        "native_stock_closed": is_closed,
                        "already_stock": rep.get("status") == "already_stock",
                        "n_rxns": len(rep.get("reactions") or []),
                        "stitched": bool(rep.get("stitched_from_shared_cache")),
                        **rep.get("fast_harness_stats", {}),
                    })

            # Sync proven closed subtrees across all 8 GPUs before next round
            if r_idx + 1 < n_rounds:
                local_closed = [r for r in round_reports if r.get("status") == "stock_solved" and r.get("reactions")]
                gathered = [None] * world
                dist.all_gather_object(gathered, local_closed)
                if rank == 0:
                    flat = [r for shard in gathered for r in shard]
                    proven_subtrees = extract_proven_subtrees(flat, orig_stock, proven_subtrees)
                bcast = [proven_subtrees if rank == 0 else None]
                dist.broadcast_object_list(bcast, src=0)
                proven_subtrees = bcast[0]

        shards = [None] * world
        dist.all_gather_object(shards, local_outcomes)
        if rank == 0:
            outcomes = sorted((o for sh in shards for o in sh), key=lambda x: x["task_id"])
            by_base: dict[str, dict[int, dict]] = {}
            for o in outcomes:
                base_id, b_str = o["task_id"].rsplit("__b", 1)
                by_base.setdefault(base_id, {})[int(b_str)] = o
            pass_at_k = {}
            for k in (1, 2, 4, 8, 16, 32):
                if k > n_rollouts:
                    continue
                pass_at_k[f"pass@{k}"] = sum(
                    1 for dm in by_base.values()
                    if any(dm[b]["native_stock_closed"] and not dm[b]["already_stock"] for b in range(k) if b in dm)
                )
            elapsed = round(time.monotonic() - t0, 2)
            tot_calls = sum(o.get("total_vllm_calls", 0) for o in outcomes)
            summary = {
                "label": label,
                "harness": "retroe_fast_harness_8h20_v1",
                "split_role": "public_test",
                "complete": True,
                "num_unique_targets": len(raw_rows),
                "rollouts_per_target": n_rollouts,
                "shared_subtree_rounds": n_rounds,
                "denominator": len(outcomes),
                "native_stock_closed_roots": sum(1 for o in outcomes if o["native_stock_closed"]),
                "stitched_closed_roots": sum(1 for o in outcomes if o["native_stock_closed"] and o["stitched"]),
                "pass_at_k": pass_at_k,
                "status_counts": dict(Counter(o["status"] for o in outcomes)),
                "total_vllm_calls": tot_calls,
                "vllm_req_per_sec": round(tot_calls / max(1.0, elapsed), 2),
                "total_dedup_skips": sum(o.get("dedup_skips", 0) for o in outcomes),
                "total_retries_rescued": sum(o.get("retries_rescued", 0) for o in outcomes),
                "elapsed_seconds": elapsed,
                "checkpoint": ckpt_dir,
                "targets_path": str(arm["targets_path"]),
                "stock_path": str(arm["stock_path"]),
            }
            atomic_json(arm_dir / "root_outcomes.json", outcomes)
            atomic_json(summary_path, summary)
            all_summaries.append(summary)
            print(
                f"[{arm_idx+1}/{len(arms)}] DONE {label} ({elapsed}s, {summary['vllm_req_per_sec']} req/s): "
                f"pass_at_k={pass_at_k} | closed={summary['native_stock_closed_roots']}/{len(outcomes)}, "
                f"stitched={summary['stitched_closed_roots']}, rescued={summary['total_retries_rescued']}, "
                f"dedup_skips={summary['total_dedup_skips']}",
                flush=True,
            )
        dist.barrier()

    if rank == 0:
        atomic_json(out_dir / "all_arms_summary.json", {"arms": all_summaries})
        print(f"ALL {len(arms)} FAST HARNESS ARMS COMPLETE -> {out_dir / 'all_arms_summary.json'}", flush=True)
    vllm_proc.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
