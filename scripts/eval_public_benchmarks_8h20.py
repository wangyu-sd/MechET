"""8xH20 streaming public-benchmark multi-step retrosynthesis evaluator.

Reuses the exact pinned 8xH20 native_engine + online PR18 bidirectional scorer
role partition (rank 0 coordinator, ranks 1..6 actor GPUs, rank 7 scorer GPU)
to evaluate multiple checkpoints & public test benchmarks sequentially in a
single 8xH20 Taiji job with full multi-step search budget (no 64-request cutoff).
"""
import argparse
from collections import Counter
from datetime import timedelta
import json
import os
from pathlib import Path
import time


def _load_public_targets(path: Path) -> list[dict]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text())
        if isinstance(raw, dict):
            records = raw.get("targets") or raw.get("records") or raw.get("rows") or []
        else:
            records = raw
    else:
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out = []
    for idx, rec in enumerate(records):
        tid = str(rec.get("task_id") or rec.get("id") or rec.get("source_id") or f"target_{idx:05d}")
        smi = str(rec.get("target") or rec.get("product_unmapped") or rec.get("smiles") or rec.get("canonical_smiles") or "").strip()
        if not smi:
            raise ValueError(f"Missing target SMILES in {path} row {idx}: {rec}")
        out.append({"task_id": tid, "target": smi})
    return out


def _load_stock(path: Path) -> set[str]:
    return {line.strip().split()[0] for line in path.read_text().splitlines() if line.strip()}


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
    from mechet.external_route_rl import HiddenRouteReward
    from mechet.external_route_validation import summarize_validation, validation_outcomes
    from mechet.route_distributed_collection import collect_distributed_round
    from mechet.route_failure_policy import reward_kwargs
    from mechet.route_precision import configure_precision
    from mechet.route_role_pipeline import cpu_profile, load_train_index
    from mechet.route_training_contract import atomic_json
    from scripts.calibrate_adaptive_pr18 import read_calibration

    raw_cfg = json.loads(args.base_contract.read_text())
    manifest = json.loads(args.manifest.read_text())
    cfg = dict(raw_cfg)
    if manifest.get("eval_fast_8h20", False):
        # Saturate all 7 actor H20 GPUs (rank 0 no longer sits idle as a dummy learner)
        # + raise vLLM max_num_seqs (64->192), dispatch token cap (131K->512K),
        # worker concurrency (64->128/rank), and remove Ceph fsync stalls on eval journals.
        cfg["role_partition"] = {"actors": [0, 1, 2, 3, 4, 5, 6], "learner": 0, "scorers": [7]}
        cfg["generation_batch_size"] = int(manifest.get("generation_batch_size", 192))
        cfg["executor_workers_per_rank"] = int(manifest.get("executor_workers_per_rank", 128))
        cfg["eval_fast_no_fsync"] = True
        vr = dict(cfg["vllm_runtime"])
        vr["max_num_batched_tokens"] = int(manifest.get("max_num_batched_tokens", 65536))
        vr["gpu_memory_utilization"] = float(manifest.get("gpu_memory_utilization", 0.75))
        cfg["vllm_runtime"] = vr
        acc = dict(cfg["acceleration"])
        acc["dispatch_max_estimated_tokens"] = int(manifest.get("dispatch_max_estimated_tokens", 524288))
        acc["dispatch_max_prefill_tokens"] = int(manifest.get("dispatch_max_prefill_tokens", 65536))
        acc["dispatch_max_pending"] = int(manifest.get("dispatch_max_pending", 8192))
        cfg["acceleration"] = acc
    roles = cfg["role_partition"]
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(seconds=raw_cfg.get("collective_timeout_seconds", 3600)))

    cfg["_sha"] = file_sha(args.base_contract)
    nonce = [f"{time.time_ns()}-{os.getpid()}" if rank == 0 else None]
    dist.broadcast_object_list(nonce, src=0)
    cfg["_startup_nonce"] = nonce[0]
    cfg["_adaptive_calibration"] = read_calibration(cfg)
    cfg["output_dir"] = str(args.out_dir)
    cfg["_effective_policy_precision"] = configure_precision(cfg)
    transformers.utils.logging.disable_progress_bar()
    torch.set_num_threads(cfg.get("cpu_threads_per_rank", 4))

    if manifest.get("eval_fast_8h20", False):
        cfg["executor_workers_per_rank"] = int(manifest.get("executor_workers_per_rank", 128))
    else:
        cpu = cpu_profile(world, cfg.get("executor_workers_per_rank", 64))
        cfg["executor_workers_per_rank"] = cpu["workers_per_rank"]
    cfg["_train_index_ram"] = load_train_index(cfg["train_finish_index"])
    cfg["single_role_learner"] = True

    from mechet.qwen35_protocol import OFFICIAL_REVISION
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_path"], revision=OFFICIAL_REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg["pad_token_id"] = int(tokenizer.pad_token_id)

    arms = manifest["arms"]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    import sqlite3
    from mechet.route_training_contract import chemical_identity

    def _build_public_sqlite(db_path: Path, target_rows: list[dict]):
        if db_path.exists():
            db_path.unlink()
        con = sqlite3.connect(str(db_path))
        con.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, target TEXT, split TEXT, reference_steps INTEGER)")
        con.execute("CREATE TABLE edges (task_id TEXT, signature TEXT)")
        con.executemany(
            "INSERT INTO tasks (id, target, split, reference_steps) VALUES (?, ?, 'validation', 1)",
            [(r["task_id"], chemical_identity(r["target"])) for r in target_rows],
        )
        con.commit()
        con.close()

    generates = rank in roles["actors"]
    if generates and cfg.get("inference_backend", "hf") == "vllm":
        from mechet.route_vllm_backend import start_vllm_process
        start_vllm_process(cfg)
    dist.barrier()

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
        n_rollouts = int(arm.get("rollouts_per_target", 1))
        if n_rollouts > 1:
            rows = []
            for r in raw_rows:
                for b in range(n_rollouts):
                    rows.append({"task_id": f"{r['task_id']}__b{b:02d}", "target": r["target"]})
        else:
            rows = raw_rows
        stock = _load_stock(Path(arm["stock_path"]))
        ids = [r["task_id"] for r in rows]
        ckpt_dir = str(Path(arm["checkpoint"]).resolve())
        adapter_file = Path(ckpt_dir) / "adapter_model.safetensors"
        actor_sha = file_sha(adapter_file) if adapter_file.exists() else signature(ckpt_dir)

        stepwise = dict(cfg["stepwise"])
        stepwise.update(
            seed=int(arm.get("seed", 17)),
            max_slates=int(arm.get("max_slates", 128)),
            max_extra_requests=int(arm.get("max_extra_requests", 40)),
            max_backtracks=int(arm.get("max_backtracks", 16)),
            temperature=float(arm.get("temperature", 0.85)),
        )
        for opt_k in ("max_macro_reactions", "max_cot_slates", "rescue_empty_slate_k"):
            if opt_k in arm and arm[opt_k] is not None:
                stepwise[opt_k] = int(arm[opt_k])
        eval_cfg = dict(
            cfg,
            dataset=str(arm_dir),
            seed=int(arm.get("seed", 17)),
            stepwise=stepwise,
            _rollout_adapter_path=ckpt_dir,
            _validation_rng_namespace=f"nmi_public_{label}_seed{stepwise['seed']}",
        )
        if rank == 0:
            print(
                f"[{arm_idx+1}/{len(arms)}] START {label}: N={len(rows)}, stock={len(stock)}, "
                f"max_slates={stepwise['max_slates']}, max_backtracks={stepwise['max_backtracks']}, "
                f"T={stepwise['temperature']}, ckpt={ckpt_dir}",
                flush=True,
            )

        t0 = time.monotonic()
        arm_dir.mkdir(parents=True, exist_ok=True)
        public_db = arm_dir / "references.sqlite"
        if rank == 0:
            _build_public_sqlite(public_db, rows)
        dist.barrier()

        n_rounds = max(1, int(arm.get("shared_subtree_rounds", 1)))
        if n_rounds > 1 and n_rollouts >= n_rounds:
            from mechet.route_shared_cache import extract_proven_subtrees, stitch_cached_subtrees

            per_round = (n_rollouts + n_rounds - 1) // n_rounds
            proven_subtrees = {}
            groups = []
            for r_idx in range(n_rounds):
                b_lo = r_idx * per_round
                b_hi = min(n_rollouts, (r_idx + 1) * per_round)
                if b_lo >= b_hi:
                    break
                round_rows = [
                    {"task_id": f"{r['task_id']}__b{b:02d}", "target": r["target"]}
                    for r in raw_rows
                    for b in range(b_lo, b_hi)
                ]
                eff_stock = stock | set(proven_subtrees.keys()) if proven_subtrees else stock
                if rank == 0:
                    print(
                        f"  [{label}] Round {r_idx+1}/{n_rounds} (b={b_lo}..{b_hi-1}, "
                        f"cached_intermediates={len(proven_subtrees)})",
                        flush=True,
                    )
                with HiddenRouteReward(
                    public_db,
                    eff_stock,
                    split="validation",
                    partial_weight=cfg["partial_reward_weight"],
                    **reward_kwargs(eval_cfg),
                ) as oracle:
                    round_groups = collect_distributed_round(
                        round_rows,
                        eff_stock,
                        [],
                        None,
                        tokenizer,
                        eval_cfg,
                        arm_dir,
                        f"nmipublic_{label}_r{r_idx}:{actor_sha}",
                        oracle,
                    )
                stitched_round = []
                for g in round_groups:
                    rep = g[0]
                    if proven_subtrees:
                        new_rep = stitch_cached_subtrees(rep, proven_subtrees, stock)
                        if new_rep.get("stitched_from_shared_cache"):
                            g = [new_rep]
                            # Persist stitched original-stock route back to disk for ChemCensor/FlowER
                            uid = str(new_rep.get("uid") or new_rep.get("task_id") or "")
                            for cand_path in (
                                arm_dir / "groups" / uid / "scored_group.json",
                                arm_dir / "groups" / str(new_rep.get("task_id") or "") / "scored_group.json",
                            ):
                                if cand_path.exists():
                                    atomic_json(cand_path, g)
                                    break
                    stitched_round.append(g)
                groups.extend(stitched_round)
                # Gather closed reports across ranks to update shared subtree cache for next round
                if r_idx + 1 < n_rounds:
                    local_closed = [g[0] for g in stitched_round if g[0].get("reactions")]
                    gathered = [None] * world
                    dist.all_gather_object(gathered, local_closed)
                    if rank == 0:
                        flat_closed = [rep for shard in gathered for rep in shard]
                        proven_subtrees = extract_proven_subtrees(flat_closed, stock, proven_subtrees)
                    bcast_cache = [proven_subtrees if rank == 0 else None]
                    dist.broadcast_object_list(bcast_cache, src=0)
                    proven_subtrees = bcast_cache[0]
        else:
            with HiddenRouteReward(
                public_db,
                stock,
                split="validation",
                partial_weight=cfg["partial_reward_weight"],
                **reward_kwargs(eval_cfg),
            ) as oracle:
                groups = collect_distributed_round(
                    rows,
                    stock,
                    [],
                    None,
                    tokenizer,
                    eval_cfg,
                    arm_dir,
                    f"nmipublic_{label}:{actor_sha}",
                    oracle,
                )

        byid = {r["task_id"]: r for r in rows}
        own = []
        for group in groups:
            report = group[0]
            outcome = validation_outcomes([byid[report["task_id"]]], [group], 1)[0]
            slates = report["stepwise"]["slates"]
            outcome.update(
                model_decision_requests=sum(len(s["candidates"]) for s in slates),
                backtracks=report["stepwise"]["backtracks"],
                numeric_teacher_scores=sum(
                    c["teacher_score"] is not None and c["duplicate_of"] is None
                    for slate in slates
                    for c in slate["candidates"]
                ),
            )
            own.append(outcome)

        shards = [None] * world
        dist.all_gather_object(shards, own)
        if rank == 0:
            outcomes = sorted((row for shard in shards for row in shard), key=lambda r: r["task_id"])
            summary = summarize_validation(ids, outcomes, 1)
            pass_at_k = {}
            if n_rollouts > 1:
                by_base = {}
                for o in outcomes:
                    base_id, b_str = o["task_id"].rsplit("__b", 1)
                    by_base.setdefault(base_id, {})[int(b_str)] = o
                for k in (1, 2, 4, 8, 16, 32):
                    if k > n_rollouts:
                        continue
                    solved_k = sum(
                        1
                        for d_map in by_base.values()
                        if any(
                            d_map[b]["native_stock_closed"] and not d_map[b]["already_stock"]
                            for b in range(k)
                            if b in d_map
                        )
                    )
                    pass_at_k[f"pass@{k}"] = solved_k
            summary.update(
                label=label,
                split_role="public_test",
                num_unique_targets=len(raw_rows),
                rollouts_per_target=n_rollouts,
                pass_at_k=pass_at_k,
                checkpoint=ckpt_dir,
                actor_sha256=actor_sha,
                targets_path=str(arm["targets_path"]),
                stock_path=str(arm["stock_path"]),
                search=stepwise,
                elapsed_seconds=round(time.monotonic() - t0, 2),
                rescued_roots=sum(
                    bool(r["backtracks"] and r["native_stock_closed"] and not r["already_stock"])
                    for r in outcomes
                ),
                backtrack_histogram=dict(Counter(str(r["backtracks"]) for r in outcomes)),
            )
            atomic_json(arm_dir / "root_outcomes.json", outcomes)
            atomic_json(summary_path, summary)
            all_summaries.append(summary)
            print(
                f"[{arm_idx+1}/{len(arms)}] DONE {label} ({summary['elapsed_seconds']}s): "
                f"pass_at_k={pass_at_k} | raw_closed={summary['native_stock_closed_roots']}/{summary['denominator']}, "
                f"censored={summary['censored_roots']}, rescued={summary['rescued_roots']}",
                flush=True,
            )
        dist.barrier()

    if rank == 0:
        atomic_json(out_dir / "all_arms_summary.json", {"arms": all_summaries})
        print(f"ALL {len(arms)} PUBLIC ARMS COMPLETE -> {out_dir / 'all_arms_summary.json'}", flush=True)
    if "_vllm_process" in cfg:
        cfg["_vllm_process"].close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
