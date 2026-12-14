"""Bind the new arm and evaluate both actors with the same online K4 policy."""
from collections import Counter
import json
from pathlib import Path
import time

from .external_route_data import file_sha, signature
from .route_joint_schedule import ACTOR_SHA, TRAIN_SHA, VALID_SHA


def verify_stepwise(cfg):
    population = cfg["step_budget"]
    spec, teacher = cfg["stepwise"], cfg["stepwise_teacher"]
    if (cfg["parent_sha256"] != ACTOR_SHA or cfg["products_per_round"] != 32
            or cfg["validation_targets"] != 512 or cfg["world_size"] != 4 or cfg["gpu_name"] != "H20"
            or cfg["epochs"] != 1 or cfg["candidates"] != 4 or cfg["inference_backend"] != "vllm"
            or any(k in cfg for k in ("refit", "joint_forward", "distill_source", "initial_baseline"))
            or file_sha(population["roots"]) != TRAIN_SHA or file_sha(population["valid"]) != VALID_SHA
            or spec["max_backtracks"] <= 0 or spec["max_slates"] <= 0
            or not 0 < spec["epsilon"] < 1 or spec["temperature"] <= 0):
        raise ValueError("frozen K4 training protocol changed")
    protocol = teacher["protocol"]
    config = json.loads(Path(teacher["teacher_config"]).read_bytes())
    if (protocol["kind"] != "crn_jepa_pr18_forward_action_v1"
            or file_sha(teacher["teacher_script"]) != protocol["script_sha256"]
            or file_sha(teacher["teacher_config"]) != protocol["config_sha256"]
            or cfg["files_sha256"].get(config["checkpoint"]) != protocol["weights_sha256"]):
        raise ValueError("online CRN-JEPA teacher identity changed")


def validate_stepwise(rows, stock, protected, actor, tokenizer, cfg, root, step, actor_sha):
    import torch.distributed as dist
    from .external_route_rl import HiddenRouteReward
    from .external_route_validation import validation_outcomes, summarize_validation
    from .route_distributed_collection import collect_distributed_round
    from .route_failure_policy import reward_kwargs
    from .route_training_contract import atomic_json

    rank = dist.get_rank()
    ids = [row["task_id"] for row in rows]
    adaptive = bool(cfg.get("adaptive_population"))
    condition = "adaptive-finish" if adaptive else "stepwise-k4"
    directory = root / f"validation-{condition}" / f"checkpoint-{step:06d}"
    binding = dict(checkpoint_round=step, actor_sha256=actor_sha, contract_sha256=cfg["_sha"],
                   task_ids_sha256=signature(ids), search=cfg["stepwise"])
    cached = [None]
    if rank == 0 and (directory / "summary.json").exists():
        cached[0] = json.loads((directory / "summary.json").read_text())
    dist.broadcast_object_list(cached, src=0)
    if cached[0]:
        if cached[0]["binding"] != binding or not cached[0]["complete"]:
            raise ValueError("K4 validation receipt changed")
        return cached[0]
    evaluation = dict(cfg, seed=17, stepwise=dict(cfg["stepwise"], seed=17),
                      _validation_rng_namespace=f"pr116_{condition}_online_pr18_seed17")
    database = Path(cfg["dataset"]) / "references.sqlite"
    before = time.monotonic()
    with HiddenRouteReward(database, stock, split="validation", partial_weight=cfg["partial_reward_weight"],
                           **reward_kwargs(cfg)) as oracle:
        groups = collect_distributed_round(rows, stock, protected, actor, tokenizer, evaluation,
                                           directory, f"k4validation{step:06d}:{actor_sha}", oracle)
    byid = {row["task_id"]: row for row in rows}
    own = []
    for group in groups:
        report = group[0]
        outcome = validation_outcomes([byid[report["task_id"]]], [group], 1)[0]
        slates = report["stepwise"]["slates"]
        outcome.update(model_decision_requests=sum(len(s["candidates"]) for s in slates),
                       backtracks=report["stepwise"]["backtracks"],
                       numeric_teacher_scores=sum(c["teacher_score"] is not None and c["duplicate_of"] is None
                           for slate in slates for c in slate["candidates"]))
        own.append(outcome)
    shards = [None] * dist.get_world_size()
    dist.all_gather_object(shards, own)
    control = [None, None]
    if rank == 0:
        try:
            outcomes = sorted((row for shard in shards for row in shard), key=lambda row: row["task_id"])
            summary = summarize_validation(ids, outcomes, 1)
            if not summary["complete"]:
                raise ValueError("full K4 validation denominator missing")
            summary["verified_closed_per_target"] = summary.pop("verified_closed_at_4_lower_bound")
            summary.update(binding=binding, candidate_slate_size_max=4, adaptive=adaptive,
                           elapsed_seconds=time.monotonic()-before,
                           teacher_scores=sum(row["numeric_teacher_scores"] for row in outcomes),
                           rescued_roots=sum(bool(row["backtracks"] and row["native_stock_closed"]
                                                  and not row["already_stock"]) for row in outcomes),
                           backtrack_histogram=dict(Counter(str(row["backtracks"]) for row in outcomes)))
            atomic_json(directory/"root_outcomes.json", outcomes)
            atomic_json(directory/"summary.json", summary)
            if cfg.get("role_partition") and step:
                best=directory.parent/"best_checkpoint.json"
                previous=json.loads(best.read_bytes()) if best.exists() else None
                def grade(result):
                    return (result["native_stock_closed_roots"],result["verified_closed_roots"],
                            -result["model_decision_requests"],-result["binding"]["checkpoint_round"])
                if previous is None or grade(summary)>grade(previous):
                    atomic_json(best,summary)
            control[0] = summary
        except Exception as exc:
            control[1] = repr(exc)
    dist.broadcast_object_list(control, src=0)
    if control[1]:
        raise RuntimeError(control[1])
    return control[0]
