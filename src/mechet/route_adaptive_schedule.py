"""An authenticated schedule spanning every distinct D3 training target."""
from collections import defaultdict
import json
from pathlib import Path

from .external_route_data import file_sha, iter_records, signature
from .route_joint_schedule import ACTOR_SHA, VALID_SHA


def balanced_schedule(rows, seed):
    strata = defaultdict(list)
    for task, target, depth in rows:
        strata[min(max(depth, 1), 4)].append((task, target))
    order = []
    for depth, group in sorted(strata.items()):
        group.sort(key=lambda row: signature([seed, row[1]]))
        for position, (task, target) in enumerate(group):
            order.append(((position+.5)/len(group), depth, task, target))
    order.sort()
    return [dict(task_id=task, target=target, stratum=depth,
                 lane="full" if i % 5 == 0 else "segment",
                 max_finishes=0 if i % 5 == 0 else 1 + int(i % 2 == 0))
            for i, (_, depth, task, target) in enumerate(order)]


def population(cfg, byid):
    spec = cfg["step_budget"]
    order = list(iter_records(spec["roots"]))
    val = list(iter_records(spec["valid"]))
    ids = [r["task_id"] for r in order]
    roots = {r["target"] for r in byid.values()}
    if (len(order) != cfg["adaptive_population"] or len(set(ids)) != len(order)
            or len(roots) != len(order) or {r["target"] for r in order} != roots
            or any(byid[row["task_id"]]["target"] != row["target"] for row in order)
            or len(val) != 512 or len({r["target"] for r in val}) != 512
            or any(r["target"] in roots for r in val)):
        raise ValueError("full distinct D3 TRAIN population or held-out roots changed")
    plan_v2 = cfg.get("planning_multistep_v2")
    if plan_v2:
        min_stratum = int(plan_v2.get("min_stratum", 2))
        in_stock = set()
        if plan_v2.get("exclude_in_stock"):
            stock_path = Path(cfg["dataset"]) / "stock.txt"
            if stock_path.exists():
                in_stock = {s.strip() for s in stock_path.read_text().splitlines() if s.strip()}
        filtered = [
            row for row in order
            if int(row.get("stratum", 1)) >= min_stratum and row.get("target", "") not in in_stock
        ]
        if not filtered:
            raise ValueError("planning_multistep_v2 filtered all training roots")
        return ([row["task_id"] for row in filtered], val,
                {row["task_id"]: ("full", 0) for row in filtered})
    return ids, val, {row["task_id"]: (row["lane"], row["max_finishes"]) for row in order}


def verify_adaptive(cfg):
    teacher, spec = cfg["stepwise_teacher"], cfg["stepwise"]
    schedule = cfg["step_budget"]
    pins = cfg["files_sha256"]
    protocol = teacher["protocol"]
    config = json.loads(Path(teacher["teacher_config"]).read_bytes())
    roles=cfg.get("role_partition")
    if roles:
        from .route_role_pipeline import layout
        if (roles!=layout(cfg["world_size"],len(roles["scorers"])) or
                cfg["products_per_round"] not in (64,128,256) or
                cfg["score_max_candidates"] not in (16,32,64) or
                len(roles["actors"])+len(roles["scorers"])+1>8):
            raise ValueError("adaptive throughput role contract changed")
    if (cfg["parent_sha256"] != ACTOR_SHA or cfg["training_examples_unit"] != "unique_target_D3"
            or cfg["train_targets"] != 156723 or cfg["adaptive_population"] != 149092 or cfg["epochs"] != 1
            or (not roles and (cfg["products_per_round"]!=32 or cfg["world_size"]!=4))
            or cfg["validation_targets"] != 512
            or cfg["gpu_name"] not in (("H20", "A100") if cfg.get("planning_multistep_v2") else ("H20",)) or cfg["inference_backend"] != "vllm"
            or cfg["candidates"] != 4 or any(k in cfg for k in ("refit", "joint_forward", "distill_source"))
            or any(not pins.get(schedule[k]) for k in ("roots", "valid"))
            or pins[schedule["valid"]] != VALID_SHA or not pins.get(cfg["train_finish_index"])
            or not pins.get(cfg["train_calibration_events"])
            or cfg["stepwise_teacher"].get("bidirectional") is not True
            or protocol["kind"] != "crn_jepa_pr18_forward_inverse_action_v1"
            or protocol["weights_sha256"] != pins.get(config["checkpoint"])
            or protocol["script_sha256"] != file_sha(teacher["teacher_script"])
            or protocol["config_sha256"] != file_sha(teacher["teacher_config"])
            or not 0 < spec["epsilon"] < 1 or spec["temperature"] <= 0
            or min(spec["max_slates"],spec["max_backtracks"],spec["max_extra_requests"]) <= 0
            or not 0 <= spec["path_reward"]+spec["max_neural_reward"] <= spec["max_finish_reward"]+.1
            or not 0 < spec["precedent_reward"] < spec["path_reward"]):
        raise ValueError("adaptive FINISH training condition changed")
