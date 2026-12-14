"""Freeze train-only directional calibration on the allocated four H20 GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import fmean,pstdev

from mechet.external_route_data import file_sha
from mechet.route_adaptive import DIRECTIONS
from mechet.route_stepwise_teacher import OnlineTeacher
from mechet.route_training_contract import atomic_json


def binding(cfg):
    queries = cfg["train_calibration_events"]
    digest = file_sha(queries)
    if digest != cfg["files_sha256"][queries]:
        raise ValueError("TRAIN calibration event file changed")
    return dict(method="D3_TRAIN_only_neg_NLL_mean_scale_tanh_v1",
                event_sha256=digest,teacher_sha256=cfg["stepwise_teacher"]["protocol"]["weights_sha256"],
                scorer_sha256=cfg["stepwise_teacher"]["protocol"]["script_sha256"])


def read_calibration(cfg):
    root = Path(cfg["output_dir"])/"runtime_validation"
    calibration = json.loads((root/"crn_direction_calibration.json").read_bytes())
    if (calibration["binding"]!=binding(cfg) or
            calibration["raw_sha256"]!=file_sha(root/"crn_direction_calibration_raw.json")):
        raise ValueError("frozen online CRN-JEPA calibration changed")
    params = calibration["directions"]
    if set(params)!=set(DIRECTIONS) or any(not math.isfinite(p["center"]) or
            not math.isfinite(p["scale"]) or p["count"]<16 or p["scale"]<=0 for p in params.values()):
        raise ValueError("invalid online CRN-JEPA direction calibration")
    return {d:(p["center"],p["scale"]) for d,p in params.items()}


def run(cfg):
    root = Path(cfg["output_dir"])/"runtime_validation"
    root.mkdir(parents=True,exist_ok=True)
    output = root/"crn_direction_calibration.json"
    if output.is_file():
        read_calibration(cfg)
        return
    bound = binding(cfg)
    continuation=cfg.get("checkpoint_continuation")
    if continuation:
        source_root=Path(continuation["source_output"])/"runtime_validation"
        source_output=source_root/"crn_direction_calibration.json"
        source_raw=source_root/"crn_direction_calibration_raw.json"
        receipt=json.loads(source_output.read_bytes())
        raw=json.loads(source_raw.read_bytes())
        if (receipt.get("binding")!=bound or receipt.get("raw_sha256")!=file_sha(source_raw)):
            raise ValueError("source online CRN-JEPA calibration changed")
        raw_path=root/"crn_direction_calibration_raw.json"
        atomic_json(raw_path,raw)
        receipt["raw_sha256"]=file_sha(raw_path)
        atomic_json(output,receipt)
        read_calibration(cfg)
        print(json.dumps(dict(event="crn_direction_calibration_inherited",
            source_output=continuation["source_output"],**receipt)),flush=True)
        return
    entries = json.loads(Path(cfg["train_calibration_events"]).read_bytes())["ordered_events"]
    def shard(rank):
        scorer = OnlineTeacher(cfg["stepwise_teacher"],rank,root/f"crn-calibration-rank{rank}.log")
        try:
            rows = entries[rank::cfg["world_size"]]
            values = scorer.score([row["event"] for row in rows])
            return [(row["request_id"],value) for row,value in zip(rows,values,strict=True)]
        finally:
            scorer.close()
    with ThreadPoolExecutor(max_workers=cfg["world_size"]) as pool:
        raw = dict(item for shard_rows in pool.map(shard,range(cfg["world_size"])) for item in shard_rows)
    if len(raw)!=len(entries):
        raise ValueError("TRAIN calibration duplicate/missing receipts")
    params = {}
    for direction in DIRECTIONS:
        samples = [-row[direction]["nll"] for row in raw.values() if row[direction]["nll"] is not None]
        if len(samples)<16:
            raise ValueError(f"insufficient {direction} calibration coverage: {len(samples)}")
        params[direction] = dict(center=fmean(samples),scale=max(.1,pstdev(samples)),count=len(samples))
    raw_path = root/"crn_direction_calibration_raw.json"
    atomic_json(raw_path,raw)
    receipt = dict(binding=bound,directions=params,raw_sha256=file_sha(raw_path),total_events=len(entries))
    atomic_json(output,receipt)
    print(json.dumps(dict(event="crn_direction_calibration_complete",**receipt)),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract",type=Path,required=True)
    cfg=json.loads(p.parse_args().contract.read_bytes())
    if cfg.get("adaptive_population"):
        run(cfg)
