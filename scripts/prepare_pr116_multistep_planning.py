"""Freeze and package the PR116 v2 long-horizon multistep planning RL run (8xH20)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tarfile

from mechet.external_route_data import file_sha
from mechet.route_runtime_efficiency import (
    AUTOTUNE_POLICY,
    CONFIG_FILES,
    POLICY_BACKWARD_CONFIG,
    POLICY_FORWARD_CONFIG,
    POLICY_KERNEL_CONFIGS,
)
from mechet.route_training_contract import atomic_json
from scripts.prepare_external_route_rl import source_files, verify_contract
from scripts.train_pr98_route_policy import verify_checkpoint


SHARED = Path("/aaa/fionafyang/buddy1").resolve()


def shared(path):
    value = Path(path).resolve()
    if not value.is_relative_to(SHARED):
        raise ValueError("SHARED_STORAGE_REQUIRED:" + str(value))
    return value


def prepare(
    source_contract,
    source_task_config,
    initial_checkpoint,
    submission,
    deployment,
    output,
    task_flag,
    *,
    max_steps=96,
    learning_rate=1e-5,
    kl_beta=0.01,
    gpu_name="H20",
    business_flag=None,
    location=None,
):
    code_root = Path(__file__).resolve().parents[1]
    source_contract = shared(source_contract)
    source_task_config = shared(source_task_config)
    initial_checkpoint = shared(initial_checkpoint)
    submission, deployment, output = map(shared, (submission, deployment, output))
    if submission.exists() or deployment.exists() or output.exists():
        raise FileExistsError("multistep planning destination already exists")

    source_sha = file_sha(source_contract)
    original = json.loads(source_contract.read_text())
    state = verify_checkpoint(initial_checkpoint, source_sha)
    init_adapter_sha = file_sha(initial_checkpoint / "adapter_model.safetensors")

    names = (
        source_files(code_root)
        + list(CONFIG_FILES)
        + list(POLICY_KERNEL_CONFIGS.values())
        + [
            "scripts/taiji_external_route_bootstrap.sh",
            "scripts/taiji_run_with_heartbeat.sh",
            "configs/runtime/shared_host_storage.env",
        ]
    )
    submission.mkdir(parents=True)
    deployment.mkdir(parents=True)
    for parent in sorted({(deployment / name).parent for name in names}, key=lambda p: len(p.parts)):
        parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda name: shutil.copyfile(code_root / name, deployment / name), names))
    frozen = {name: file_sha(deployment / name) for name in names}

    archive = submission / "entry.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in names:
            tar.add(deployment / name, arcname=name, recursive=False)

    cfg = dict(original)
    cfg.pop("checkpoint_continuation", None)
    old_code = Path(original["code_root"]).resolve()
    old_archive = Path(original["entry_archive"]).resolve()
    files = {
        name: digest
        for name, digest in original["files_sha256"].items()
        if not Path(name).resolve().is_relative_to(old_code)
        and Path(name).resolve() != old_archive
    }

    stepwise = dict(
        cfg["stepwise"],
        planning_reward_v2=True,
        planning_proactive_k2=True,
        low_score_threshold=0.05,
        mech_gate_low=-0.50,
        mech_gate_high=0.10,
        mech_gate_floor=0.20,
        verified_closure_bonus=0.20,
        stereo_loss_floor=0.70,
        convergent_bonus=0.05,
        lls_decay=0.08,
        lls_ref=4,
        cycle_penalty_multiplier=2.5,
        route_weight=0.35,
        history_weight=1.0,
        route_baseline=0.15,
        max_slates=64,
        max_extra_requests=20,
        max_backtracks=8,
        temperature=0.80,
        epsilon=0.15,
    )

    cfg.update(
        gpu_name=gpu_name,
        output_dir=str(output),
        code_root=str(deployment),
        entry_archive=str(archive),
        entry_archive_sha256=file_sha(archive),
        initial_adapter=str(initial_checkpoint),
        initial_adapter_sha256=init_adapter_sha,
        learning_rate=float(learning_rate),
        kl_beta=float(kl_beta),
        executor_workers_per_rank=64,
        score_max_candidates=64,
        loss_batch_size=64,
        learner_pipeline_rounds=4,
        actor_start_stagger_seconds=4,
        actor_start_serialized=False,
        policy_backward_warmup=True,
        policy_backward_warmup_tokens=16,
        policy_runtime_autotune=AUTOTUNE_POLICY,
        policy_kernel_config_sha256={
            name: frozen[name] for name in (POLICY_FORWARD_CONFIG, POLICY_BACKWARD_CONFIG)
        },
        stepwise=stepwise,
        planning_multistep_v2=dict(
            min_stratum=2,
            exclude_in_stock=True,
            max_optimizer_steps=int(max_steps),
            validation_steps=[32, 64, int(max_steps)],
            source_checkpoint=str(initial_checkpoint),
            source_round=int(state["next_round"]),
            reuse_kernel_unit=(
                dict(
                    source_output=str(Path(original.get("checkpoint_continuation", {}).get("source_output", original["output_dir"]))),
                    source_contract_sha256=str(original.get("checkpoint_continuation", {}).get("source_contract_sha256", source_sha)),
                )
                if gpu_name == "H20"
                else None
            ),
        ),
        authorization=(
            "2026-11-24 user-authorized long-horizon multistep planning RL v2: "
            "100% full routes (depth>=2), mechanistically/stereo/LLS-gated terminal reward, "
            "proactive K2 branching, warm-start from round-000204 on 8xH20."
        ),
    )
    vllm_updates = dict(max_num_batched_tokens=32768)
    if gpu_name == "A100":
        # 40GB A100: cap KV cache at 16 GiB (still >8x the observed 1.5 GiB usage)
        vllm_updates["kv_cache_memory_bytes"] = 17179869184
        vllm_updates["gpu_memory_utilization"] = 0.5
        cfg["fla_kernel_profile"] = None
        cfg["policy_backward_warmup"] = False
    cfg["vllm_runtime"] = dict(cfg["vllm_runtime"], **vllm_updates)
    cfg["acceleration"] = dict(cfg["acceleration"], dispatch_max_prefill_tokens=32768)
    cfg["code_files_sha256"] = {name: frozen[name] for name in source_files(deployment)}
    cfg["runtime_config_files_sha256"] = (
        {name: frozen[name] for name in CONFIG_FILES} if cfg.get("fla_kernel_profile") else {}
    )
    files.update({str(deployment / name): digest for name, digest in frozen.items()})
    files[str(archive)] = cfg["entry_archive_sha256"]
    files[str(initial_checkpoint / "adapter_model.safetensors")] = init_adapter_sha
    # Reuse already-verified deterministic PR18 calibration (kernel unit is reused via reuse_kernel_unit).
    rv_dir = output / "runtime_validation"
    rv_dir.mkdir(parents=True, exist_ok=True)
    src_out = Path(original.get("checkpoint_continuation", {}).get("source_output", original["output_dir"]))
    for name in ("crn_direction_calibration.json", "crn_direction_calibration_raw.json"):
        src_file = src_out / "runtime_validation" / name
        if src_file.exists():
            shutil.copyfile(src_file, rv_dir / name)
            files[str(src_file)] = file_sha(src_file)
    kernel_src = src_out / "runtime_validation" / "l2norm_gpu_unit.json"
    if kernel_src.exists():
        files[str(kernel_src)] = file_sha(kernel_src)
    cfg["files_sha256"] = files

    contract = submission / "contract.json"
    atomic_json(contract, cfg)
    verify_contract(contract)
    from mechet.route_native_admission import require_native_admission
    from mechet.route_runtime_efficiency import require_kernel_unit
    c_sha = file_sha(contract)
    require_native_admission(cfg, c_sha)
    require_kernel_unit(cfg, c_sha)
    if source_files(deployment) != sorted(cfg["code_files_sha256"]):
        raise ValueError("DEPLOYED_SOURCE_INVENTORY_CHANGED")

    payload = json.loads(source_task_config.read_text())
    old_deployment = original["code_root"]
    command = (
        payload["start_cmd"]
        .replace(old_deployment, str(deployment))
        .replace(str(source_contract), str(contract))
    )
    old_flag = payload.get("task_flag", "")
    if old_flag:
        command = command.replace(old_flag, task_flag)
    payload.update(
        task_flag=task_flag,
        GPUName=gpu_name,
        **({"business_flag": business_flag} if business_flag else {}),
        **({"location": location} if location else {}),
        readable_name=f"meteor MechET PR116 Long-Horizon Multistep Planning RL v2 (8x{gpu_name})",
        output_base_model="MechET-PR116-Multistep-Planning-V2-Qwen35-08B",
        task_description=(
            f"Long-horizon multistep planning RL v2 warm-started from round-{state['next_round']:06d}; "
            f"100% full AND/OR routes (depth>=2), {max_steps} optimizer steps (128 targets/step), "
            "mechanistically/stereo/LLS-gated terminal reward, proactive K2 branching, "
            "64 workers/rank (512 concurrent pool), auto 512 clean VALID at steps 0/32/64/96."
        ),
        start_cmd=command,
    )
    atomic_json(submission / "task_config.private.json", payload)
    gate = dict(
        status="PASS",
        task_flag=task_flag,
        initial_checkpoint=str(initial_checkpoint),
        initial_adapter_sha256=init_adapter_sha,
        contract_sha256=file_sha(contract),
        archive_sha256=cfg["entry_archive_sha256"],
        max_optimizer_steps=int(max_steps),
        learning_rate=float(learning_rate),
        kl_beta=float(kl_beta),
        workers_per_rank=cfg["executor_workers_per_rank"],
        output=str(output),
        source_files=len(cfg["code_files_sha256"]),
    )
    atomic_json(submission / "static_verification.json", gate)
    print(json.dumps(gate, sort_keys=True), flush=True)
    return gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source-contract",
        "source-task-config",
        "initial-checkpoint",
        "submission",
        "deployment",
        "output",
        "task-flag",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--max-steps", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--gpu-name", choices=("H20", "A100"), default="H20")
    parser.add_argument("--business-flag", default=None)
    parser.add_argument("--location", default=None)
    args = parser.parse_args()
    prepare(
        args.source_contract,
        args.source_task_config,
        args.initial_checkpoint,
        args.submission,
        args.deployment,
        args.output,
        args.task_flag,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        kl_beta=args.kl_beta,
        gpu_name=args.gpu_name,
        business_flag=args.business_flag,
        location=args.location,
    )
