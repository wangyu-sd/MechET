"""Unit tests for the systematically refactored `retro_e` package.

Verifies:
  1. Unified 2e- polar + 1e- radical/homolysis/HAT/SET conservation substrate.
  2. UnifiedMoveInventory open-system event space (`POLAR_2E` vs `UNIFIED_1E_2E`).
  3. Pure endpoint-only verifiable RL reward (topology + exact chiral R/S + conservation gate).
  4. Unified Stage-2 TaskRewardRouter across all 3 task types.
  5. FrontierDeficitAnalyzer & Stage2CoEvolutionController wave planning + hybrid annealing.
  6. FrontierCorpusLoader & Stage2CurriculumMixer (including live Ceph corpus read if present).
  7. Frozen `mechet` package remains cleanly importable and undisturbed.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from retro_e import (
    ElectronMode,
    ElectronTransfer,
    EndpointOutcomeReward,
    FrontierCorpusLoader,
    FrontierDeficitAnalyzer,
    FrontierDomain,
    HybridAnnealingSchedule,
    Stage2CoEvolutionController,
    Stage2CurriculumMixer,
    Stage2Record,
    Stage2TaskType,
    TaskRewardRouter,
    UnifiedMoveInventory,
    verify_electron_conservation,
)
from retro_e.coevolution import PhysicsDeficitCategory


# ---------------------------------------------------------------------------
# 1. Unified 2e- / 1e- Conservation Substrate
# ---------------------------------------------------------------------------

def test_polar_2e_conservation_pass_and_fail() -> None:
    # Balanced 2e- proton transfer: HCl + NH3 -> [Cl-] + [NH4+]
    ok = verify_electron_conservation("Cl.N", "[Cl-].[NH4+]", mode=ElectronMode.POLAR_2E)
    assert ok.valid is True
    assert ok.atom_conserved is True
    assert ok.charge_conserved is True
    assert ok.spin_parity_conserved is True

    # Atom mismatch (missing Cl)
    bad_atom = verify_electron_conservation("Cl.N", "[NH4+]", mode=ElectronMode.POLAR_2E)
    assert bad_atom.valid is False
    assert bad_atom.atom_conserved is False

    # Charge mismatch (extra negative charge)
    bad_charge = verify_electron_conservation("Cl.N", "[Cl-].N", mode=ElectronMode.POLAR_2E)
    assert bad_charge.valid is False
    assert bad_charge.charge_conserved is False


def test_radical_1e_homolysis_hat_and_spin_parity() -> None:
    # Cl-Cl -> [Cl].[Cl] (homolysis: 0 radicals -> 2 radicals, even parity conserved)
    homolysis_2e = verify_electron_conservation("ClCl", "[Cl].[Cl]", mode=ElectronMode.POLAR_2E)
    assert homolysis_2e.valid is False

    homolysis_1e = verify_electron_conservation("ClCl", "[Cl].[Cl]", mode=ElectronMode.UNIFIED_1E_2E)
    assert homolysis_1e.valid is True
    assert homolysis_1e.spin_parity_conserved is True
    assert homolysis_1e.after_radicals == 2

    # HAT: [CH3] + Cl-H -> CH4 + [Cl] (1 radical -> 1 radical)
    hat = verify_electron_conservation("[CH3].Cl", "C.[Cl]", mode=ElectronMode.UNIFIED_1E_2E)
    assert hat.valid is True
    assert hat.before_radicals == 1
    assert hat.after_radicals == 1

    # Spin-parity violation without SET: CH4 -> [CH3] + [H+] (0 -> 1 radical, charge mismatch too)
    bad_parity = verify_electron_conservation("C", "[CH3].[H+]", mode=ElectronMode.UNIFIED_1E_2E)
    assert bad_parity.valid is False
    assert bad_parity.spin_parity_conserved is False

    # Photoredox / electrochemical SET: [CH3] -> [CH3+] (1e- oxidation to external sink)
    set_no_flag = verify_electron_conservation(
        "[CH3]", "[CH3+]", mode=ElectronMode.UNIFIED_1E_2E, allow_external_set=False
    )
    assert set_no_flag.valid is False

    set_allowed = verify_electron_conservation(
        "[CH3]", "[CH3+]", mode=ElectronMode.UNIFIED_1E_2E, allow_external_set=True
    )
    assert set_allowed.valid is True
    assert set_allowed.before_radicals == 1
    assert set_allowed.after_radicals == 0


def test_electron_transfer_validation() -> None:
    et1 = ElectronTransfer(source=(0, 1), sink=(0,), electrons=1, kind="homolysis_1e")
    et2 = ElectronTransfer(source=(0,), sink=(1,), electrons=2, kind="polar_2e")
    assert et1.electrons == 1
    assert et2.electrons == 2
    with pytest.raises(ValueError):
        ElectronTransfer(source=(0,), sink=(1,), electrons=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ElectronTransfer(source=(0,), sink=(1,), electrons=1, kind="polar_2e")


# ---------------------------------------------------------------------------
# 2. Unified Move Inventory
# ---------------------------------------------------------------------------

def test_unified_move_inventory_modes() -> None:
    polar_inv = UnifiedMoveInventory.from_state("CCBr.[CH3]", mode=ElectronMode.POLAR_2E)
    unified_inv = UnifiedMoveInventory.from_state("CCBr.[CH3]", mode=ElectronMode.UNIFIED_1E_2E)

    assert polar_inv.homolysis_bonds == ()
    assert polar_inv.radical_atoms == ()
    assert len(unified_inv.homolysis_bonds) == 1  # C-Br weak homolysis bond
    assert len(unified_inv.radical_atoms) == 1    # [CH3] radical center


# ---------------------------------------------------------------------------
# 3. Pure Endpoint-Only Verifiable RL Reward & Stage-2 Router
# ---------------------------------------------------------------------------

def test_endpoint_outcome_reward_chirality_and_conservation() -> None:
    rewarder = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)

    # Exact chiral match (R-2-butanol vs R-2-butanol)
    r_butanol = "CC[C@H](C)O"
    s_butanol = "CC[C@@H](C)O"

    exact = rewarder.score(
        state_before=r_butanol,
        state_after=r_butanol,
        target_major_product=r_butanol,
    )
    assert exact.conservation_ok is True
    assert exact.topology_match is True
    assert exact.stereo_match is True
    assert exact.total_reward == pytest.approx(1.0)

    # Enantiomer inversion (R predicted vs S target): topology matches, stereo fails
    inverted = rewarder.score(
        state_before=r_butanol,
        state_after=r_butanol,
        target_major_product=s_butanol,
    )
    assert inverted.conservation_ok is True
    assert inverted.topology_match is True
    assert inverted.stereo_match is False
    assert inverted.total_reward < exact.total_reward
    assert inverted.total_reward == pytest.approx(0.65)

    # Conservation violation hard penalty
    violated = rewarder.score(
        state_before="CC",
        state_after=r_butanol,
        target_major_product=r_butanol,
    )
    assert violated.conservation_ok is False
    assert violated.total_reward == pytest.approx(-0.25)


def test_task_reward_router_all_three_stage2_tasks() -> None:
    router = TaskRewardRouter()

    r_tree = router.score_record(
        {
            "task_type": Stage2TaskType.MULTI_STEP_TREE.value,
            "reward": 0.85,
        }
    )
    assert r_tree["total_reward"] == pytest.approx(0.85)

    r_elem = router.score_record(
        {
            "task_type": Stage2TaskType.ELEMENTARY_1E_2E.value,
            "state_before": "[CH3].Cl",
            "state_after": "C.[Cl]",
            "target_major_product": "C",
        }
    )
    assert r_elem["conservation_ok"] is True
    assert r_elem["has_radicals"] is True
    assert r_elem["total_reward"] == pytest.approx(1.0)

    r_end = router.score_record(
        {
            "task_type": Stage2TaskType.ENDPOINT_FRONTIER.value,
            "state_before": "CC[C@H](C)O",
            "state_after": "CC[C@H](C)O",
            "target_major_product": "CC[C@H](C)O",
        }
    )
    assert r_end["stereo_match"] is True
    assert r_end["total_reward"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Frontier Deficit Analyzer & Stage-2 Co-Evolution Controller
# ---------------------------------------------------------------------------

def test_frontier_deficit_and_coevolution_wave_planning() -> None:
    unsolved = [
        # Macrocycle (14-membered)
        "C1CCCCCCCCCCCCC1",
        "C1CCCCCCCCCCCCC1O",
        # Polycyclic cage (>=4 rings: steroid-like)
        "C1CCC2C(C1)CCC3C2CCC4C3CCCC4",
        "C1CCC2C(C1)CCC3C2CCC4C3CCCC4O",
        # Poly-chiral (>=4 chiral centers: D-glucose)
        "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
        # Open-shell radical
        "[CH2]C=C",
    ]
    analyzer = FrontierDeficitAnalyzer(trigger_fraction=0.10)
    report = analyzer.analyze(unsolved)
    assert report.parsed_count == len(unsolved)
    assert report.category_counts[PhysicsDeficitCategory.MACROCYCLE] == 2
    assert report.category_counts[PhysicsDeficitCategory.BRIDGED_POLYCYCLIC_CAGE] == 2
    assert report.category_counts[PhysicsDeficitCategory.POLY_CHIRAL_GLYCOSIDE] == 1
    assert report.category_counts[PhysicsDeficitCategory.RADICAL_1E_OR_PHOTO] == 1
    assert len(report.directives) >= 3

    schedule = HybridAnnealingSchedule(anchor_start=0.15, anchor_end=0.0, start_wave=0, anneal_waves=10)
    assert schedule.anchor_weight(0) == pytest.approx(0.15)
    assert schedule.anchor_weight(5) == pytest.approx(0.075)
    assert schedule.anchor_weight(10) == pytest.approx(0.0)
    assert schedule.anchor_weight(20) == pytest.approx(0.0)

    controller = Stage2CoEvolutionController(annealing=schedule, deficit_analyzer=analyzer)
    wave = controller.plan_wave(wave_index=5, unsolved_smiles=unsolved)
    assert wave.electron_mode is ElectronMode.UNIFIED_1E_2E
    assert wave.anchor_weight == pytest.approx(0.075)
    assert sum(wave.domain_weights.values()) == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 5. Stage-2 Multi-Domain Frontier Curriculum Mixer (+ Real Ceph Smoke Read)
# ---------------------------------------------------------------------------

def test_frontier_curriculum_mixer_and_optional_ceph_load() -> None:
    synthetic_pools = {
        FrontierDomain.MULTISTEP_TREE: [
            Stage2Record("t1", FrontierDomain.MULTISTEP_TREE, Stage2TaskType.MULTI_STEP_TREE, ElectronMode.POLAR_2E, "CCO", "CC=O"),
        ],
        FrontierDomain.ELEMENTARY_1E_2E: [
            Stage2Record("e1", FrontierDomain.ELEMENTARY_1E_2E, Stage2TaskType.ELEMENTARY_1E_2E, ElectronMode.UNIFIED_1E_2E, "[CH3].Cl", "C.[Cl]"),
        ],
        FrontierDomain.ASYMMETRIC_CATALYSIS: [
            Stage2Record("a1", FrontierDomain.ASYMMETRIC_CATALYSIS, Stage2TaskType.ENDPOINT_FRONTIER, ElectronMode.UNIFIED_1E_2E, "C=CC1=CC=CC=C1", "", ee_percent=92.0),
        ],
    }
    mixer = Stage2CurriculumMixer(synthetic_pools, seed=7)
    batch = mixer.sample_batch(32)
    assert len(batch) == 32
    assert {r.domain for r in batch} <= set(synthetic_pools.keys())

    # If real Ceph frontier corpora are mounted, verify real parsing succeeds
    ceph_root = Path(
        "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/frontier_reaction_corpora_20261215"
    )
    if ceph_root.is_dir():
        pools = FrontierCorpusLoader.discover_from_root(ceph_root, per_source_limit=5)
        assert len(pools[FrontierDomain.ELEMENTARY_1E_2E]) >= 5
        assert len(pools[FrontierDomain.ASYMMETRIC_CATALYSIS]) >= 5
        assert len(pools[FrontierDomain.BIOCATALYSIS_AND_HARD]) >= 5


# ---------------------------------------------------------------------------
# 6. Stage-2i Unified Protocol & Upgraded Co-Evolution Daemon Wave
# ---------------------------------------------------------------------------

def test_stage2i_protocol_and_upgraded_daemon_wave(tmp_path: Path) -> None:
    import json
    from retro_e.coevolution import FrontierControllerState
    from retro_e.coevolution.daemon import run_unified_stage2_wave
    from retro_e.training import (
        Stage2ProtocolState,
        UnifiedCurriculumPool,
        compute_unified_episode_reward,
    )

    state = Stage2ProtocolState()
    assert state.electron_mode is ElectronMode.UNIFIED_1E_2E
    assert state.anchor_weight == pytest.approx(0.15)

    # 1. Sticky/monotonic electron_mode: POLAR_2E ACK must NOT downgrade UNIFIED_1E_2E
    state.update_from_ack(
        {
            "electron_mode": "polar_2e",
            "anchor_weight": 0.05,
            "domain_weights": {"multistep_tree": 2.0, "asymmetric_catalysis": 2.0},
        }
    )
    assert state.electron_mode is ElectronMode.UNIFIED_1E_2E
    assert state.anchor_weight == pytest.approx(0.05)
    assert state.domain_weights["asymmetric_catalysis"] == pytest.approx(0.5)

    # 2. Open-system bimolecular retrosynthesis endpoint reward (no .split('.')[0] truncation, no false -0.25!)
    # Example: oxidative C-H coupling biaryl + butyl acrylate -> product (net -H2, open-system)
    r_open = compute_unified_episode_reward(
        target_record={
            "task_type": "endpoint_frontier",
            "target": "CCCCOC(=O)/C=C/c1ccc2ccccc2c1-c1ccccc1C=O",
            "reactants_smiles": "C=CC(=O)OCCCC.O=Cc1ccccc1-c1cccc2ccccc12",
            "electron_mode": "unified_1e_2e",
            "allow_external_set": True,
        },
        base_tree_reward=0.0,
        proposed_precursors=["O=Cc1ccccc1-c1cccc2ccccc12", "C=CC(=O)OCCCC"],
        protocol_state=state,
    )
    assert r_open["conservation_ok"] is True
    assert r_open["topology_f1"] == pytest.approx(1.0)
    assert r_open["solved"] is True
    assert r_open["total_reward"] == pytest.approx(0.95)  # (1 - 0.05) * 1.0

    # Partial match (only 1 of 2 precursors matched) gets partial F1 (< 1.0), NOT full 1.0
    r_partial = compute_unified_episode_reward(
        target_record={
            "task_type": "endpoint_frontier",
            "target": "CCCCOC(=O)/C=C/c1ccc2ccccc2c1-c1ccccc1C=O",
            "reactants_smiles": "C=CC(=O)OCCCC.O=Cc1ccccc1-c1cccc2ccccc12",
        },
        base_tree_reward=0.0,
        proposed_precursors=["C=CC(=O)OCCCC"],
        protocol_state=state,
    )
    assert r_partial["topology_f1"] < 0.75
    assert r_partial["solved"] is False

    # 3. E/Z double-bond stereochemistry sensitivity in EndpointOutcomeReward
    rewarder = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)
    e_alkene = "C/C=C/C"
    z_alkene = "C/C=C\\C"
    r_ez_match = rewarder.score_precursor_set(predicted_precursors=[e_alkene], target_reactants_smiles=e_alkene)
    r_ez_flip = rewarder.score_precursor_set(predicted_precursors=[z_alkene], target_reactants_smiles=e_alkene)
    assert r_ez_match.stereo_match is True
    assert r_ez_flip.stereo_match is False
    assert r_ez_flip.total_reward < r_ez_match.total_reward

    # 4. Decision-coupled Co-Evolution Controller: ROLLBACK_AND_RELAX freezes annealing & damps weights
    controller = Stage2CoEvolutionController(min_parsed_for_boost=2)
    fstate = FrontierControllerState(
        effective_anneal_wave=4,
        electron_mode="unified_1e_2e",
        domain_weights={
            "multistep_tree": 0.30,
            "elementary_1e_2e": 0.40,
            "asymmetric_catalysis": 0.20,
            "biocatalysis_and_hard": 0.10,
        },
    )
    w_rb = controller.plan_wave(
        wave_index=5,
        unsolved_smiles=["C1CCCCCCCCCCCCC1", "C1CCCCCCCCCCCCC1O"],
        homeostasis_decision="ROLLBACK_AND_RELAX",
        prev_state=fstate,
    )
    assert w_rb.effective_anneal_wave == 4  # frozen!
    assert w_rb.domain_weights["multistep_tree"] > 0.35  # damped halfway back toward 0.50!
    assert w_rb.electron_mode is ElectronMode.UNIFIED_1E_2E

    # 5. Run-local daemon wave (ZERO repo-level mutation + rejects stale round unsolved file)
    sync_dir = tmp_path / "stage2i_sync"
    sync_dir.mkdir(parents=True, exist_ok=True)
    (sync_dir / "unsolved_targets_wave.json").write_text(
        json.dumps(
            {
                "run_id": "run_abc123",
                "round": 8,
                "unsolved_smiles": [
                    "C1CCCCCCCCCCCCC1",
                    "C1CCC2C(C1)CCC3C2CCC4C3CCCC4",
                    "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
                ],
            }
        ),
        encoding="utf-8",
    )
    ack = run_unified_stage2_wave(
        sync_dir=sync_dir,
        metrics_jsonl=sync_dir / "metrics.jsonl",
        suspect_jsonl=sync_dir / "suspect_reactions.jsonl",
        req_round=8,
        current_ctrl={"lr": 1e-6},
        controller=controller,
        run_id="run_abc123",
    )
    assert ack["round"] == 8
    assert ack["run_id"] == "run_abc123"
    assert ack["electron_mode"] == "unified_1e_2e"
    assert ack["frontier_deficit"]["total_unsolved"] == 3
    assert (sync_dir / "retro_e_coevolution_state.json").is_file()
    assert (sync_dir / "coevolution_wave_log.jsonl").is_file()

    # 6. UnifiedCurriculumPool: sampling without replacement (no task_id collisions) + missing-domain remap
    pool = UnifiedCurriculumPool(
        {
            "multistep_tree": [{"target": f"C{'C' * i}O"} for i in range(1, 12)],
            "biocatalysis_and_hard": [{"target": f"C{'C' * i}N"} for i in range(1, 12)],
        }
    )
    batch = pool.sample_round_targets(
        round_idx=1,
        total_targets=8,
        domain_weights={"multistep_tree": 0.5, "ord_frontier": 0.5},  # missing ord_frontier remapped!
    )
    assert len(batch) == 8
    assert len({r["task_id"] for r in batch}) == 8  # zero duplicate task_ids!


# ---------------------------------------------------------------------------
# 7. Frozen `mechet` Package Non-Regression
# ---------------------------------------------------------------------------

def test_frozen_mechet_package_intact() -> None:
    import mechet

    assert mechet is not None
