# Codebase Separation: `mechet` (Frozen ICML) vs `retro_e` (Refactored NMI)

This repository intentionally maintains two cleanly separated Python packages under `src/`:

## 1. `src/mechet/` — Frozen ICML Submission (`Mech-ET`)
- **Status**: Frozen for ICML reproducibility and live `Stage-2h v8` compatibility.
- **Scope**: Closed-system `2e-` polar electron-flow environment, SFT/RL training entrypoints, legacy multi-step planner, and the live host Co-Evolution daemon (`mechet.coevolution.*`).
- **Policy**: Do not break or patch `src/mechet/` when developing NMI frontier features.

## 2. `src/retro_e/` — Systematically Refactored NMI Package (`Retro-E-Plan`)
Clean 5-layer architecture with zero hacky patches:

| Layer | Module | Responsibility |
|---|---|---|
| **Chemistry Substrate** | `retro_e.chemistry.electron_substrate`, `retro_e.chemistry.event_space` | Unified `2e-` polar + `1e-` radical/homolysis/HAT/SET conservation verifier (`ElectronMode.POLAR_2E`, `ElectronMode.UNIFIED_1E_2E`), spin-parity invariant, typed open-system `IMPORT` actions (`reagent`, `chiral_catalyst`, `photocatalyst`, `metal_catalyst`, `enzyme`). |
| **Search & Tree** | `retro_e.search.refit_tree` | `TripleGateScore`, `ReFITNode`, and `ReFITTreeSummary` abstractions for AND-OR retrosynthetic search. |
| **Verifiable Rewards** | `retro_e.rewards.endpoint_outcome`, `retro_e.rewards.router` | Pure endpoint-only verifiable RL reward (`EndpointOutcomeReward`: hard conservation gate × topology match × exact chiral $R/S$ fidelity × open-shell `--uhf` support) and `TaskRewardRouter` across all 3 Stage-2 task types. |
| **Co-Evolution Engine** | `retro_e.coevolution.frontier_deficit`, `retro_e.coevolution.engine` | `FrontierDeficitAnalyzer` (diagnoses bridged cages, macrocycles $\ge 12$, poly-chiral/glycosides, radicals, organometallics and emits `AcquisitionDirective`s) + `Stage2CoEvolutionController` with smooth hybrid anchor annealing ($\lambda: 0.15 \to 0$). |
| **Frontier Data Mixer** | `retro_e.data.frontier_mixer` | `FrontierCorpusLoader` (parses Ceph `radical_1e_hat_bde`, `atom_mapped_radical_polar_ea`, `asymmetric_art`, `rhea`, plus future `rmechdb`/`pmechdb`) + `Stage2CurriculumMixer` (5-domain Stage-2 weighted sampler). |

## Verification
Run on shared Ceph storage:
```bash
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
PYTHONPATH=src pytest -q tests/test_retro_e_unified_substrate.py
```
