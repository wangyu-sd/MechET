#!/usr/bin/env bash
set -Eeuo pipefail
source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env
export PYTHONPATH="/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src:/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast

exec /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/python \
  -u scripts/run_fig3_full_universe_qm_expansion_a100.py \
  2>&1 | tee /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig3_full_universe_expansion_20261214/run.log
