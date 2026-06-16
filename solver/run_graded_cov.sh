#!/usr/bin/env bash
# Run the graded-mesh Monte Carlo covariance self-convergence test.
# Usage: run_graded_cov.sh <prm_file> <min_level> <max_level> <n_samples> <dat_file> <n_ranks> [log_file]
set -euo pipefail

PRM_FILE="$1"
MIN_LEVEL="$2"
MAX_LEVEL="$3"
N_SAMPLES="$4"
DAT_FILE="$5"
NRANKS="${6:-16}"
LOG_FILE="${7:-/dev/stdout}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/build/tests/mpi-tests"

MKL_DIR=/opt/intel/oneapi/mkl/2024.1/lib
export LD_PRELOAD="$MKL_DIR/libmkl_core.so:$MKL_DIR/libmkl_gnu_thread.so:$MKL_DIR/libmkl_gf_lp64.so"
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

rm -f "$DAT_FILE"

MIN_LEVEL="$MIN_LEVEL" MAX_LEVEL="$MAX_LEVEL" N_SAMPLES="$N_SAMPLES" \
DAT_FILE="$DAT_FILE" PRM_FILE="$PRM_FILE" \
mpirun --oversubscribe -np "$NRANKS" "$BIN" \
  --gtest_filter='MPISquareTest.GradedCovarianceSelfConvergence' \
  2>&1 | tee "$LOG_FILE"
