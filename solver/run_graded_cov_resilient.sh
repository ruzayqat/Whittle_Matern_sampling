#!/usr/bin/env bash
# Crash-resilient graded-mesh Monte Carlo covariance self-convergence run.
# Relaunches the test (which checkpoints per-sample) until it finishes the full
# sample budget, surviving the intermittent h2opus vmult segfault.
# Usage: run_graded_cov_resilient.sh <prm> <min> <max> <N> <dat> <ckpt> <ranks> <log> [max_relaunch]
set -uo pipefail

PRM_FILE="$1"
MIN_LEVEL="$2"
MAX_LEVEL="$3"
N_SAMPLES="$4"
DAT_FILE="$5"
CKPT_FILE="$6"
NRANKS="${7:-16}"
LOG_FILE="${8:-/dev/stdout}"
MAX_RELAUNCH="${9:-40}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/build/tests/mpi-tests"

MKL_DIR=/opt/intel/oneapi/mkl/2024.1/lib
export LD_PRELOAD="$MKL_DIR/libmkl_core.so:$MKL_DIR/libmkl_gnu_thread.so:$MKL_DIR/libmkl_gf_lp64.so"
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

# Fresh start: clear dat and checkpoint.
rm -f "$DAT_FILE" "$CKPT_FILE" "$CKPT_FILE.tmp"

attempt=0
while (( attempt < MAX_RELAUNCH )); do
  attempt=$((attempt + 1))
  echo "===== resilient attempt $attempt / $MAX_RELAUNCH @ $(date '+%F %T') =====" | tee -a "$LOG_FILE"

  MIN_LEVEL="$MIN_LEVEL" MAX_LEVEL="$MAX_LEVEL" N_SAMPLES="$N_SAMPLES" \
  DAT_FILE="$DAT_FILE" PRM_FILE="$PRM_FILE" CKPT_FILE="$CKPT_FILE" \
  mpirun --oversubscribe -np "$NRANKS" "$BIN" \
    --gtest_filter='MPISquareTest.GradedCovarianceSelfConvergence' \
    >> "$LOG_FILE" 2>&1
  rc=$?

  if [[ -s "$DAT_FILE" ]]; then
    echo "===== COMPLETE: dat produced after $attempt attempt(s) (rc=$rc) =====" | tee -a "$LOG_FILE"
    exit 0
  fi

  echo "----- attempt $attempt died (rc=$rc), no dat yet; resuming from checkpoint -----" | tee -a "$LOG_FILE"
  if [[ -f "$CKPT_FILE" ]]; then
    echo "checkpoint:" | tee -a "$LOG_FILE"; cat "$CKPT_FILE" | tee -a "$LOG_FILE"
  fi
done

echo "===== GAVE UP after $MAX_RELAUNCH attempts =====" | tee -a "$LOG_FILE"
exit 1
