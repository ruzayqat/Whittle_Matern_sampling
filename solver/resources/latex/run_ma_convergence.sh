#!/bin/bash
# =============================================================================
# Run MA domain self-convergence tests:
#   1) Solution self-convergence: E[||u_f - P u_c||^2_M]
#   2) Covariance self-convergence: ||C_f - P C_c P^T||_F
# =============================================================================

set -euo pipefail

BUILD_DIR="${BUILD_DIR:-../../build}"
TEST_BIN="${BUILD_DIR}/tests/mpi-tests"
LATEX_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${LATEX_DIR}/../.." && pwd)"
SOL_PLOT_SCRIPT="${ROOT_DIR}/solver/resources/python/plot_ma_solution_convergence.py"

N_SAMPLES="${N_SAMPLES:-100}"

SOL_DAT="${LATEX_DIR}/ma_sol_conv.dat"
COV_DAT="${LATEX_DIR}/ma_cov_conv.dat"

# Clear old data
> "$SOL_DAT"
> "$COV_DAT"

# NP per level: power-of-2 scaling, starting from 8
SOL_NP=(8 16 16)
COV_NP=(8 16 16)

echo "================================================"
echo "MA Solution Self-Convergence (N_SAMPLES=${N_SAMPLES})"
echo "================================================"

for i in 0 1 2; do
  LEVEL=$i
  NP=${SOL_NP[$i]}
  echo "--- LEVEL=${LEVEL} (coarse=${LEVEL}, fine=$((LEVEL+1))), NP=${NP} ---"
  LEVEL=${LEVEL} N_SAMPLES=${N_SAMPLES} DAT_FILE="${SOL_DAT}" \
    mpirun -np ${NP} "${TEST_BIN}" --gtest_filter="MPIMaTest.SolutionSelfConvergence" \
    2>&1 | tee -a "${LATEX_DIR}/ma_sol_conv.log"
  echo ""
done

echo ""
echo "================================================"
echo "MA Covariance Self-Convergence"
echo "================================================"

for i in 0 1 2; do
  LEVEL=$i
  NP=${COV_NP[$i]}
  echo "--- LEVEL=${LEVEL} (coarse=${LEVEL}, fine=$((LEVEL+1))), NP=${NP} ---"
  LEVEL=${LEVEL} DAT_FILE="${COV_DAT}" \
    mpirun -np ${NP} "${TEST_BIN}" --gtest_filter="MPIMaTest.CovarianceSelfConvergence" \
    2>&1 | tee -a "${LATEX_DIR}/ma_cov_conv.log"
  echo ""
done

echo ""
echo "Done. Data files:"
echo "  Solution: ${SOL_DAT}"
echo "  Covariance: ${COV_DAT}"

if [[ -f "${SOL_PLOT_SCRIPT}" ]]; then
  echo ""
  echo "Generating MA solution convergence plot..."
  python3 "${SOL_PLOT_SCRIPT}" "${SOL_DAT}" "ma_sol_conv"
fi
