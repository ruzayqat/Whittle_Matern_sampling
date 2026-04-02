#!/bin/bash
# =============================================================================
# Run square-domain solution self-convergence and plot error vs ndofs.
#
# Default setup computes 3 errors using one finest-level sampling pass
# over levels 0..2.
# Override with env vars, e.g.:
#   N_SAMPLES=500 MIN_LEVEL=0 LEVEL=4 bash run_square_solution_convergence.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
TEST_BIN="${BUILD_DIR}/tests/mpi-tests"

N_SAMPLES="${N_SAMPLES:-500}"
MIN_LEVEL="${MIN_LEVEL:-0}"
LEVEL="${LEVEL:-2}"

# NP policy by coarse level index value:
# level 0 -> 2, 1 -> 4, 2 -> 8, 3 -> 8, >=4 -> 16
NP_POLICY="${NP_POLICY:-2 4 8 8 16}"

DAT_FILE="${DAT_FILE:-${SCRIPT_DIR}/square_sol_conv.dat}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/square_sol_conv.log}"

PLOT_SCRIPT="${ROOT_DIR}/solver/resources/python/plot_square_solution_convergence.py"

get_np() {
  local level="$1"
  local -a arr
  read -r -a arr <<< "${NP_POLICY}"

  if (( level < ${#arr[@]} )); then
    echo "${arr[$level]}"
  else
    local last_index=$(( ${#arr[@]} - 1 ))
    echo "${arr[$last_index]}"
  fi
}

pick_plot_python() {
  if command -v python3 >/dev/null 2>&1; then
    echo "python3"
    return
  fi

  if command -v pvpython >/dev/null 2>&1; then
    echo "pvpython"
    return
  fi

  for candidate in /Applications/ParaView*.app/Contents/bin/pvpython; do
    if [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return
    fi
  done

  echo ""
}

if [[ ! -x "${TEST_BIN}" ]]; then
  echo "ERROR: test binary not found: ${TEST_BIN}"
  echo "Build first: cmake --build ${BUILD_DIR} --target mpi-integral_fractional_laplaican-tests"
  exit 1
fi

mkdir -p "$(dirname "${DAT_FILE}")"
: > "${DAT_FILE}"
: > "${LOG_FILE}"

echo "============================================================"
echo "Square Solution Self-Convergence"
echo "  BUILD_DIR      = ${BUILD_DIR}"
echo "  N_SAMPLES      = ${N_SAMPLES}"
echo "  MIN_LEVEL      = ${MIN_LEVEL}"
echo "  LEVEL (finest) = ${LEVEL}"
echo "  DAT_FILE       = ${DAT_FILE}"
echo "  LOG_FILE       = ${LOG_FILE}"
echo "============================================================"

np="$(get_np "${LEVEL}")"
echo ""
echo "--- One-pass run: MIN_LEVEL=${MIN_LEVEL}, LEVEL=${LEVEL}, NP=${np} ---"

run_status=0
if ! MIN_LEVEL="${MIN_LEVEL}" LEVEL="${LEVEL}" N_SAMPLES="${N_SAMPLES}" DAT_FILE="${DAT_FILE}" \
    mpirun -np "${np}" "${TEST_BIN}" \
    --gtest_filter="MPISquareTest.SolutionSelfConvergence" \
    2>&1 | tee -a "${LOG_FILE}"; then
  run_status=1
fi

echo "" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"
echo "Run summary:" | tee -a "${LOG_FILE}"
if [[ "${run_status}" -eq 0 ]]; then
  echo "  Status:            success" | tee -a "${LOG_FILE}"
else
  echo "  Status:            failed" | tee -a "${LOG_FILE}"
fi
echo "  Data file:         ${DAT_FILE}" | tee -a "${LOG_FILE}"
echo "  Log file:          ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"

if [[ "${run_status}" -ne 0 ]]; then
  exit 1
fi

plot_python="$(pick_plot_python)"
if [[ -z "${plot_python}" ]]; then
  echo "WARNING: No python3/pvpython found. Skipping convergence plot generation." | tee -a "${LOG_FILE}"
  exit 0
fi

if [[ ! -f "${PLOT_SCRIPT}" ]]; then
  echo "WARNING: Plot script not found: ${PLOT_SCRIPT}" | tee -a "${LOG_FILE}"
  exit 0
fi

echo "" | tee -a "${LOG_FILE}"
echo "Generating convergence plot with ${plot_python} ..." | tee -a "${LOG_FILE}"
"${plot_python}" "${PLOT_SCRIPT}" "${DAT_FILE}" "square_sol_conv" 2>&1 | tee -a "${LOG_FILE}"

echo "Done." | tee -a "${LOG_FILE}"
