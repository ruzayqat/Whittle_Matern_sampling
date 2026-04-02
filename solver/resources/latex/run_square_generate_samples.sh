#!/bin/bash
# =============================================================================
# Run MPISquareTest.GenerateSamples then produce a PlotOverLine figure
# via ParaView.
#
# Usage:
#   [LEVEL=1] [N_SAMPLES=100] [NP=4] [BUILD_DIR=../../../build] bash run_square_generate_samples.sh
#
# Outputs (written inside ${BUILD_DIR}/tests/output_results/):
#   square_sample_l${LEVEL}_*.pvtu   — per-sample VTU files
#   square_mean_l${LEVEL}_00.pvtu   — sample mean VTU file
#
# Outputs (written in the current working directory after pvpython):
#   square_samples_l${LEVEL}_line.csv
#   square_samples_l${LEVEL}_line.png
#   square_samples_l${LEVEL}_line.pdf
# =============================================================================

set -euo pipefail

LEVEL="${LEVEL:-1}"
N_SAMPLES="${N_SAMPLES:-100}"
NP="${NP:-4}"
BUILD_DIR="${BUILD_DIR:-../../../build}"

# Resolve paths
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$(cd "${SCRIPT_DIR}/${BUILD_DIR}" && pwd)"
TEST_BIN="${BUILD_DIR}/tests/mpi-tests"
PYTHON_SCRIPT="${SCRIPT_DIR}/../python/plot_square_samples_over_line.py"
OUTPUT_DIR="${BUILD_DIR}/tests/output_results"

# Verify the test binary exists
if [[ ! -f "${TEST_BIN}" ]]; then
  echo "ERROR: test binary not found: ${TEST_BIN}"
  echo "       Build the project first: cmake --build ${BUILD_DIR} --target mpi-integral_fractional_laplaican-tests"
  exit 1
fi

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "MPISquareTest.GenerateSamples"
echo "  LEVEL     = ${LEVEL}"
echo "  N_SAMPLES = ${N_SAMPLES}"
echo "  NP        = ${NP}"
echo "  OUTPUT    = ${OUTPUT_DIR}"
echo "============================================================"

# Run the test from within the tests/ directory so that output_results/ is
# created relative to there (matching the path used inside the C++ code).
pushd "${BUILD_DIR}/tests" > /dev/null
  LEVEL="${LEVEL}" N_SAMPLES="${N_SAMPLES}" \
    mpirun -np "${NP}" "${TEST_BIN}" \
      --gtest_filter="MPISquareTest.GenerateSamples" \
      2>&1 | tee "${OUTPUT_DIR}/square_generate_l${LEVEL}.log"
popd > /dev/null

echo ""
echo "Samples written to: ${OUTPUT_DIR}"

# ---------------------------------------------------------------------------
# ParaView PlotOverLine
# ---------------------------------------------------------------------------
PLOT_CMD=""
if command -v pvpython &> /dev/null; then
  PLOT_CMD="pvpython"
elif [[ -x "/Applications/ParaView.app/Contents/bin/pvpython" ]]; then
  PLOT_CMD="/Applications/ParaView.app/Contents/bin/pvpython"
else
  # Match versioned app bundles, e.g. /Applications/ParaView-5.12.0-RC1.app
  for candidate in /Applications/ParaView*.app/Contents/bin/pvpython; do
    if [[ -x "${candidate}" ]]; then
      PLOT_CMD="${candidate}"
      break
    fi
  done
fi

if [[ -z "${PLOT_CMD}" ]] && command -v python3 &> /dev/null; then
  # Fallback: script can run with VTK+matplotlib when ParaView is unavailable.
  PLOT_CMD="python3"
fi

if [[ -z "${PLOT_CMD}" ]]; then
  echo "WARNING: Neither pvpython nor python3 found on PATH. Skipping PlotOverLine plot."
  exit 0
fi

echo ""
echo "============================================================"
echo "Generating PlotOverLine figure with ${PLOT_CMD} ..."
echo "============================================================"
if ! "${PLOT_CMD}" "${PYTHON_SCRIPT}" "${LEVEL}" "${OUTPUT_DIR}"; then
  echo "WARNING: PlotOverLine step failed. Samples were generated, but no plot files were produced."
  exit 0
fi

echo ""
if [[ -f "${OUTPUT_DIR}/square_samples_l${LEVEL}_line.csv" || \
      -f "${OUTPUT_DIR}/square_samples_l${LEVEL}_line.png" || \
      -f "${OUTPUT_DIR}/square_samples_l${LEVEL}_line.pdf" ]]; then
  echo "Done. Plot artifacts in ${OUTPUT_DIR}:"
  [[ -f "${OUTPUT_DIR}/square_samples_l${LEVEL}_line.csv" ]] && echo "  square_samples_l${LEVEL}_line.csv"
  [[ -f "${OUTPUT_DIR}/square_samples_l${LEVEL}_line.png" ]] && echo "  square_samples_l${LEVEL}_line.png"
  [[ -f "${OUTPUT_DIR}/square_samples_l${LEVEL}_line.pdf" ]] && echo "  square_samples_l${LEVEL}_line.pdf"
else
  echo "WARNING: Plot command finished but no plot artifacts were found in ${OUTPUT_DIR}."
fi
