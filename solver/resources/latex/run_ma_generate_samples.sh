#!/bin/bash
# =============================================================================
# Run MPIMaTest.GenerateSamples then produce a PlotOverLine figure.
#
# Usage:
#   [LEVEL=1] [N_SAMPLES=100] [NP=4] [BUILD_DIR=../../../build] \
#     bash run_ma_generate_samples.sh
#
# Outputs (inside ${BUILD_DIR}/tests/output_results/):
#   ma_sample_l${LEVEL}_*.pvtu
#   ma_mean_l${LEVEL}_00.pvtu
#   ma_samples_l${LEVEL}_line.csv
#   ma_samples_l${LEVEL}_line.png
#   ma_samples_l${LEVEL}_line.pdf
# =============================================================================

set -euo pipefail

LEVEL="${LEVEL:-1}"
N_SAMPLES="${N_SAMPLES:-100}"
NP="${NP:-4}"
BUILD_DIR="${BUILD_DIR:-../../../build}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$(cd "${SCRIPT_DIR}/${BUILD_DIR}" && pwd)"
TEST_BIN="${BUILD_DIR}/tests/mpi-tests"
PYTHON_SCRIPT="${SCRIPT_DIR}/../python/plot_samples_over_line.py"
OUTPUT_DIR="${BUILD_DIR}/tests/output_results"

if [[ ! -f "${TEST_BIN}" ]]; then
  echo "ERROR: test binary not found: ${TEST_BIN}"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "MPIMaTest.GenerateSamples"
echo "  LEVEL     = ${LEVEL}"
echo "  N_SAMPLES = ${N_SAMPLES}"
echo "  NP        = ${NP}"
echo "  OUTPUT    = ${OUTPUT_DIR}"
echo "============================================================"

pushd "${BUILD_DIR}/tests" > /dev/null
LEVEL="${LEVEL}" N_SAMPLES="${N_SAMPLES}" \
  mpirun -np "${NP}" "${TEST_BIN}" \
    --gtest_filter="MPIMaTest.GenerateSamples" \
    2>&1 | tee "${OUTPUT_DIR}/ma_generate_l${LEVEL}.log"
popd > /dev/null

echo ""
echo "Samples written to: ${OUTPUT_DIR}"

PLOT_CMD=""
if command -v pvpython &> /dev/null; then
  PLOT_CMD="pvpython"
elif [[ -x "/Applications/ParaView.app/Contents/bin/pvpython" ]]; then
  PLOT_CMD="/Applications/ParaView.app/Contents/bin/pvpython"
else
  for candidate in /Applications/ParaView*.app/Contents/bin/pvpython; do
    if [[ -x "${candidate}" ]]; then
      PLOT_CMD="${candidate}"
      break
    fi
  done
fi

if [[ -z "${PLOT_CMD}" ]] && command -v python3 &> /dev/null; then
  PLOT_CMD="python3"
fi

if [[ -z "${PLOT_CMD}" ]]; then
  echo "WARNING: Neither pvpython nor python3 found. Skipping plot step."
  exit 0
fi

echo ""
echo "============================================================"
echo "Generating PlotOverLine figure with ${PLOT_CMD} ..."
echo "============================================================"

pushd "${OUTPUT_DIR}" > /dev/null
if ! "${PLOT_CMD}" "${PYTHON_SCRIPT}" "${LEVEL}" "${OUTPUT_DIR}"; then
  popd > /dev/null
  echo "WARNING: PlotOverLine step failed. Samples were generated."
  exit 0
fi
popd > /dev/null

echo ""
echo "Done. Plot artifacts in ${OUTPUT_DIR}:"
[[ -f "${OUTPUT_DIR}/ma_samples_l${LEVEL}_line.csv" ]] && echo "  ma_samples_l${LEVEL}_line.csv"
[[ -f "${OUTPUT_DIR}/ma_samples_l${LEVEL}_line.png" ]] && echo "  ma_samples_l${LEVEL}_line.png"
[[ -f "${OUTPUT_DIR}/ma_samples_l${LEVEL}_line.pdf" ]] && echo "  ma_samples_l${LEVEL}_line.pdf"
