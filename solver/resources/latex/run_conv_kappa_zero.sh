#!/bin/bash
# run_convergence.sh — Run convergence tests with varying MPI core counts per level
# Usage: ./run_convergence.sh [path/to/build]
#
# Level 0 -> 2 cores, Level 1 -> 4 cores, Level 2 -> 8 cores, Level > 2 -> 16 cores

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LATEX_DIR="$SCRIPT_DIR"

# Accept build directory as argument, otherwise look for ../../../build
BUILD_DIR="${1:-$(cd "$SCRIPT_DIR/../../../build" 2>/dev/null && pwd)}"
TEST_BIN="$BUILD_DIR/tests/mpi-tests"

if [ ! -x "$TEST_BIN" ]; then
    echo "ERROR: Test binary not found at $TEST_BIN"
    echo "Usage: $0 [path/to/build]"
    exit 1
fi

FILTER="MPIConvergenceTest.KappaZeroPlotData"
N_LEVELS=5

# Directory for VTU/PVTU output files (keeps latex/ clean)
OUTPUT_DIR="$LATEX_DIR/output_files"
mkdir -p "$OUTPUT_DIR"

# Core counts per level
get_np() {
    local level=$1
    if   [ "$level" -eq 0 ]; then echo 2
    elif [ "$level" -eq 1 ]; then echo 4
    elif [ "$level" -eq 2 ]; then echo 8
    else                          echo 16
    fi
}

# Clear old data files
rm -f "$LATEX_DIR"/conv_kappa_zero_s03.dat "$LATEX_DIR"/conv_kappa_zero_s05.dat "$LATEX_DIR"/conv_kappa_zero_s07.dat
rm -f "$OUTPUT_DIR"/*.vtu "$OUTPUT_DIR"/*.pvtu "$OUTPUT_DIR"/*.vtk

for s in 0.3 0.5 0.7; do
    echo "========================================"
    echo "  s = $s"
    echo "========================================"
    for level in $(seq 0 $((N_LEVELS - 1))); do
        np=$(get_np "$level")
        echo "--- Level $level with $np MPI processes ---"
        (cd "$OUTPUT_DIR" && S_VALUE=$s LEVEL=$level mpirun -np "$np" "$TEST_BIN" --gtest_filter="$FILTER") 2>&1 | \
            grep -E "^(s=|\[|   )" || true
        echo ""
    done
done

echo "========================================"
echo "Done. Data files:"
ls -la "$LATEX_DIR"/conv_kappa_zero_s0*.dat 2>/dev/null
echo ""
echo "To generate the plot: cd $LATEX_DIR && pdflatex conv_kappa_zero_plot.tex"
echo "========================================"
