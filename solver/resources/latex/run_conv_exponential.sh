#!/bin/bash
# run_conv_exponential.sh — Run exponential-function convergence tests
# Usage: ./run_conv_exponential.sh [path/to/build]
#
# Level 0 -> 2 cores, Level 1 -> 4 cores, Level 2 -> 8 cores, Level > 2 -> 16 cores

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LATEX_DIR="$SCRIPT_DIR"

if [ -n "$1" ]; then
    BUILD_DIR="$1"
elif [ -x "$SCRIPT_DIR/../../../../build/tests/mpi-tests" ]; then
    BUILD_DIR="$(cd "$SCRIPT_DIR/../../../../build" 2>/dev/null && pwd)"
else
    BUILD_DIR="$(cd "$SCRIPT_DIR/../../../build" 2>/dev/null && pwd)"
fi

TEST_BIN="$BUILD_DIR/tests/mpi-tests"

if [ ! -x "$TEST_BIN" ]; then
    echo "ERROR: Test binary not found at $TEST_BIN"
    echo "Usage: $0 [path/to/build]"
    exit 1
fi

FILTER="MPIConvergenceTest.ExponentialFunctionPlotData"
N_LEVELS="${N_LEVELS:-5}"

OUTPUT_DIR="$LATEX_DIR/output_files"
mkdir -p "$OUTPUT_DIR"

get_np() {
    local level=$1
    if   [ "$level" -eq 0 ]; then echo 2
    elif [ "$level" -eq 1 ]; then echo 4
    elif [ "$level" -eq 2 ]; then echo 8
    else                          echo 16
    fi
}

rm -f "$LATEX_DIR"/conv_exponential_s03.dat "$LATEX_DIR"/conv_exponential_s05.dat "$LATEX_DIR"/conv_exponential_s07.dat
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
ls -la "$LATEX_DIR"/conv_exponential_s0*.dat 2>/dev/null
echo ""
echo "To generate the plot: cd $LATEX_DIR && pdflatex conv_exponential_plot.tex"
echo "========================================"