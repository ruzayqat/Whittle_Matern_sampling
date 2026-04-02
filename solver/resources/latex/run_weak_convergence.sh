#!/bin/bash
# run_weak_convergence.sh — Run weak convergence tests for constant-order SPDE
# Usage: ./run_weak_convergence.sh [path/to/build] [n_samples]
#
# Tests E[||u||^2_{L^2}] against exact sigma^2 * |Omega| for s = 0.55, 0.75, 0.9
# Level 0 -> 2 cores, Level 1 -> 4 cores, Level >= 2 -> 8 cores

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LATEX_DIR="$SCRIPT_DIR"

# Accept build directory as argument, otherwise look for ../../../build
BUILD_DIR="${1:-$(cd "$SCRIPT_DIR/../../../build" 2>/dev/null && pwd)}"
TEST_BIN="$BUILD_DIR/tests/mpi-tests"
N_SAMPLES="${2:-500}"

if [ ! -x "$TEST_BIN" ]; then
    echo "ERROR: Test binary not found at $TEST_BIN"
    echo "Usage: $0 [path/to/build] [n_samples]"
    exit 1
fi

FILTER="RandomTest.CheckConstOrderWeakConvergence"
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
rm -f "$LATEX_DIR"/weak_conv_s055.dat "$LATEX_DIR"/weak_conv_s075.dat "$LATEX_DIR"/weak_conv_s090.dat
rm -f "$OUTPUT_DIR"/*.vtu "$OUTPUT_DIR"/*.pvtu "$OUTPUT_DIR"/*.vtk

for s in 0.55 0.75 0.9; do
    echo "========================================"
    echo "  s = $s  (n_samples = $N_SAMPLES)"
    echo "========================================"
    for level in $(seq 0 $((N_LEVELS - 1))); do
        np=$(get_np "$level")
        echo "--- Level $level with $np MPI processes ---"
        (cd "$OUTPUT_DIR" && S_VALUE=$s LEVEL=$level N_SAMPLES=$N_SAMPLES \
            mpirun -np "$np" "$TEST_BIN" --gtest_filter="$FILTER") 2>&1 | \
            grep -E "^(s=|MC|\[|   |Progress)" || true
        echo ""
    done
done

echo "========================================"
echo "Done. Data files:"
ls -la "$LATEX_DIR"/weak_conv_s0*.dat 2>/dev/null
echo ""

# Generate LaTeX outputs
echo "Generating LaTeX plot and table ..."
cd "$LATEX_DIR"
if command -v pdflatex &>/dev/null; then
    pdflatex -interaction=nonstopmode weak_conv_plot.tex    2>&1 | tail -3
    pdflatex -interaction=nonstopmode weak_conv_table.tex   2>&1 | tail -3
    echo "Generated: weak_conv_plot.pdf, weak_conv_table.pdf"
else
    echo "pdflatex not found. Compile manually:"
    echo "  cd $LATEX_DIR && pdflatex weak_conv_plot.tex && pdflatex weak_conv_table.tex"
fi
echo "========================================"
