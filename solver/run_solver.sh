#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────
# run_solver.sh — convenience wrapper for running the SPDE solver with MPI
#
# Usage:
#   ./run_solver.sh <prm_file>                    # 32 cores (default)
#   ./run_solver.sh <prm_file> <n_cores>          # custom core count
#   ./run_solver.sh                               # uses default .prm
#
# Examples:
#   ./run_solver.sh resources/tests/mpi_ma_constant_order.prm
#   ./run_solver.sh resources/tests/mpi_ma_constant_order.prm 16
# ──────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"

# ── MPI ──────────────────────────────────────────────────────────────────
OMPI=/home/ruzayqhm/spack/opt/spack/linux-ubuntu20.04-cascadelake/gcc-9.4.0/openmpi-5.0.3-q4az63nspipnapw6j6khgjztynch4pls
MPIRUN="$OMPI/bin/mpirun"

# ── MKL ──────────────────────────────────────────────────────────────────
MKL_DIR=/opt/intel/oneapi/mkl/2024.1/lib
export LD_PRELOAD="$MKL_DIR/libmkl_core.so:$MKL_DIR/libmkl_gnu_thread.so:$MKL_DIR/libmkl_gf_lp64.so"
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

# ── Arguments ────────────────────────────────────────────────────────────
PRM_FILE="${1:-$SCRIPT_DIR/resources/tests/us_coastline.prm}"
N_CORES="${2:-32}"

# Convert relative path to absolute
if [[ ! "$PRM_FILE" = /* ]]; then
    PRM_FILE="$(pwd)/$PRM_FILE"
fi

if [[ ! -f "$PRM_FILE" ]]; then
    echo "ERROR: Parameter file not found: $PRM_FILE"
    exit 1
fi

EXECUTABLE="$BUILD_DIR/source/mpi_main_square"
if [[ ! -x "$EXECUTABLE" ]]; then
    echo "ERROR: Executable not found. Run 'make -j mpi_main_square' in $BUILD_DIR first."
    exit 1
fi

echo "═══════════════════════════════════════════════════════════════"
echo "  SPDE Solver"
echo "  PRM file : $PRM_FILE"
echo "  MPI cores: $N_CORES"
echo "═══════════════════════════════════════════════════════════════"

cd "$BUILD_DIR"
"$MPIRUN" --oversubscribe -np "$N_CORES" "$EXECUTABLE" "$PRM_FILE"
