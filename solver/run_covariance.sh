#!/usr/bin/env bash
# Run the covariance / inverse-problem binary (mpi_main_covariance) with MPI.
#   ./run_covariance.sh <prm_file> [n_cores]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"

OMPI=/home/ruzayqhm/spack/opt/spack/linux-ubuntu20.04-cascadelake/gcc-9.4.0/openmpi-5.0.3-q4az63nspipnapw6j6khgjztynch4pls
MPIRUN="$OMPI/bin/mpirun"

MKL_DIR=/opt/intel/oneapi/mkl/2024.1/lib
export LD_PRELOAD="$MKL_DIR/libmkl_core.so:$MKL_DIR/libmkl_gnu_thread.so:$MKL_DIR/libmkl_gf_lp64.so"
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1

PRM_FILE="${1:-$SCRIPT_DIR/resources/tests/mpi_ma_covariance.prm}"
N_CORES="${2:-8}"

if [[ ! "$PRM_FILE" = /* ]]; then
    PRM_FILE="$(pwd)/$PRM_FILE"
fi
if [[ ! -f "$PRM_FILE" ]]; then
    echo "ERROR: Parameter file not found: $PRM_FILE"
    exit 1
fi

EXECUTABLE="$BUILD_DIR/source/mpi_main_covariance"
if [[ ! -x "$EXECUTABLE" ]]; then
    echo "ERROR: Executable not found. Run 'make -j mpi_main_covariance' in $BUILD_DIR first."
    exit 1
fi

cd "$BUILD_DIR"
"$MPIRUN" --oversubscribe -np "$N_CORES" "$EXECUTABLE" "$PRM_FILE"
