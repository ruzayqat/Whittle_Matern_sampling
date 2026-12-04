#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_solver
#SBATCH --output=%x_%j.log
#
# Build the bundled H2OPUS (MPI + OpenMP + MKL) and the solver targets.
# Usage: sbatch cluster_jobs/build_solver.sh [h2opus]   ("h2opus" forces a rebuild of H2OPUS)
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
NP=${SLURM_CPUS_PER_TASK:-8}

cd $WM_REPO/h2opus
if [ "$1" == "h2opus" ] || [ ! -f lib/libh2opus.a ]; then
  echo "==== H2OPUS ($(date))"
  cp make.inc.blanca make.inc
  make distclean > /dev/null 2>&1 || true
  cp make.inc.blanca make.inc
  make -j $NP THRUST_DIR=$WM_REPO/thrust > $WM_SW/h2opus_make.log 2>&1 || { tail -40 $WM_SW/h2opus_make.log; exit 1; }
  ls -la lib
fi

echo "==== solver ($(date))"
mkdir -p $WM_REPO/solver/build && cd $WM_REPO/solver/build
EIGEN_CMAKE=$(dirname $(find ${EIGEN_ROOT:-${CURC_EIGEN_ROOT:-/curc/sw/install/eigen}} -name Eigen3Config.cmake 2>/dev/null | head -1))
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDEAL_II_DIR=$DEAL_II_DIR -DGMSH_DIR=$GMSH_DIR \
      -DEigen3_DIR=$EIGEN_CMAKE -DGTest_DIR=$GTEST_ROOT/lib64/cmake/GTest \
      -DCMAKE_CXX_FLAGS="-fopenmp" \
      .. > $WM_SW/solver_cmake.log 2>&1 || { tail -40 $WM_SW/solver_cmake.log; exit 1; }
grep -E "Found|NOT FOUND|MKL|GTest" $WM_SW/solver_cmake.log | head -20
TARGETS=${TARGETS:-"mpi_main_likelihood mpi-tests"}
make -j $NP $TARGETS 2>&1 | grep -E "error|Error|warning: unused|Built target|Linking" | head -60
ls -la source tests 2>/dev/null | grep -E "mpi_main|tests$|mpi-tests"
echo "==== done ($(date))"
