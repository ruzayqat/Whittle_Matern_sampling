#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120000M
#SBATCH --time=01:30:00
#SBATCH --job-name=wm_build_alp
#SBATCH --output=%x_%j.log
#
# [build job] Build the TLR
# likelihood server into solver/build_alpine, separate from solver/build (the
# binary that running fits use).  Usage: sbatch cluster_jobs/build_solver_alpine.sh
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
NP=${MAKE_NP:-${SLURM_CPUS_PER_TASK:-8}}
echo "==== solver (${BUILD_DIR:-build_alpine}) on $(hostname), $(date)"
BD=${BUILD_DIR:-build_alpine}
mkdir -p $WM_REPO/solver/$BD && cd $WM_REPO/solver/$BD
EIGEN_CMAKE=$(dirname $(find ${EIGEN_ROOT:-${CURC_EIGEN_ROOT:-/curc/sw/install/eigen}} -name Eigen3Config.cmake 2>/dev/null | head -1))
if [ ! -f CMakeCache.txt ]; then
  cmake -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
        -DDEAL_II_DIR=$DEAL_II_DIR -DGMSH_DIR=$GMSH_DIR \
        -DEigen3_DIR=$EIGEN_CMAKE -DGTest_DIR=$GTEST_ROOT/lib64/cmake/GTest \
        -DCMAKE_CXX_FLAGS="-fopenmp" \
        .. > $WM_SW/solver_cmake_alpine.log 2>&1 || { tail -40 $WM_SW/solver_cmake_alpine.log; exit 1; }
fi
set +e
make -j $NP mpi_main_tlr_mle > $WM_SW/solver_make_alpine.log 2>&1
rc=$?
set -e
grep -E "error|Built target|Linking" $WM_SW/solver_make_alpine.log | head -60 || true
[ $rc -eq 0 ] || { echo "make failed ($rc)"; tail -60 $WM_SW/solver_make_alpine.log; exit $rc; }
ls -la source/mpi_main_tlr_mle
echo "==== done ($(date))"
