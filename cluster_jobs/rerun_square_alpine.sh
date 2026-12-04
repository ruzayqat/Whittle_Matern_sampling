#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_square
#SBATCH --output=%x_%j.log
#
# [build + light run] Square sampling experiment of Section 5.2.1 (Fig. 3 and
# the square profiles of the supplement): builds mpi-tests into
# solver/build_tests (once) and draws N_SAMPLES samples with
# MPISquareTest.GenerateSamples on 4 MPI ranks (unpreconditioned CG,
# s = 0.55 / 0.9, kappa = 0.7; solver/resources/tests/experiment_b_square_sampling.prm).
# The VTU files go to $WM_RUNS/rerun_square_<job id>/output_results.
# Usage (from the repository root): sbatch [site flags] cluster_jobs/rerun_square_alpine.sh
#   CURC Alpine: -A <account> -p acpu --qos=cpu-normal
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
NP=${MAKE_NP:-${SLURM_CPUS_PER_TASK:-8}}
BD=${BUILD_DIR:-build_tests}
echo "==== mpi-tests ($BD) on $(hostname), $(date)"
mkdir -p $WM_REPO/solver/$BD && cd $WM_REPO/solver/$BD
EIGEN_CMAKE=$(dirname $(find ${EIGEN_ROOT:-${CURC_EIGEN_ROOT:-/curc/sw/install/eigen}} -name Eigen3Config.cmake 2>/dev/null | head -1))
if [ ! -f CMakeCache.txt ]; then
  cmake -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
        -DDEAL_II_DIR=$DEAL_II_DIR -DGMSH_DIR=$GMSH_DIR \
        -DEigen3_DIR=$EIGEN_CMAKE -DGTest_DIR=$GTEST_ROOT/lib64/cmake/GTest \
        -DCMAKE_CXX_FLAGS="-fopenmp" \
        .. > $WM_SW/solver_cmake_tests.log 2>&1 || { tail -40 $WM_SW/solver_cmake_tests.log; exit 1; }
fi
set +e
make -j $NP mpi-tests > $WM_SW/solver_make_tests.log 2>&1
rc=$?
set -e
grep -E "error|Built target|Linking" $WM_SW/solver_make_tests.log | head -40 || true
[ $rc -eq 0 ] || { echo "make failed ($rc)"; tail -60 $WM_SW/solver_make_tests.log; exit $rc; }
ls -la tests/mpi-tests
W=${OUT_DIR:-$WM_RUNS/rerun_square_${SLURM_JOB_ID:-$$}}
mkdir -p $W/output_results && cd $W
# the test reads a fixed parameter file: put the experiment's file there for the run, then restore it
PRM=$WM_REPO/solver/resources/tests/mpi_spde_square_test.prm
cp $PRM $W/mpi_spde_square_test.prm.saved
trap 'cp $W/mpi_spde_square_test.prm.saved $PRM' EXIT
cp $WM_REPO/solver/resources/tests/experiment_b_square_sampling.prm $PRM
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "==== sampling in $W ($(date))"
LEVEL=${LEVEL:-1} N_SAMPLES=${N_SAMPLES:-300} mpirun --bind-to none --oversubscribe -np 4 \
  $WM_REPO/solver/$BD/tests/mpi-tests --gtest_filter=MPISquareTest.GenerateSamples
ls $W/output_results | wc -l
echo "==== done ($(date))"
