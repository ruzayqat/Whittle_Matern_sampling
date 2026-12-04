#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --job-name=wm_h2r
#SBATCH --output=%x_%j.log
#
# Far-field assembly of the TLR likelihood server (mpi_main_tlr_mle): build
# solver/build_h2r and compare --assembly=h2 (TLR(A) tile by tile, no dense A)
# and --assembly=h2dense (distributed H2 coupling applied to the identity)
# with --assembly=direct (region-aware reference) at the same theta on
#   concentric  mpi_concentric_test.prm, 3 global refinements, grid observations
#   ma          coastal mesh ma_domain_fine.vtk, mle_base_era5_fine.prm
#   c8          eight-region continental mesh, mle_base_era5_C8.prm, data in $WM_DATA/era5_B
# (dense A entrywise, log det A, log det Q, log-likelihood; cluster_jobs/h2r_check.py).
#
# Usage (from the repository root):
#   sbatch [site flags] cluster_jobs/h2r_validate.sh [tests (default "concentric ma c8")]
#   CURC Alpine: -A <account> -p amem --qos=mem-normal --constraint=64c
# Environment:
#   H2R_NOBUILD=1                       use the existing build
#   H2R_BUILD_DIR=build_h2r             build directory under solver/
#   H2R_VARIANTS="direct h2 h2dense"    variants (first = reference; "name+option=value" adds a server option)
#   H2R_CHECK_ARGS="--inner --no_dump"  extra h2r_check.py flags
#   H2R_SERVER_ARGS="..."               server flags (default below)
#   H2R_NP, H2R_CPUS                    ranks and threads per rank (default: the allocation's tasks and CPUs
#                                       per task; e.g. -n 16 -c 3 on a 48-core node)
#   H2R_COMPARE="ref.bin other.bin"     compare existing dense A dumps; H2R_CHOLESKY="A.bin": dense Cholesky
set -eo pipefail
R=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $R/cluster_jobs/env.sh
export WM_REPO=$R
WM_DATA=${WM_DATA:-$WM_ROOT/data}
if [ -z "$WM_SCRATCH" ]; then
  if [ -n "$SCRATCH" ]; then WM_SCRATCH=$SCRATCH/whittle_matern_runs
  elif [ -d /scratch/alpine/$USER ]; then WM_SCRATCH=/scratch/alpine/$USER/whittle_matern_runs
  else WM_SCRATCH=$WM_ROOT/scratch; fi
fi
type wm_prm >/dev/null 2>&1 || wm_prm() { # as in cluster_jobs/env.sh
  sed -e "s#@WM_DATA@#$WM_DATA#g" -e "s#@WM_REPO@#$WM_REPO#g" \
      -e "s#^\( *set Domain mesh file *= *\)[^ ]*/data/#\1$WM_DATA/#" "$1" > "$2"; }
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so} # AMD nodes; empty on Intel
NP=${H2R_NP:-${SLURM_NTASKS:-32}}
export SLURM_CPUS_PER_TASK=${H2R_CPUS:-${SLURM_CPUS_PER_TASK:-2}}
NT=$(( NP * SLURM_CPUS_PER_TASK ))
BDIR=${H2R_BUILD_DIR:-build_h2r}
TESTS=${1:-"concentric ma c8"}
echo "==== h2r validation on $(hostname), $(date), repo $R, $NP ranks x $SLURM_CPUS_PER_TASK threads, tests: $TESTS"

if [ -z "$H2R_NOBUILD" ]; then
  mkdir -p $R/solver/$BDIR && cd $R/solver/$BDIR
  EIGEN_CMAKE=$(dirname $(find ${EIGEN_ROOT:-${CURC_EIGEN_ROOT:-/curc/sw/install/eigen}} -name Eigen3Config.cmake 2>/dev/null | head -1))
  if [ ! -f CMakeCache.txt ]; then
    cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
          -DDEAL_II_DIR=$DEAL_II_DIR -DGMSH_DIR=$GMSH_DIR -DEigen3_DIR=$EIGEN_CMAKE \
          -DGTest_DIR=$GTEST_ROOT/lib64/cmake/GTest -DCMAKE_CXX_FLAGS="-fopenmp" .. > cmake.log 2>&1 \
      || { tail -40 cmake.log; exit 1; }
  fi
  set +e
  make -j $NT mpi_main_tlr_mle > make.log 2>&1
  rc=$?
  set -e
  grep -E "error|warning: unused|Built target" make.log | head -60 || true
  [ $rc -eq 0 ] || { echo "make failed ($rc)"; tail -80 make.log; exit $rc; }
fi
BIN=$R/solver/$BDIR/source/mpi_main_tlr_mle
ls -la $BIN

W=$WM_SCRATCH/h2r_${SLURM_JOB_ID:-$$}
mkdir -p $W && cd $W
CHECK="python -u $R/cluster_jobs/h2r_check.py --binary $BIN --np $NP $H2R_CHECK_ARGS"
VARIANTS=${H2R_VARIANTS:-"direct h2 h2dense"}
SA=${H2R_SERVER_ARGS:-"--tile=512 --dense_check=1 --threads=$NT --near=table"}

if [ -n "$H2R_COMPARE" ]; then
  echo "==== compare $H2R_COMPARE ($(date))"
  python -u - $H2R_COMPARE <<EOF
import sys
sys.path.insert(0, "$R/blanca")
import h2r_check
for f in sys.argv[2:]:
    print(f, h2r_check.compare(sys.argv[1], f), flush=True)
EOF
fi
if [ -n "$H2R_CHOLESKY" ]; then
  echo "==== dense Cholesky of $H2R_CHOLESKY ($(date))"
  python -u - $H2R_CHOLESKY <<'EOF'
import os, sys
import numpy as np
f = sys.argv[1]
n = int(round((os.path.getsize(f) / 8) ** 0.5))
A = np.fromfile(f, dtype=np.float64).reshape((n, n), order="F")
try:
    L = np.linalg.cholesky(A)
    print("dense Cholesky OK, log det A =", 2 * np.log(np.diag(L)).sum(), flush=True)
except np.linalg.LinAlgError as e:
    print("dense Cholesky FAILED (A not positive definite):", e, flush=True)
EOF
fi

for T in $TESTS; do
  echo "==== $T ($(date))"
  case $T in
    concentric)
      sed "s/set Number of global refinements = .*/set Number of global refinements = 3/" \
          $R/solver/resources/tests/mpi_concentric_test.prm > concentric.prm
      # observation points on a grid inside the computational disk (r < 2)
      python - <<'EOF'
import numpy as np
h = 0.05
g = np.arange(-1.95, 1.95 + 1e-9, h)
X, Y = np.meshgrid(g, g)
m = X**2 + Y**2 < 1.9**2
xy = np.c_[X[m], Y[m]] + 1e-3 * np.array([0.37, 0.61])
np.savetxt("concentric_obs.txt", xy, fmt="%.10f")
np.savetxt("concentric_rep.txt", np.random.default_rng(1).standard_normal((len(xy), 3)), fmt="%.8f")
EOF
      $CHECK --prm concentric.prm --work $W/concentric --regions "1;2" --ref 0 \
             --s 0.55 0.9 --kappa 0.7 0.7 \
             --obs_coords $W/concentric_obs.txt --obs_replicates $W/concentric_rep.txt \
             --server_args "$SA" --variants $VARIANTS --label concentric
      ;;
    ma)
      sed "s#set Domain mesh file .*#set Domain mesh file = $R/solver/resources/gmsh/ma_domain_fine.vtk#" \
          $R/solver/resources/tests/mle_base_era5_fine.prm > ma.prm
      $CHECK --prm ma.prm --work $W/ma --regions "1,3;2,4" --ref 1 \
             --s 0.701 0.796 --kappa 0.130 0.246 \
             --obs_coords $R/inverse_problem/mle/data/obs_coords.txt \
             --obs_replicates $R/inverse_problem/mle/data/obs_replicates.txt \
             --server_args "$SA" --variants $VARIANTS --label ma_fine
      ;;
    c8)
      D=$WM_DATA/era5_B
      wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
      # theta_s of the fitted eight-region model (Table 2)
      $CHECK --prm c8.prm --work $W/c8 --regions "1;2;3;4;5;6;7;8" --ref 6 \
             --s 0.786008934481088 0.6450321313886584 0.8833503774909328 0.731136996706536 \
                 0.6449381655705697 0.8625522122300395 0.99 0.99 \
             --kappa 0.005000000000000002 0.033605668741235675 0.054573161628277085 0.019231432893807913 \
                     0.03522865984190248 0.07489215953160737 0.4746049124271719 0.463400952263625 \
             --obs_coords $D/obs_coords.txt --obs_replicates $D/obs_replicates_helmert.txt \
             --server_args "$SA" --variants $VARIANTS --label c8
      ;;
  esac
done
echo "==== done ($(date))"
