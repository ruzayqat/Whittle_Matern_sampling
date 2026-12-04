# Environment of the Slurm job scripts in this folder. Every job script starts with
#   WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}; source $WM_REPO/cluster_jobs/env.sh
# so submit them from the repository root (sbatch cluster_jobs/<script>.sh ...) or export WM_REPO.
#
# Account, partition and QoS are not set in the scripts. Give them to sbatch (-A, -p, --qos) or set
# SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS; see cluster_jobs/README.md.
#
# Every variable below can be set before sourcing:
#   WM_REPO     this repository
#   WM_ROOT     project folder that holds the repository, sw/, data/ and runs/ (default: the repository's parent)
#   WM_SW       dependencies, Python environment and build logs   (default $WM_ROOT/sw)
#   WM_DATA     ERA5 data, meshes and region labels               (default $WM_ROOT/data)
#   WM_RUNS     results of fits and sampling runs                 (default $WM_ROOT/runs)
#   WM_SCRATCH  benchmarks and validation runs                    (default $SCRATCH/whittle_matern_runs,
#               /scratch/alpine/$USER/whittle_matern_runs if that exists, else $WM_ROOT/scratch)
#   WM_MODULES  environment modules to load (names as on CU Boulder CURC; set it empty to load none)
WM_MODULES=${WM_MODULES-"gcc/11.2.0 openmpi/4.1.1 mkl/2022.0.2 gsl/2.7 cmake/3.27.7 eigen/3.4.0"}
if [ -n "$WM_MODULES" ] && command -v module >/dev/null 2>&1; then
  module purge >/dev/null 2>&1
  module load $WM_MODULES >/dev/null 2>&1
fi
export WM_REPO=${WM_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export WM_ROOT=${WM_ROOT:-$(dirname "$WM_REPO")}
export WM_SW=${WM_SW:-$WM_ROOT/sw}
export WM_DATA=${WM_DATA:-$WM_ROOT/data}
export WM_RUNS=${WM_RUNS:-$WM_ROOT/runs}
if [ -z "$WM_SCRATCH" ]; then
  if [ -n "$SCRATCH" ]; then
    WM_SCRATCH=$SCRATCH/whittle_matern_runs
  elif [ -d "/scratch/alpine/$USER" ]; then
    WM_SCRATCH=/scratch/alpine/$USER/whittle_matern_runs
  else
    WM_SCRATCH=$WM_ROOT/scratch
  fi
fi
export WM_SCRATCH
export DEAL_II_DIR=${DEAL_II_DIR:-$WM_SW/dealii-9.6.2}
export GMSH_DIR=${GMSH_DIR:-$WM_SW/gmsh-4.12.2-Linux64-sdk}
export GTEST_ROOT=${GTEST_ROOT:-$WM_SW/gtest-1.14.0}
export LD_LIBRARY_PATH=$WM_SW/trilinos-13.4.1/lib:$WM_SW/trilinos-13.4.1/lib64:$WM_SW/p4est-2.8.6/lib:$WM_SW/muparser-2.3.4/lib64:$GMSH_DIR/lib:$GTEST_ROOT/lib64:$DEAL_II_DIR/lib:$WM_REPO/h2opus/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYENV=${PYENV:-$WM_SW/pyenv}

# wm_prm IN OUT: copy a .prm file and point its "Domain mesh file" at this installation. Replaces the
# placeholders @WM_DATA@ and @WM_REPO@, and an absolute path prefix ending in /data/ by $WM_DATA/.
wm_prm() {
  sed -e "s#@WM_DATA@#$WM_DATA#g" -e "s#@WM_REPO@#$WM_REPO#g" \
      -e "s#^\( *set Domain mesh file *= *\)[^ ]*/data/#\1$WM_DATA/#" "$1" > "$2"
}
