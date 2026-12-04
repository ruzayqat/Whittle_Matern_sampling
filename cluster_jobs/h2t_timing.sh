#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --job-name=wm_h2t
#SBATCH --output=%x_%j.log
#
# Timing of the TLR likelihood server with --assembly=direct (dense A) and
# --assembly=h2 (TLR(A) tile by tile: Chebyshev interpolation of the
# region-pair kernels for admissible tile pairs, no dense A, TLR products in
# Algorithm 1 and in the refined solves): one outer step and one inner
# evaluation on the coastal MA mesh and on the eight-region c8 mesh, for
# several ranks x threads splits of the node in the MPI (assembly) phase; the
# TLR phase uses all CPUs of the node on rank 0.  No dense checks, no dumps.
#
# Usage (from the repository root, after building solver/build_h2r, e.g. with h2r_validate.sh):
#   sbatch [site flags] cluster_jobs/h2t_timing.sh [tests (default "ma c8")] [configs (default "32x2 64x1")]
#   CURC Alpine (64 cores): -A <account> -p amem --qos=mem-normal --constraint=64c
# Environment: H2T_VARIANTS="direct h2" ("name+option=value" adds a server option, e.g. h2+eps_tiles=1e-10),
#   H2R_BUILD_DIR=build_h2r.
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
TESTS=${1:-"ma c8"}
CONFIGS=${2:-"32x2 64x1"}
VARIANTS=${H2T_VARIANTS:-"direct h2"}
BIN=$R/solver/${H2R_BUILD_DIR:-build_h2r}/source/mpi_main_tlr_mle
ls -la $BIN
NCPU=$(( ${SLURM_NTASKS:-64} * ${SLURM_CPUS_PER_TASK:-1} ))
W=$WM_SCRATCH/h2t_${SLURM_JOB_ID:-$$}
mkdir -p $W && cd $W
echo "==== h2 TLR timing on $(hostname), $(date), repo $R, tests: $TESTS, configs: $CONFIGS, $NCPU CPUs"
SA="--tile=512 --threads=$NCPU --near=table"
sed "s#set Domain mesh file .*#set Domain mesh file = $R/solver/resources/gmsh/ma_domain_fine.vtk#" \
    $R/solver/resources/tests/mle_base_era5_fine.prm > ma.prm
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
D=$WM_DATA/era5_B
for cfg in $CONFIGS; do
  NP=${cfg%x*}
  export SLURM_CPUS_PER_TASK=${cfg#*x}
  CHECK="python -u $R/cluster_jobs/h2r_check.py --binary $BIN --np $NP --no_dump --inner"
  for T in $TESTS; do
    echo "==== $T, $NP ranks x $SLURM_CPUS_PER_TASK threads ($(date))"
    case $T in
      ma)
        $CHECK --prm ma.prm --work $W/ma_$cfg --regions "1,3;2,4" --ref 1 --s 0.701 0.796 --kappa 0.130 0.246 \
               --obs_coords $R/inverse_problem/mle/data/obs_coords.txt \
               --obs_replicates $R/inverse_problem/mle/data/obs_replicates.txt \
               --server_args "$SA" --variants $VARIANTS --label ma_$cfg
        ;;
      c8)
        # theta_s of the fitted eight-region model (Table 2)
        $CHECK --prm c8.prm --work $W/c8_$cfg --regions "1;2;3;4;5;6;7;8" --ref 6 \
               --s 0.786008934481088 0.6450321313886584 0.8833503774909328 0.731136996706536 \
                   0.6449381655705697 0.8625522122300395 0.99 0.99 \
               --kappa 0.005000000000000002 0.033605668741235675 0.054573161628277085 0.019231432893807913 \
                       0.03522865984190248 0.07489215953160737 0.4746049124271719 0.463400952263625 \
               --obs_coords $D/obs_coords.txt --obs_replicates $D/obs_replicates_helmert.txt \
               --server_args "$SA" --variants $VARIANTS --label c8_$cfg
        ;;
    esac
  done
done
echo "==== done ($(date))"
