#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=wm_tnorm
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Build solver/build_norm (normalized model,
# per-region nuggets) and check it: regression against the final 8-region
# point, then the normalization (dense check of the standard deviations).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
LOCK=$WM_REPO/solver/build_norm.lock
until mkdir $LOCK 2>/dev/null; do sleep 20; done
trap 'rmdir $LOCK 2>/dev/null || true' EXIT
BUILD_DIR=build_norm MAKE_NP=64 bash $WM_REPO/cluster_jobs/build_solver_alpine.sh
rmdir $LOCK
trap - EXIT
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_norm/source/mpi_main_tlr_mle}
R=$WM_REPO
D=$WM_DATA/era5_B
W=$WM_RUNS/test_norm_$SLURM_JOB_ID
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
FINAL=$WM_RUNS/final_c8_36271015/final_point.json
python -u $R/inverse_problem/era5_large/test_normalize.py regression s.prm $W/reg $FINAL $D/obs_replicates_helmert.txt
python -u $R/inverse_problem/era5_large/test_normalize.py normalized s.prm $W/norm $FINAL $D/obs_replicates_detrend.txt
grep -h "normalization" $W/norm/server.log
echo "done $(date)"
