#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=wm_kprof
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Log-likelihood profile in kappa of one region
# (revised model: detrended data, normalized field, per-region nuggets).
# Usage: sbatch profile_kappa_alpine.sh <point: history.jsonl or json> <region> k1 k2 ...
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_norm/source/mpi_main_tlr_mle}
R=$WM_REPO
D=$WM_DATA/era5_B
W=$WM_RUNS/profile_kappa_$SLURM_JOB_ID
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
POINT=$1; REGION=$2; shift 2
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo direct )}   # far-field route: route test, see README Section 6
SERVER="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=3 --near_eta=7 --max_order=0.99 --threads=64 --normalize=1 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt"
python -u $R/inverse_problem/era5_large/profile_kappa.py s.prm $W/run $POINT $REGION "$SERVER" "$@"
