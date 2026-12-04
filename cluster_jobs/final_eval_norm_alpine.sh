#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=wm_finaln
#SBATCH --output=%x_%j.log
#
# [one exclusive node] High-accuracy re-evaluation of the best point of a fit
# of the revised eight-region model (44 detrended REML contrasts, normalized
# latent field, one nugget per region): near-field Gauss orders 4/9 and an
# inner search started at the stored scale ratios and nuggets with a large
# budget and a tight tolerance.  Writes final_point.json.
#
# Usage (from the repository root):
#   sbatch [site flags] cluster_jobs/final_eval_norm_alpine.sh <history.jsonl> [tag]
#   CURC Alpine: -A <account> -p amem --qos=mem-normal --constraint=64c
# Env: ASSEMBLY (h2 | direct; default h2), TLR_BINARY (solver/build_h2r), INNER_MAXFUN (400),
#      NEAR_XI (4), NEAR_ETA (9), EPS (1e-12: with 1e-10 the model standard deviations of the
#      normalization are accurate to 5e-6 only and the log-likelihood to about 1.5; with 1e-12 to 9e-9 and 1e-3).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
NP=${SLURM_NTASKS:-32}
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-2}
NCPU=$(( NP * SLURM_CPUS_PER_TASK ))
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_h2r/source/mpi_main_tlr_mle}
R=$WM_REPO
D=$WM_DATA/era5_B
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo h2 )}   # far-field route: route test, see README Section 6
HIST=$1
[ -f "$HIST" ] || { echo "usage: final_eval_norm_alpine.sh <history.jsonl> [tag]"; exit 1; }
W=$WM_RUNS/final_c8_norm_${2:-$ASSEMBLY}_$SLURM_JOB_ID
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
EPS=${EPS:-1e-12}   # TLR tolerances (A, Q, factorizations)
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
echo "final evaluation of $HIST on $(hostname): $NP ranks x $SLURM_CPUS_PER_TASK threads, assembly $ASSEMBLY, binary $TLR_BINARY"
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-4} --near_eta=${NEAR_ETA:-9} --max_order=0.99 --threads=$NCPU --normalize=1 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm s.prm --work $W --np $NP \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" --from_best $HIST \
   --inner_maxfun ${INNER_MAXFUN:-400} --inner_rhobeg 0.05 --inner_rhoend 1e-4
