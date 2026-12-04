#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=7-00:00:00
#SBATCH --job-name=wm_c8alp
#SBATCH --output=%x_%j.log
#
# 8-region (data-driven, year-round) nested MLE on one exclusive node,
# resumed from the best point of mle_c8_r1, followed by a
# polishing stage (small outer steps, inner budget 150).  July anomalies (45
# Helmert contrasts), local-order Duffy rules (Gauss 4/9), s_r in [0.51, 0.99].
# Env: REPS (replicates file in data/era5_B, default obs_replicates_helmert.txt),
# NEAR_XI/NEAR_ETA, MAXFUN, RHOBEG, RHOEND, INNER_MAXFUN, INNER_RHOEND, POLISH, INIT.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
# AMD EPYC nodes: MKL CPU-dispatch fix and the per-rank threads of the density sum
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
R=$WM_REPO
D=$WM_DATA/era5_B
NP=32
EPS=${EPS:-1e-10}
W=$WM_RUNS/mle_c8_${1:-r2}
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo direct )}   # far-field route: route test, see README Section 6
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-4} --near_eta=${NEAR_ETA:-9} --threads=64 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/${REPS:-obs_replicates_helmert.txt}"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm c8.prm --work $W --np $NP \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" \
   --init_from ${INIT:-$WM_RUNS/mle_c8_r1/history.jsonl} \
   --s_lo 0.51 --s_hi 0.99 --maxfun ${MAXFUN:-400} --rhobeg ${RHOBEG:-0.08} --rhoend ${RHOEND:-1e-3} \
   --inner_maxfun ${INNER_MAXFUN:-90} --inner_rhoend ${INNER_RHOEND:-2e-4} --polish_maxfun ${POLISH:-150} --polish_inner_maxfun 150
