#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=7-00:00:00
#SBATCH --job-name=wm_c8h2
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Continuation leg of the eight-region fit of the revised
# model (44 detrended REML contrasts, normalized latent field, one nugget per
# region; see run_mle_c8_norm_alpine.sh) with the tile-wise assembly
# --assembly=h2: TLR(A) is built tile by tile and A is never formed.
# The search resumes from the best point of INIT: (s, kappa), the scale
# ratios and the nuggets, with a warm inner start.
#
# Usage (from the repository root, after building solver/build_h2r):
#   INIT=<history.jsonl or final_point.json> sbatch [site flags] cluster_jobs/run_mle_c8_norm_h2_alpine.sh <tag>
#   CURC Alpine: -A <account> -p amem --qos=mem-long --constraint=64c
#   64 ranks x 1 thread instead of 32 x 2: add --ntasks=64 --cpus-per-task=1
# Env: INIT (required), ASSEMBLY (h2), MAXFUN, RHOBEG, RHOEND, INNER_MAXFUN, INNER_RHOBEG, NEAR_XI, NEAR_ETA,
#      INNER_STALL_EVALS (20; 0 = no early stop), INNER_STALL_TOL (5), INNER_MINFUN (40),
#      EPS (1e-10; 1e-12 for a final polish, about 40% slower per inner evaluation), TLR_BINARY (solver/build_h2r).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
NP=${SLURM_NTASKS:-32}
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-2}
NCPU=$(( NP * SLURM_CPUS_PER_TASK ))
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_h2r/source/mpi_main_tlr_mle}
[ -n "$INIT" ] || { echo "INIT (history.jsonl or final_point.json of the previous leg) is required"; exit 1; }
R=$WM_REPO
D=$WM_DATA/era5_B
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo h2 )}   # far-field route: route test, see README Section 6
W=$WM_RUNS/mle_c8_norm_${1:-h2}
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
EPS=${EPS:-1e-10}   # TLR tolerances (A, Q, factorizations)
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
echo "leg from $INIT on $(hostname): $NP ranks x $SLURM_CPUS_PER_TASK threads, assembly $ASSEMBLY, binary $TLR_BINARY"
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-3} --near_eta=${NEAR_ETA:-7} --max_order=0.99 --threads=$NCPU --normalize=1 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm c8.prm --work $W --np $NP \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" \
   --init_from ${INIT} --nugget region \
   --s_lo 0.51 --s_hi 0.99 --maxfun ${MAXFUN:-160} --rhobeg ${RHOBEG:-0.04} --rhoend ${RHOEND:-1e-3} \
   --inner_maxfun ${INNER_MAXFUN:-140} --inner_rhobeg ${INNER_RHOBEG:-0.05} --inner_rhoend 5e-4 --polish_maxfun 0 \
   --inner_stall_evals ${INNER_STALL_EVALS:-20} --inner_stall_tol ${INNER_STALL_TOL:-5} --inner_minfun ${INNER_MINFUN:-40}
