#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --job-name=wm_c8buf
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Eight-region fit of the model of the paper: July
# replicates with a per-location mean and linear trend removed (44 REML
# contrasts), one nugget per region, and only the observations at least 4
# length units inside the boundary of D ($WM_DATA/era5_B_m4), because the
# latent field vanishes outside D and its variance decays towards the boundary.
# The latent field is not normalized.
#
# Usage (from the repository root):
#   INIT=<start.json | history.jsonl> [SHAPE_ONLY=1 START_RHO="..." START_ETA="..."] \
#     sbatch [site flags] cluster_jobs/run_mle_c8_buffer_alpine.sh <tag>
#   CURC Alpine: -A <account> -p amem --qos=mem-normal --constraint=64c
# INIT gives (s, kappa); with SHAPE_ONLY=1 the scale ratios and the relative nuggets start from START_RHO and
# START_ETA (eight values each), otherwise from INIT as well (continuation of a leg).
# Env: OBS_DIR, MESH_FILE, ASSEMBLY, EPS (1e-10), MAXFUN (400), RHOBEG (0.06), RHOEND (1e-3), INNER_MAXFUN (150),
#      INNER_RHOBEG (0.12), INNER_STALL_EVALS (15), INNER_STALL_TOL (10), INNER_MINFUN (46), NEAR_XI (3),
#      NEAR_ETA (7), TLR_BINARY (solver/build_h2r).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
NP=${NP:-${SLURM_NTASKS:-64}}
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}
NCPU=$(( ${SLURM_NTASKS:-$NP} * SLURM_CPUS_PER_TASK ))
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_h2r/source/mpi_main_tlr_mle}
[ -n "$INIT" ] || { echo "INIT (start point or history of the previous leg) is required"; exit 1; }
R=$WM_REPO
D=${OBS_DIR:-$WM_DATA/era5_B_m4}
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo h2 )}   # far-field route: route test, see README Section 6
EPS=${EPS:-1e-10}   # TLR tolerances (A, Q, factorizations)
W=$WM_RUNS/mle_c8_buf_${1:-a}
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
# another mesh of the same domain and regions (e.g. the finer one from mesh_c8_alpine.sh)
[ -n "$MESH_FILE" ] && sed -i "s#set Domain mesh file .*#set Domain mesh file             = $MESH_FILE#" c8.prm
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
START=""
[ "${SHAPE_ONLY:-0}" == "1" ] && START="--init_shape_only --start_rho $START_RHO --start_eta $START_ETA"
echo "fit from $INIT ($START) on $(hostname): $NP ranks, $NCPU CPUs, assembly $ASSEMBLY, observations $D, binary $TLR_BINARY"
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-3} --near_eta=${NEAR_ETA:-7} --max_order=0.99 --threads=$NCPU --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm c8.prm --work $W --np $NP \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" \
   --init_from ${INIT} $START --nugget region \
   --s_lo 0.51 --s_hi 0.99 --maxfun ${MAXFUN:-400} --rhobeg ${RHOBEG:-0.06} --rhoend ${RHOEND:-1e-3} \
   --inner_maxfun ${INNER_MAXFUN:-150} --inner_rhobeg ${INNER_RHOBEG:-0.12} --inner_rhoend 5e-4 --polish_maxfun 0 \
   --inner_stall_evals ${INNER_STALL_EVALS:-15} --inner_stall_tol ${INNER_STALL_TOL:-10} --inner_minfun ${INNER_MINFUN:-46}
