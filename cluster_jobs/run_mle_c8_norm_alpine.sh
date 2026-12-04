#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=7-00:00:00
#SBATCH --job-name=wm_c8norm
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Eight-region fit of the revised model: July
# replicates with a per-location mean and linear trend removed (44 REML
# contrasts), latent field normalized by its model standard deviation at the
# observations (no boundary decay of the variance), one nugget per region.
# Search with Gauss orders 3/7; (s, kappa) start from INIT, scale ratios from
# the detrended anomaly SDs, nuggets from the data.
# Env: INIT (history.jsonl or final_point.json), MAXFUN, RHOBEG, INNER_MAXFUN, NEAR_XI, NEAR_ETA.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_norm/source/mpi_main_tlr_mle}
R=$WM_REPO
D=$WM_DATA/era5_B
W=$WM_RUNS/mle_c8_norm_${1:-r1}
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
NAMES="cold_land highplains midlat_land subtrop_land lakes_stl shelf subtrop_sea tropical"
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
RHO0=$(python - <<PYEOF
import json
m = json.load(open("$D/obs_detrend_meta.json"))["regions"]
print(" ".join(f"{m[n]['rho_start']:.4f}" for n in "$NAMES".split()))
PYEOF
)
echo "start rho (detrended anomaly SDs): $RHO0"
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo direct )}   # far-field route: route test, see README Section 6
SERVER="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-3} --near_eta=${NEAR_ETA:-7} --max_order=0.99 --threads=64 --normalize=1 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm c8.prm --work $W --np 32 \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" \
   --init_from ${INIT} --init_shape_only --start_rho $RHO0 \
   --nugget region --start_eta 0.008 0.008 0.008 0.008 0.008 0.004 0.0008 0.0008 \
   --s_lo 0.51 --s_hi 0.99 --maxfun ${MAXFUN:-160} --rhobeg ${RHOBEG:-0.06} --rhoend 1e-3 \
   --inner_maxfun ${INNER_MAXFUN:-140} --inner_rhoend 5e-4 --polish_maxfun 0
