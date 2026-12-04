#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=7-00:00:00
#SBATCH --job-name=wm_g9alp
#SBATCH --output=%x_%j.log
#
# 9-region nested MLE with regions from static geography and climate zone
# (regions_geo.py: mountains, cold/temperate/warm lowlands, Great Lakes,
# continental shelf, Gulf of Mexico & Caribbean, northern/southern open
# Atlantic) on one exclusive node; 28 parameters.  Stage 1 from the
# Table 1 values, then a polishing stage (inner budget 150).  July anomalies,
# local-order Duffy rules (Gauss 4/9), s_r in [0.51, 0.99].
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
W=$WM_RUNS/mle_g9_${1:-r0}
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_G9.prm g9.prm
NAMES="mountains cold_lowland temperate_lowland warm_lowland great_lakes shelf gulf_carib north_atlantic south_atlantic"
REG=""; u=1; for n in $NAMES; do REG="$REG $n:$u"; u=$((u+1)); done
RHO=$(python -c "import json; m=json.load(open('$D/obs_helmert_meta_g9.json'))['regions']; print(' '.join('%.4f' % m[k]['rho_start'] for k in '$NAMES'.split()))")
echo "regions:$REG"; echo "start rho: $RHO"
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo direct )}   # far-field route: route test, see README Section 6
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-4} --near_eta=${NEAR_ETA:-9} --threads=64 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_helmert.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm g9.prm --work $W --np $NP \
   --regions $REG --ref south_atlantic --server_args "$SERVER" \
   --start_s 0.701 0.701 0.701 0.701 0.796 0.796 0.796 0.796 0.796 \
   --start_kappa 0.130 0.130 0.130 0.130 0.246 0.246 0.246 0.246 0.246 \
   --start_rho $RHO --start_eta 0.047 ${INIT:+--init_from $INIT} \
   --s_lo 0.51 --s_hi 0.99 --maxfun ${MAXFUN:-450} --rhobeg ${RHOBEG:-0.08} --rhoend ${RHOEND:-1e-3} \
   --inner_maxfun ${INNER_MAXFUN:-90} --inner_rhoend ${INNER_RHOEND:-2e-4} --polish_maxfun ${POLISH:-150} --polish_inner_maxfun 150
