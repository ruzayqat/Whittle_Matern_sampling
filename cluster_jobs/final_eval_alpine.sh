#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_final
#SBATCH --output=%x_%j.log
#
# [one exclusive node] High-accuracy re-evaluation of the best
# point of a fit: near-field Gauss orders 4/9 (local-order Duffy rules) and an
# inner search with budget 150 and tolerance 1e-4 started at the stored
# (rho, eta).  Usage: sbatch final_eval_alpine.sh c8|g9 <history.jsonl> [replicates file]
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
R=$WM_REPO
D=$WM_DATA/era5_B
SCHEME=$1
HIST=$2
REPS=${3:-obs_replicates_helmert.txt}
W=$WM_RUNS/final_${SCHEME}_$SLURM_JOB_ID
mkdir -p $W && cd $W
if [ "$SCHEME" == "c8" ]; then
  wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
  REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"; REF=subtrop_sea
else
  wm_prm $R/solver/resources/tests/mle_base_era5_G9.prm s.prm
  REG="mountains:1 cold_lowland:2 temperate_lowland:3 warm_lowland:4 great_lakes:5 shelf:6 gulf_carib:7 north_atlantic:8 south_atlantic:9"; REF=south_atlantic
fi
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo direct )}   # far-field route: route test, see README Section 6
SERVER="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=4 --near_eta=9 --threads=64 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/$REPS"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm s.prm --work $W --np 32 \
   --regions $REG --ref $REF --server_args "$SERVER" --from_best $HIST \
   --inner_maxfun 150 --inner_rhobeg 0.05 --inner_rhoend 1e-4
