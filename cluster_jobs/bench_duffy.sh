#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=300G
#SBATCH --time=03:00:00
#SBATCH --job-name=wm_duffy
#SBATCH --output=%x_%j.log
#
# Accuracy of the near-field Duffy rules for orders up to 0.99 at the c8
# starting point (8 regions, Helmert data): log det A and the inner value for
#  (a) the earlier rules: global max order 0.95 for every pair (old path)
#  (b) local orders (cell order for a cell with itself, pair order beta for
#      vertex/edge pairs), Gauss xi 3 / eta 7
#  (c) reference: local orders, Gauss xi 6 / eta 12
# and with s = 0.98 in the four water regions: (b2), (c2).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
D=$WM_DATA/era5_B
W=$WM_SCRATCH/bench_duffy_$SLURM_JOB_ID
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
RHO="0.4234 0.3325 0.4213 0.5234 0.2850 0.4569 1.0 1.3593"
TH1="0.701 0.701 0.701 0.701 0.796 0.796 0.796 0.796 0.130 0.130 0.130 0.130 0.246 0.246 0.246 0.246"
TH2="0.701 0.701 0.701 0.701 0.98 0.98 0.98 0.98 0.130 0.130 0.130 0.130 0.246 0.246 0.246 0.246"
COMMON="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --near=table --threads=64 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_helmert.txt"
run () { # tag theta extra
  echo "==== ($1) theta=$2 args=$3 ($(date))"
  python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm c8.prm --work $W/$1 --np 32 \
     --regions $REG --ref subtrop_sea --server_args "$COMMON $3" --theta $2 --rho $RHO --eta 0.047
}
run a  "$TH1" "--max_order=0.95 --local_duffy=0"
run b  "$TH1" "--local_duffy=1"
run c  "$TH1" "--local_duffy=1 --near_xi=6 --near_eta=12"
run b2 "$TH2" "--local_duffy=1"
run c2 "$TH2" "--local_duffy=1 --near_xi=6 --near_eta=12"
echo "==== done ($(date))"
grep -h "\[tlr\] near field\|NEAR FIELD\|outer theta" $W/*/server.log
