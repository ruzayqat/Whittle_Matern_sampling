#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_alptest
#SBATCH --output=%x_%j.log
# Does the TLR likelihood server run on a 64-core AMD EPYC node (one exclusive
# node)?  One evaluation at the c8 starting point with the production settings.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
# AMD EPYC: MKL CPU-dispatch fix, and the per-rank threads of the density sum
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
echo "node $(hostname)  preload-first: $TLR_PRELOAD_FIRST"
R=$WM_REPO
BIN=$R/solver/build/source/mpi_main_tlr_mle
echo "missing libraries:"; ldd $BIN | grep "not found" || echo "  none"
D=$WM_DATA/era5_B
W=$WM_SCRATCH/alpine_point_test_$SLURM_JOB_ID
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
COMMON="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --near=table --local_duffy=1 --near_xi=4 --near_eta=9 --threads=64 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_helmert.txt"
python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm c8.prm --work $W/p --np 32 \
   --regions $REG --ref subtrop_sea --server_args "$COMMON" \
   --theta 0.701 0.701 0.701 0.701 0.796 0.796 0.796 0.796 0.130 0.130 0.130 0.130 0.246 0.246 0.246 0.246 \
   --rho 0.4234 0.3325 0.4213 0.5234 0.2850 0.4569 1.0 1.3593 --eta 0.047
grep -h "\[tlr\]" $W/p/server.log | cut -c1-220
