#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_val_dir
#SBATCH --output=%x_%j.log
#
# Direct region-aware assembly vs the H2 assembly on the MA mesh.
#  (a) one region (all user indices) with s = 0.75, kappa = 0.5: both paths
#      define the same operator (the H2 global fallback is set too), so they
#      must agree up to the H2 approximation error;
#  (b) the two regions of Table 1: the H2 path uses the global s, kappa in its
#      admissible blocks, the direct path the region values for every pair.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
W=$WM_SCRATCH/validate_direct_$SLURM_JOB_ID
mkdir -p $W && cd $W
DATA=$R/inverse_problem/mle/data
wm_prm $R/solver/resources/tests/mle_validate_ma_fine.prm $W/ma_fine.prm
PRM=$W/ma_fine.prm
COMMON="--tile=256 --eps_A=1e-12 --eps_Q=1e-12 --eps_potrf=1e-12 --dense_check=1 --exact_q=1 --threads=32 --obs_coords=$DATA/obs_coords.txt --obs_replicates=$DATA/obs_replicates.txt"
for ASM in h2 direct; do
  echo "==== (a) one region, $ASM"
  python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm $PRM --work $W/a_$ASM --np 16 \
     --regions all:1,2,3,4 --ref all --server_args "$COMMON --assembly=$ASM" \
     --theta 0.75 0.5 --rho 1 --eta 0.05 --fixed_a --a 4.0
done
for ASM in h2 direct; do
  echo "==== (b) Table 1 regions, $ASM"
  python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm $PRM --work $W/b_$ASM --np 16 \
     --regions land:1,3 water:2,4 --ref water --server_args "$COMMON --assembly=$ASM" \
     --theta 0.701 0.796 0.130 0.246 --rho 0.8636363636 1 --eta 0.047 --fixed_a --a 4.5454545454
done
grep -h "log det\|kernel tables\|direct far-field\|outer theta" $W/*/server.log
