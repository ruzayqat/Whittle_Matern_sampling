#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=3
#SBATCH --mem=420G
#SBATCH --time=7-00:00:00
#SBATCH --job-name=wm_mle
#SBATCH --output=%x_%j.log
#
# Nested maximum-likelihood estimation on the large ERA5 domain with the TLR
# likelihood (Section 4, Algorithm 1) on domain B (ice-free box over the
# eastern/central US, Gulf of Mexico and western North Atlantic), three regions
# (lowland, water, highland), 10 parameters: (s, kappa, mu) per region and eta.
# Usage: sbatch [--nodelist=...] run_mle_large.sh <tag> [start_s x3] [start_kappa x3]
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
D=${DATA_DIR:-$WM_DATA/era5_B}
TAG=${1:-r0}
W=$WM_RUNS/mle_large_$TAG
mkdir -p $W && cd $W
NP=${NP:-32}
MESH=${MESH:-$D/era5_B_mesh.vtk}
sed "s|@WM_DATA@/era5_large/era5_large_mesh.vtk|$MESH|" \
    $R/solver/resources/tests/mle_base_era5_large.prm > large.prm
REG=${REG:-"lowland:1,3 water:2,4 highland:5,6"}
START=""
if [ $# -ge 7 ]; then START="--start_s $2 $3 $4 --start_kappa $5 $6 $7"; fi
SERVER="--tile=512 --eps_A=${EPS:-1e-10} --eps_Q=${EPS:-1e-10} --eps_potrf=${EPS:-1e-10} --threads=96 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm large.prm --work $W --np $NP \
   --regions $REG --ref water --server_args "$SERVER" $START \
   --start_rho ${START_RHO:-0.864 1 0.4} --start_eta 0.047 --maxfun ${MAXFUN:-140} --rhobeg 0.08 --rhoend 1e-3
