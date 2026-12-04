#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=3
#SBATCH --mem=420G
#SBATCH --time=7-00:00:00
#SBATCH --job-name=wm_mle7
#SBATCH --output=%x_%j.log
#
# Nested maximum-likelihood estimation on ERA5 domain B with the seven-region
# scheme b7 (era5_domain.classify_b7): northern lowland, warm Atlantic (ref),
# highland, cool Atlantic, southern lowland, Gulf of Mexico + Caribbean, Great
# Lakes; 22 parameters (s, kappa, mu per region and eta; the overall scale is
# profiled).  TLR likelihood (Section 4, Algorithm 1), own TLR Cholesky,
# tabulated kernels for density, near field and far-field coupling.
# Usage: sbatch [--nodelist=...] run_mle_b7.sh <tag>
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
D=${DATA_DIR:-$WM_DATA/era5_B}
TAG=${1:-r0}
W=$WM_RUNS/mle_b7_$TAG
mkdir -p $W && cd $W
NP=${NP:-32}
MESH=${MESH:-$D/era5_B_mesh_b7.vtk}
sed "s|@WM_DATA@/era5_B/era5_B_mesh_b7.vtk|$MESH|" \
    $R/solver/resources/tests/mle_base_era5_B7.prm > b7.prm
REG=${REG:-"nlowland:1,3 warmatl:2,4 highland:5,6 coolatl:7,8 slowland:9,10 gulf:11,12 lakes:13,14"}
EPS=${EPS:-1e-10}
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --near=table --threads=96 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm b7.prm --work $W --np $NP \
   --regions $REG --ref warmatl --server_args "$SERVER" $START_ARGS \
   --start_eta 0.047 --maxfun ${MAXFUN:-320} --rhobeg ${RHOBEG:-0.08} --rhoend ${RHOEND:-1e-3} \
   --inner_maxfun ${INNER_MAXFUN:-80}
