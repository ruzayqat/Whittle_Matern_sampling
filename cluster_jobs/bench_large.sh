#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=3
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --job-name=wm_bench
#SBATCH --output=%x_%j.log
#
# One outer evaluation of the TLR likelihood on the large ERA5 domain
# (domain B: N ~ 54k free DoFs, n_o = 38,901), three regions (lowland, water,
# highland),
# direct region-aware assembly.  (1) exact Q with dense checks of log det A and
# log det Q_post; (2) Algorithm 1 at the same point; (3) inner optimization.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
D=${DATA_DIR:-$WM_DATA/era5_B}
W=$WM_SCRATCH/bench_large_$SLURM_JOB_ID
mkdir -p $W && cd $W
NP=${NP:-32}
MESH=${MESH:-$D/era5_B_mesh.vtk}
sed "s|@WM_DATA@/era5_large/era5_large_mesh.vtk|$MESH|" \
    $R/solver/resources/tests/mle_base_era5_large.prm > large.prm
REG=${REG:-"lowland:1,3 water:2,4 highland:5,6"}
THETA=${THETA:-"0.701 0.796 0.701 0.130 0.246 0.130"}
RHO=${RHO:-"0.864 1 0.4"}
COMMON="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --batch=1024 --threads=96 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates.txt"
echo "==== (1) exact Q + dense checks ($(date))"
python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm large.prm --work $W/exactq --np $NP \
   --regions $REG --ref water --server_args "$COMMON --exact_q=1 --dense_check=1" \
   --theta $THETA --rho $RHO --eta 0.047
echo "==== (2) Algorithm 1 at the same point ($(date))"
python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm large.prm --work $W/alg1 --np $NP \
   --regions $REG --ref water --server_args "$COMMON --exact_q=0 --dense_check=0" \
   --theta $THETA --rho $RHO --eta 0.047
echo "==== (3) inner optimization with Algorithm 1 ($(date))"
python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm large.prm --work $W/inneropt --np $NP \
   --regions $REG --ref water --server_args "$COMMON --exact_q=0 --dense_check=0" \
   --theta $THETA --eta 0.047
echo "==== done ($(date))"
grep -h "\[tlr\]" $W/*/server.log
