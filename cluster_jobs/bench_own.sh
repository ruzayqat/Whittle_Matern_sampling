#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=3
#SBATCH --mem=480G
#SBATCH --time=03:00:00
#SBATCH --job-name=wm_own
#SBATCH --output=%x_%j.log
#
# Validation and timing of the own TLR Cholesky (tlr_cholesky.cc) and of the
# tabulated near-field kernels on domain B (N_f = 53,753, n_o = 38,901).
#  (A) exact near field + own engine + exact Q, dense checks of log det A and
#      log det Q_post, tolerance sweep; the inner value is compared with the
#      H2OPUS/exact-Q reference -2452391.8089312483 (job 29901785).
#  (B) production setting: tabulated near field + own engine + Algorithm 1.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
D=${DATA_DIR:-$WM_DATA/era5_B}
W=$WM_SCRATCH/bench_own_$SLURM_JOB_ID
mkdir -p $W && cd $W
NP=${NP:-32}
MESH=${MESH:-$D/era5_B_mesh.vtk}
sed "s|@WM_DATA@/era5_large/era5_large_mesh.vtk|$MESH|" \
    $R/solver/resources/tests/mle_base_era5_large.prm > large.prm
REG=${REG:-"lowland:1,3 water:2,4 highland:5,6"}
THETA=${THETA:-"0.701 0.796 0.701 0.130 0.246 0.130"}
RHO=${RHO:-"0.864 1 0.4"}
EPS=${EPS:-1e-10}
COMMON="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --batch=1024 --threads=96 --engine=own --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates.txt"
if [ "${SKIP_A:-0}" != "1" ]; then
echo "==== (A) exact near field, own engine, exact Q, dense checks ($(date))"
python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm large.prm --work $W/A --np $NP \
   --regions $REG --ref water --server_args "$COMMON --near=exact --exact_q=1 --dense_check=1 --potrf_sweep=1e-8,1e-9,1e-12" \
   --theta $THETA --rho $RHO --eta 0.047
fi
echo "==== (B) tabulated near field, own engine, Algorithm 1 ($(date))"
python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm large.prm --work $W/B --np $NP \
   --regions $REG --ref water --server_args "$COMMON --near=table --exact_q=0 --dense_check=0" \
   --theta $THETA --rho $RHO --eta 0.047
echo "==== done ($(date))"
grep -h "\[tlr\]" $W/*/server.log
