#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=3
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=wm_h2thr
#SBATCH --output=%x_%j.log
#
# Low-rank threshold of the region-aware far-field coupling H2 of
# --assembly=h2dense: the same c8 outer step with two builds on one node,
#   A: $H2R_BIN_A (e.g. coupling threshold rank^2)
#   B: $H2R_BIN_B (e.g. rank^2 / 4), with the direct route as reference,
# plus the MA check for build B.  (The default --assembly=h2 builds TLR(A) by
# tiles and does not use the H2 coupling.)
# Usage (from the repository root):
#   H2R_BIN_A=... H2R_BIN_B=... [H2R_BUILD_B=<build dir of B>] sbatch [site flags] cluster_jobs/h2r_threshold.sh
set -eo pipefail
R=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $R/cluster_jobs/env.sh
export WM_REPO=$R
WM_DATA=${WM_DATA:-$WM_ROOT/data}
if [ -z "$WM_SCRATCH" ]; then
  if [ -n "$SCRATCH" ]; then WM_SCRATCH=$SCRATCH/whittle_matern_runs
  elif [ -d /scratch/alpine/$USER ]; then WM_SCRATCH=/scratch/alpine/$USER/whittle_matern_runs
  else WM_SCRATCH=$WM_ROOT/scratch; fi
fi
type wm_prm >/dev/null 2>&1 || wm_prm() { # as in cluster_jobs/env.sh
  sed -e "s#@WM_DATA@#$WM_DATA#g" -e "s#@WM_REPO@#$WM_REPO#g" \
      -e "s#^\( *set Domain mesh file *= *\)[^ ]*/data/#\1$WM_DATA/#" "$1" > "$2"; }
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so} # AMD nodes; empty on Intel
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-3}
NP=${SLURM_NTASKS:-16}
NT=$(( NP * SLURM_CPUS_PER_TASK ))
W=$WM_SCRATCH/h2thr_${SLURM_JOB_ID:-$$}
mkdir -p $W && cd $W
D=$WM_DATA/era5_B
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
C8="--prm c8.prm --regions 1;2;3;4;5;6;7;8 --ref 6
    --s 0.786008934481088 0.6450321313886584 0.8833503774909328 0.731136996706536
        0.6449381655705697 0.8625522122300395 0.99 0.99
    --kappa 0.005000000000000002 0.033605668741235675 0.054573161628277085 0.019231432893807913
            0.03522865984190248 0.07489215953160737 0.4746049124271719 0.463400952263625
    --obs_coords $D/obs_coords.txt --obs_replicates $D/obs_replicates_helmert.txt"
SA="--tile=512 --dense_check=1 --threads=$NT --near=table"
if [ -n "$H2R_BUILD_B" ]; then
  cd $H2R_BUILD_B && make -j $NT mpi_main_tlr_mle > make.log 2>&1 || { tail -60 make.log; exit 1; }
  grep -E "error|Built target" make.log | tail -5
  cd $W
fi
ls -la $H2R_BIN_A $H2R_BIN_B
echo "==== c8, build B ($H2R_BIN_B) with the direct reference ($(date))"
python -u $R/cluster_jobs/h2r_check.py --binary $H2R_BIN_B --np $NP --work $W/c8B $C8 --server_args "$SA" --variants direct h2dense --label c8_B
echo "==== c8, build A ($H2R_BIN_A), assembly timing ($(date))"
python -u $R/cluster_jobs/h2r_check.py --binary $H2R_BIN_A --np $NP --work $W/c8A $C8 --server_args "$SA" --variants h2dense --label c8_A
echo "==== MA, build B ($(date))"
sed "s#set Domain mesh file .*#set Domain mesh file = $R/solver/resources/gmsh/ma_domain_fine.vtk#" \
    $R/solver/resources/tests/mle_base_era5_fine.prm > ma.prm
python -u $R/cluster_jobs/h2r_check.py --binary $H2R_BIN_B --np $NP --work $W/ma --prm ma.prm --regions "1,3;2,4" --ref 1 \
   --s 0.701 0.796 --kappa 0.130 0.246 \
   --obs_coords $R/inverse_problem/mle/data/obs_coords.txt --obs_replicates $R/inverse_problem/mle/data/obs_replicates.txt \
   --server_args "$SA" --variants direct h2dense --label ma_B
echo "==== done ($(date))"
