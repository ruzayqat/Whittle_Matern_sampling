#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --job-name=wm_month
#SBATCH --output=%x_%j.log
# Region contrast of the ERA5 skt monthly means for every calendar month
# (domain B, seven-region scheme b7).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
OUT=$WM_DATA/era5_B/months
mkdir -p $OUT
cd $WM_REPO/inverse_problem/era5_large
python -u month_contrast.py $OUT ${SCHEME:-b7}
