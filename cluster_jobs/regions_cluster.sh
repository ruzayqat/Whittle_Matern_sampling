#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=wm_regions
#SBATCH --output=%x_%j.log
# Data-driven regions of domain B from the 1979-2022 monthly record (k-means
# on annual mean, annual-cycle amplitude, interannual SD and roughness).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
cd $WM_REPO/inverse_problem/era5_large
python -u regions_cluster.py "$@"
