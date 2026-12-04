#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=wm_fig8
#SBATCH --output=%x_%j.log
# Figure 10 analogue for domain B with the eight data-driven regions (scheme c8).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
cd $WM_REPO/inverse_problem/era5_large
python -u make_era5_large_figure.py --scheme c8 --out $WM_DATA/era5_B/era5_B_skt_regions8.png
python -u make_era5_large_figure.py --scheme c8 --out $WM_DATA/era5_B/era5_B_skt_regions8.pdf
