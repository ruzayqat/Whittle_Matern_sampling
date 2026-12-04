#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:45:00
#SBATCH --job-name=wm_fig11
#SBATCH --output=%x_%j.log
#
# [light job] Paper-size version of the domain-B figure
# with the eight data-driven regions (snapshot, July 2023 mean, regions); the dashed
# rectangle contains the observations used (INNER_MARGIN, default 4; 0 = none).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
cd $WM_REPO/inverse_problem/era5_large
for ext in pdf png; do
  python -u make_era5_large_figure.py --scheme c8 --paper --inner_margin ${INNER_MARGIN:-4} --out $WM_DATA/era5_B/era5_B_skt_regions8_paper.$ext
done
