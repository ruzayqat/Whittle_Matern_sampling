#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=01:00:00
#SBATCH --job-name=wm_sfig
#SBATCH --output=%x_%j.log
#
# [light job] Redraw the sample figures of a sampling run,
# rescaled with a final_point.json of the same theta_s.
# Usage: sbatch figure_samples.sh <sample run dir> <final_point.json> <out prefix> [--paper]
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
cd $WM_REPO/inverse_problem/era5_large
python -u make_era5_samples_figure.py --samples $1/samples.npz --final $2 --out $3 "${@:4}"
