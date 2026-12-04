#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_figs
#SBATCH --output=%x_%j.log
#
# [4 cores, 40 GB] Redraws the model-check figures (maps, semivariograms, standard deviations)
# of a finished run of final_eval_c8_buffer_alpine.sh from its sample/samples.npz.
# Usage (from the repository root):
#   sbatch [site flags] cluster_jobs/figure_samples_alpine.sh <run dir>
#   CURC Alpine: -A <account> -p acompile --qos=compile
# Env: OBS_DIR, FIG_ARGS (default "--match --no_ratio": statistics over all samples; add "--cap 40000" for fewer
#      pairs per distance bin, about four times faster with 20,000 samples), OUT (output prefix).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
W=$1
D=${OBS_DIR:-$WM_DATA/era5_B_m4}
cd $WM_REPO/inverse_problem/era5_large
OUT=${OUT:-$W/era5_B_samples_c8}
mkdir -p $(dirname $OUT)
python -u make_era5_samples_figure.py --samples $W/sample/samples.npz --out $OUT --data $D \
   --contrasts $D/obs_replicates_detrend.txt --detrend --paper --zoom ${FIG_ARGS---match --no_ratio}
echo "done $(date)"
