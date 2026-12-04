#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=wm_detr
#SBATCH --output=%x_%j.log
#
# [light job] July replicates with a per-location mean and
# linear trend removed: 44 contrasts orthogonal to {1, t} (REML), written to
# data/era5_B/obs_replicates_detrend.txt (+ obs_detrend_meta.json, c8 regions).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
cd $WM_REPO/inverse_problem/era5_large
python -u make_anomaly_data.py --trend --key reg_4x4 --ref 6 --meta_out obs_detrend_meta.json \
  --names cold_land highplains midlat_land subtrop_land lakes_stl shelf subtrop_sea tropical
head -c 300 $WM_DATA/era5_B/obs_replicates_detrend.txt; echo
awk 'NR==1{print NF " columns"}' $WM_DATA/era5_B/obs_replicates_detrend.txt
wc -l $WM_DATA/era5_B/obs_replicates_detrend.txt
