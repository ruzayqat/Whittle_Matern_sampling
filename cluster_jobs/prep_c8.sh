#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=wm_prep8
#SBATCH --output=%x_%j.log
# Scheme c8 (4 land + 4 water data-driven regions): relabel the domain-B mesh
# and build the July-anomaly (Helmert contrast) replicates.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
D=$WM_DATA/era5_B
NAMES="cold_land highplains midlat_land subtrop_land lakes_stl shelf subtrop_sea tropical"
cd $WM_REPO/inverse_problem/era5_large
python -u relabel_mesh.py --mesh_in $D/era5_B_mesh_b7.vtk --labels $D/regions/regions_cluster.npz --key reg_4x4 \
   --out $D/era5_B_mesh_c8.vtk --names $NAMES
python -u make_anomaly_data.py --data $D --labels $D/regions/regions_cluster.npz --key reg_4x4 --names $NAMES --ref 6
