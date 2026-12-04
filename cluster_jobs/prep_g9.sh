#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=250G
#SBATCH --time=00:45:00
#SBATCH --job-name=wm_prep9
#SBATCH --output=%x_%j.log
# Geography scheme g9: regions from static geography + climate zone, mesh
# relabel, per-region start values (July anomalies) and the figure.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
D=$WM_DATA/era5_B
NAMES="mountains cold_lowland temperate_lowland warm_lowland great_lakes shelf gulf_carib north_atlantic south_atlantic"
cd $WM_REPO/inverse_problem/era5_large
python -u regions_geo.py
python -u relabel_mesh.py --mesh_in $D/era5_B_mesh_b7.vtk --labels $D/regions/regions_geo.npz --key reg_geo9 \
   --out $D/era5_B_mesh_g9.vtk --names $NAMES
python -u make_anomaly_data.py --data $D --labels $D/regions/regions_geo.npz --key reg_geo9 --names $NAMES \
   --ref 8 --meta_out obs_helmert_meta_g9.json --skip_data
python -u make_era5_large_figure.py --scheme geo9 --labels $D/regions/regions_geo.npz --labels_key reg_geo9 \
   --out $D/era5_B_skt_regions_geo9.png
python -u make_era5_large_figure.py --scheme geo9 --labels $D/regions/regions_geo.npz --labels_key reg_geo9 \
   --out $D/era5_B_skt_regions_geo9.pdf
