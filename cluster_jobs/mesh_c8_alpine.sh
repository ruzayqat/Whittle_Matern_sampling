#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=wm_mesh
#SBATCH --output=%x_%j.log
#
# [1 task, 64 GB] Mesh of the continental domain B with the eight regions of Section 5.3 at another resolution:
# era5_domain.py mesh (interior element size H, exterior frame H_EXT, seven-region scheme b7 for the
# interior/exterior split), then relabel_mesh.py with the k-means regions (key reg_4x4).
# The mesh of the paper has H = 0.205, H_EXT = 1.0 (N = 53,753); H = 0.145, H_EXT = 0.707 doubles N.
# Usage (from the repository root):
#   H=0.145 H_EXT=0.707 [PAD=4] TAG=fine sbatch [site flags] cluster_jobs/mesh_c8_alpine.sh
#   CURC Alpine: -A <account> -p acompile --qos=compile  (or amem)
# Output: $WM_DATA/era5_B/era5_B_mesh_c8_$TAG.vtk (+ _info.json)
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
module load python/3.10.2 > /dev/null 2>&1 || true
source $PYENV/bin/activate
H=${H:-0.145}
H_EXT=${H_EXT:-0.707}
TAG=${TAG:-fine}
PAD=${PAD:-4}   # width of the exterior frame where u = 0 (4 in the paper)
D=$WM_DATA/era5_B
cd $WM_REPO/inverse_problem/era5_large
python era5_domain.py mesh --proj -82 34 --rect -22.4 33.6 -15.75 19.25 --pad $PAD --h $H --h_ext $H_EXT --scheme b7 \
   --out $D/era5_B_mesh_b7_$TAG.vtk
python relabel_mesh.py --mesh_in $D/era5_B_mesh_b7_$TAG.vtk --labels $D/regions/regions_cluster.npz --key reg_4x4 \
   --out $D/era5_B_mesh_c8_$TAG.vtk \
   --names cold_land highplains midlat_land subtrop_land lakes_stl shelf subtrop_sea tropical
grep -h "n_free_est\|n_cells" $D/era5_B_mesh_b7_$TAG"_info.json"
echo "done $(date)"
