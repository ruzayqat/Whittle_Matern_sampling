#!/usr/bin/env bash
#
# End-to-end ERA5 inverse-problem driver: download skin temperature over the MA
# box, project onto unconstrained interior DoFs as observation stations,
# de-trend into mean-zero replicates, and estimate the step-function smoothness
# s(x) = (s_land, s_water), the range kappa, region-dependent variances (mu) and
# a measurement-noise nugget by numerical optimisation of the Gaussian
# likelihood (no grid search).
#
# Prerequisites:
#   * cdsapi installed and ~/.cdsapirc set with a Copernicus CDS token
#     (see era5_download.py header).
#   * The covariance binary built:
#       (cd ../solver/build && make -j8 mpi_main_covariance)
#   * dof_support_points.txt exported (this script regenerates it if missing).
#
# Usage:
#   ./run_era5_mle.sh
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOLVER_DIR="$(cd "$HERE/../solver" && pwd)"
PY="${PYTHON:-/home/ruzayqhm/miniconda3/bin/python}"

SOLVER_BIN="$SOLVER_DIR/build/source/mpi_main_covariance"
MESH="$SOLVER_DIR/resources/gmsh/ma_domain.vtk"
RUN_SCRIPT="$SOLVER_DIR/run_covariance.sh"
EXPORT_PRM="$SOLVER_DIR/resources/tests/mpi_ma_covariance.prm"

DATADIR="$HERE/era5_data"
WORKDIR="$HERE/era5_work_t2m"
OBSDIR="$HERE/era5_data_t2m"      # preprocess outputs (kept separate from skt run)
mkdir -p "$DATADIR" "$WORKDIR" "$OBSDIR"

# Configuration (2023 skt, 6-hourly, 64 stations) ---------------------------
YEARS="2023"
N_OBS=64
N_CORES=8           # refinements=0 mesh (~3524 DoFs) is too coarse for 16-way MPI (fractional CG NaNs); 8 ranks partition cleanly
KAPPA=0.1
S_BOUNDS="0.5 0.95"      # box bounds for s_land, s_water
KAPPA_BOUNDS="0.001 1.0" # box bounds for kappa (optimised, not gridded)
RESTARTS=3               # optimiser restarts to guard against local optima
REGION_KAPPA=1           # region-dependent kappa: estimate kappa_land & kappa_water (7-param model)
REFINEMENTS=0
VAR="t2m"                # 2 m air temperature
HOURS="3 9 15"           # 6-hourly subsampling of the 3-hourly record
NC="$DATADIR/era5_ma_instant_2023.nc"   # contains skt

# 1. Download ERA5 t2m --------------------------------------------------------
if [[ -f "$NC" ]]; then
  echo "[1/4] ERA5 file already present: $NC (skipping download)"
else
  echo "[1/4] Downloading ERA5 t2m ($YEARS, 4x/day) ..."
  "$PY" "$HERE/era5_download.py" --years $YEARS --out "$NC"
fi

# 2. Export interior DoF support points (with constrained flag) ---------------
SP="$DATADIR/dof_support_points.txt"
if [[ -f "$SOLVER_DIR/build/dof_support_points.txt" ]]; then
  cp "$SOLVER_DIR/build/dof_support_points.txt" "$SP"
else
  echo "[2/4] Exporting DoF support points ..."
  ( cd "$SOLVER_DIR" && "$RUN_SCRIPT" "$EXPORT_PRM" "$N_CORES" )
  cp "$SOLVER_DIR/build/dof_support_points.txt" "$SP"
fi
echo "[2/4] Support points: $SP"

# 3. Preprocess: stations on unconstrained DoFs, de-trend to replicates -------
echo "[3/4] Preprocessing ERA5 ($VAR) onto $N_OBS stations ..."
"$PY" "$HERE/era5_preprocess.py" \
  --dof-points "$SP" \
  --era5 "$NC" \
  --var "$VAR" \
  --hours $HOURS \
  --n-obs "$N_OBS" \
  --remove-spatial-mean \
  --outdir "$OBSDIR"

# 4. MLE recovery of (s_land, s_water, kappa) by numerical optimisation -------
#    with region-dependent variance (mu) and a measurement-noise nugget.
echo "[4/4] Running MLE by numerical optimisation ..."
REGION_KAPPA_FLAG=()
if [[ "$REGION_KAPPA" == "1" ]]; then REGION_KAPPA_FLAG=(--region-kappa); fi
"$PY" "$HERE/mle_inverse.py" \
  --solver "$SOLVER_BIN" \
  --mesh "$MESH" \
  --obs-dofs "$OBSDIR/obs_dof_indices.txt" \
  --obs-coords "$OBSDIR/obs_coords.txt" \
  --replicates "$OBSDIR/obs_replicates.npy" \
  --s-bounds $S_BOUNDS \
  --kappa-bounds $KAPPA_BOUNDS \
  --refinements "$REFINEMENTS" \
  --run-script "$RUN_SCRIPT" \
  --n-cores "$N_CORES" \
  --workdir "$WORKDIR" \
  --restarts "$RESTARTS" \
  --region-variance \
  "${REGION_KAPPA_FLAG[@]}" \
  --nugget

echo "Done. MLE summary in $WORKDIR/mle_result.txt"
