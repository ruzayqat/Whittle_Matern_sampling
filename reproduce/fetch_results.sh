#!/usr/bin/env bash
# Copy the saved results that the reproduction notebooks read from the cluster where they were computed
# (CU Boulder CURC for the paper) into reproduce/results/, keeping the layout of the project folder
# $WM_ROOT of blanca/env.sh (runs/..., data/...).
#
#   bash reproduce/fetch_results.sh            # ~380 MB: everything except the raw ERA5 files
#   bash reproduce/fetch_results.sh --with-raw # + 1.1 GB of raw ERA5 files (Fig. 6 only)
#   bash reproduce/fetch_results.sh --list     # print the file list and exit
#
# Environment:
#   WM_REMOTE       user@host of the cluster (required), e.g. <user>@login.rc.colorado.edu
#   WM_REMOTE_ROOT  project folder there   (default /projects/<user>/whittle_matern, the CURC layout)
#   WM_SSH          ssh command used by rsync (default "ssh"; e.g. "ssh -o ControlPath=/tmp/cu-%r@%h:%p")
#   WM_RESULTS      destination          (default reproduce/results)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REMOTE=${WM_REMOTE:-}
ROOT=${WM_REMOTE_ROOT:-/projects/${REMOTE%%@*}/whittle_matern}
DEST=${WM_RESULTS:-$HERE/results}
SSH=${WM_SSH:-ssh}

S=runs/rerun_old_36275497
LIST=$(cat <<LST
$S/concentric/obs_coords.txt
$S/concentric/points_meta.json
$S/concentric/params.json
$S/concentric/run/samples.npz
$S/ma/obs_coords.txt
$S/ma/points_meta.json
$S/ma/params.json
$S/ma/run/samples.npz
$S/nested/obs_coords.txt
$S/nested/params.json
$S/nested/points_meta.json
$S/nested/fit0/mle_result.json
$S/nested/fit1/mle_result.json
$S/nested/fit2/mle_result.json
$S/nested/truth/run/res_2.txt
runs/rerun_old_36275675/mafit/fit0/mle_result.json
runs/rerun_old_36275675/mafit/fit1/mle_result.json
runs/rerun_old_36275675/mafit/fit2/mle_result.json
runs/final_c8_36271015/final_point.json
runs/final_g9_29941068/final_point.json
runs/sample_c8_36271206/samples.npz
runs/sample_c8_36271206/paper_era5_B_samples_c8_summary.json
runs/selfcheck_c8_36272920/history.jsonl
runs/mle_c8_r1/history.jsonl
runs/mle_c8_r2/history.jsonl
runs/mle_c8_r3/history.jsonl
data/era5_B/obs_coords.txt
data/era5_B/obs_lonlat.txt
data/era5_B/obs_replicates.txt
data/era5_B/obs_replicates_helmert.txt
data/era5_B/obs_meta.json
data/era5_B/obs_helmert_meta.json
data/era5_B/era5_B_mesh_b7_info.json
data/era5_B/era5_B_mesh_c8_info.json
data/era5_B/regions/regions_cluster.npz
data/era5_B/regions/regions_cluster.json
data/era5_B/regions/regions_by_month.json
data/era5_large/smoothness_map.npz
LST
)
RAW=$(cat <<LST
data/era5_raw/e5.oper.an.sfc.128_235_skt.ll025sc.2023070100_2023073123.nc
data/era5_raw/e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc
data/era5_raw/e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc
LST
)
case "${1:-}" in
  --list) echo "$LIST"; echo "$RAW"; exit 0 ;;
  --with-raw) LIST="$LIST
$RAW" ;;
  "") ;;
  *) echo "usage: $0 [--with-raw|--list]"; exit 2 ;;
esac
[ -n "$REMOTE" ] || { echo "set WM_REMOTE=<user>@<login host> (see the header of this script)"; exit 2; }
mkdir -p "$DEST"
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
echo "$LIST" > "$TMP"
echo "fetching $(wc -l < "$TMP" | tr -d ' ') files from $REMOTE:$ROOT into $DEST"
rsync -av --files-from="$TMP" -e "$SSH" "$REMOTE:$ROOT/" "$DEST/"
du -sh "$DEST"
