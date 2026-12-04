#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=era5_dl
#SBATCH --output=%x_%j.log
#
# Download ERA5 skin temperature (skt, param 128.235) from the NCAR RDA mirror
# of ECMWF ERA5 (served openly through OSDF, no account needed):
#   * d633001 (ds633.1, ERA5 monthly means of daily means), one file per year
#     with the 12 monthly means on the native 0.25 deg global grid, 1979-2022;
#   * d633000 (ds633.0, hourly analyses) for July 2023 and July 2024, whose
#     744 hourly fields are averaged later into the July means;
#   * the invariant ERA5 land-sea mask (param 128.172) and geopotential of the
#     surface (orography, param 128.129; used by era5_domain.load_elevation).
# The monthly-mean field is the same quantity as the C3S/CDS product
# "reanalysis-era5-single-levels-monthly-means" used for the MA experiment.
# Usage: sbatch inverse_problem/era5_large/download_era5_rda.sh   (from the repository root;
#        writes into $ERA5_RAW, default $WM_DATA/era5_raw)
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
OUT=${ERA5_RAW:-$WM_DATA/era5_raw}
mkdir -p $OUT && cd $OUT
OSDF=https://osdf-director.osg-htc.org/ncar/rda

# Some OSDF caches present a certificate chain that is not in the system CA
# bundle; the director redirects to a different cache on each request, so we
# simply retry (TLS verification is never disabled).
FAILED=()
get() {  # url, file
  if [ -s "$2" ]; then echo "have $2"; return 0; fi
  for t in $(seq 1 25); do
    if curl -sSfL --max-time 1800 -o "$2.part" "$1" 2>/dev/null; then
      mv "$2.part" "$2"; echo "got $2 (attempt $t)"; return 0
    fi
    sleep 4
  done
  echo "FAILED $1"; FAILED+=("$2"); return 0
}

get $OSDF/d633000/e5.oper.invariant/197901/e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc \
    e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc
get $OSDF/d633000/e5.oper.invariant/197901/e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc \
    e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc
for y in $(seq 1979 2022); do
  f=e5.moda.an.sfc.128_235_skt.ll025sc.${y}010100_${y}120100.nc
  get $OSDF/d633001/e5.moda.an.sfc/$y/$f $f
done
for y in 2023 2024; do
  f=e5.oper.an.sfc.128_235_skt.ll025sc.${y}070100_${y}073123.nc
  get $OSDF/d633000/e5.oper.an.sfc/${y}07/$f $f
done
ls -la $OUT | tail -5
du -sh $OUT
echo "failed downloads: ${#FAILED[@]} ${FAILED[*]}"
