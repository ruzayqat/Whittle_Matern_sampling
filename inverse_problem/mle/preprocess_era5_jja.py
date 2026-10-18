#!/usr/bin/env python3
"""
Build summer-average / years-as-replicates observations from ERA5 monthly means.

Data model (David's suggestion)
-------------------------------
For each year we average the summer months (JJA = Jun/Jul/Aug) into ONE field.
The replicates are the individual years (near-independent), so with 1994-2023
we obtain n_r = 30 replicates.  We do NOT de-mean per location: removing each
location's own temporal mean would strip the spatially-correlated climatological
pattern and leave only the near-uniform inter-annual signal (a warm summer is
warm everywhere), which looks like an infinite correlation length and drives the
MLE range parameter kappa -> 0.  Instead we subtract a SINGLE global scalar (the
grand mean over all locations and years) so the fields are O(1) for the
zero-mean SPDE model while the per-location means stay nonzero and the spatial
structure (finite range) is preserved:

    y^(k)_i = Tbar_{year k}(x_i) - (1/(n_o n_r)) sum_{l,j} Tbar_{year l}(x_j).

Observation locations
----------------------
The observation locations are EVERY ERA5 grid point in the download box (the
0.25 deg native grid).  We do NOT snap them to mesh nodes: the C++ solver builds
the observation matrix H_o by evaluating the finite-element basis at these
coordinates, and it drops any point that falls outside the MA domain.  Hence we
export ALL grid points here and let the solver do the in-domain filtering.

Outputs (into --outdir)
-----------------------
    obs_coords.txt        # "x y" (= lon lat) of every ERA5 grid point, header
    obs_replicates.txt    # n_o x n_r de-meaned replicate matrix (plain text)
    obs_meta.txt          # n_o, n_r, years, months for bookkeeping

The C++ likelihood driver reads obs_coords.txt (to build H_o and select the
in-domain rows) and obs_replicates.txt (the y^(k), subselected to the same rows).

Usage
-----
    python3 preprocess_era5_jja.py --era5 era5_ma_jja_monthly.nc --outdir data
"""

import argparse
import os
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--era5", required=True,
                   help="ERA5 monthly-means NetCDF (from download_era5_jja.py).")
    p.add_argument("--var", default="t2m", help="Variable name (default t2m).")
    p.add_argument("--months", type=int, nargs="+", default=[6, 7, 8],
                   help="Summer months to average per year (default JJA).")
    p.add_argument("--outdir", default="data", help="Output directory.")
    args = p.parse_args()

    try:
        import xarray as xr
    except ImportError:
        sys.exit("ERROR: xarray not installed. Run: pip install xarray netCDF4")

    ds = xr.open_dataset(args.era5)
    if args.var not in ds:
        sys.exit(f"ERROR: variable '{args.var}' not in {args.era5}; "
                 f"available: {list(ds.data_vars)}")
    var = ds[args.var]

    lat_name = "latitude" if "latitude" in var.coords else "lat"
    lon_name = "longitude" if "longitude" in var.coords else "lon"
    time_name = ("valid_time" if "valid_time" in var.dims
                 else ("time" if "time" in var.dims else var.dims[0]))

    lats = ds[lat_name].values.astype(float)
    lons = ds[lon_name].values.astype(float)
    times = ds[time_name].values
    years = times.astype("datetime64[Y]").astype(int) + 1970
    months = times.astype("datetime64[M]").astype(int) % 12 + 1

    arr = var.transpose(time_name, lat_name, lon_name).values.astype(float)
    ds.close()

    # Per-year JJA mean -> one field per year. Replicates = years.
    keep_m = np.isin(months, args.months)
    uyears = np.unique(years[keep_m])
    if uyears.size < 2:
        sys.exit(f"ERROR: need >= 2 years of replicates, found {uyears.size}.")

    fields = []  # each (n_lat, n_lon)
    for y in uyears:
        sel = keep_m & (years == y)
        n_have = int(sel.sum())
        if n_have < len(args.months):
            print(f"  WARNING: year {y} has only {n_have} of "
                  f"{len(args.months)} summer months.")
        if n_have == 0:
            continue
        fields.append(arr[sel].mean(axis=0))
    Ymaps = np.stack(fields, axis=0)          # (n_r, n_lat, n_lon)
    n_r = Ymaps.shape[0]

    # Flatten grid to observation locations (lon, lat) = (x, y).
    LON, LAT = np.meshgrid(lons, lats)        # (n_lat, n_lon)
    coords = np.column_stack([LON.ravel(), LAT.ravel()])   # (n_o, 2): x=lon,y=lat
    Y = Ymaps.reshape(n_r, -1).T              # (n_o, n_r)

    # Drop any grid point with non-finite data across years.
    good = np.all(np.isfinite(Y), axis=1)
    coords = coords[good]
    Y = Y[good]

    # Subtract a SINGLE global scalar (grand mean over all locations & years).
    # Keeps per-location means nonzero and preserves the spatial climatological
    # pattern (finite correlation length); only removes the O(290 K) offset so
    # the values are O(1) for the zero-mean SPDE model.  Per-location de-meaning
    # would remove the spatial structure and force kappa -> 0.
    Y = Y - Y.mean()

    n_o = coords.shape[0]
    os.makedirs(args.outdir, exist_ok=True)
    np.savetxt(os.path.join(args.outdir, "obs_coords.txt"),
               coords, fmt="%.8f", header="x(lon) y(lat)")
    np.savetxt(os.path.join(args.outdir, "obs_replicates.txt"),
               Y, fmt="%.10e")
    with open(os.path.join(args.outdir, "obs_meta.txt"), "w") as f:
        f.write(f"n_o {n_o}\n")
        f.write(f"n_r {n_r}\n")
        f.write(f"years {int(uyears[0])}-{int(uyears[-1])}\n")
        f.write(f"months {args.months}\n")

    print(f"Grid: {lats.size} lat x {lons.size} lon = {lats.size*lons.size} pts "
          f"({n_o} finite).")
    print(f"Replicates: n_r = {n_r} years ({int(uyears[0])}-{int(uyears[-1])}).")
    print(f"Wrote obs_coords.txt ({n_o} pts), obs_replicates.txt "
          f"({n_o} x {n_r}), obs_meta.txt to {args.outdir}/")
    print("The C++ solver will drop grid points outside the MA domain.")


if __name__ == "__main__":
    main()
