#!/usr/bin/env python3
"""
Preprocess ERA5 t2m into mean-zero replicate observations on the MA mesh nodes.

Pipeline
--------
1. Read the solver-exported interior support points (dof_support_points.txt,
   written by the C++ `mpi_main_covariance` binary): columns
       global_dof_index  x  y  user_index
   user_index in {1,3} = land, {2,4} = water (see generate_ma_mesh.py).
2. Choose a subset of these interior DoFs as observation "stations"
   (default: a spatially thinned subset, balanced over land/water).
3. Read ERA5 t2m (NetCDF), bilinearly interpolate every time snapshot onto the
   chosen station coordinates -> matrix T of shape (K_time, N_obs).
4. Remove the per-location temporal mean (and optionally the per-snapshot
   spatial mean) so each row is a mean-zero replicate y^(k).
5. Write:
       obs_dof_indices.txt   - global DoF indices of the chosen stations
       obs_coords.txt        - x y user_index of the chosen stations
       obs_replicates.npy    - (K_time, N_obs) de-meaned replicate matrix Y

The replicate matrix Y and obs_dof_indices.txt feed mle_inverse.py.

Note on coordinates: the MA mesh uses (lon, lat) directly as (x, y); ERA5 is on
a (lon, lat) grid, so interpolation is a direct lon/lat bilinear lookup.

Usage
-----
    python3 era5_preprocess.py \
        --dof-points ../solver/build/dof_support_points.txt \
        --era5 era5_ma_t2m.nc \
        --n-obs 120
"""

import argparse
import sys

import numpy as np


def load_dof_points(path):
    """Return arrays idx (int), xy (N,2), uidx (int) for interior DoFs."""
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data[None, :]
    idx = data[:, 0].astype(np.int64)
    xy = data[:, 1:3].astype(float)
    uidx = data[:, 3].astype(int)
    # Column 4 (if present) is the constrained flag: 1 = constrained DoF.
    # A unit RHS at a constrained (hanging/boundary) DoF breaks the fractional
    # CG solve, so such DoFs must not be used as observation stations.
    if data.shape[1] >= 5:
        free = data[:, 4].astype(int) == 0
    else:
        free = np.ones(len(idx), dtype=bool)
    return idx, xy, uidx, free


def thin_subset(xy, uidx, n_obs, seed=0, free=None):
    """
    Pick ~n_obs points, balanced between land (uidx in {1,3}) and water
    ({2,4}), spatially thinned via a coarse grid to avoid clustering.
    Only unconstrained DoFs (free True) are eligible.
    """
    rng = np.random.default_rng(seed)
    if free is None:
        free = np.ones(len(uidx), dtype=bool)
    is_land = np.isin(uidx, [1, 3])
    chosen = []

    for mask in (is_land & free, (~is_land) & free):
        pts = np.where(mask)[0]
        if pts.size == 0:
            continue
        target = max(1, n_obs // 2)
        # Spatial thinning: bin onto a grid, keep one random point per bin.
        sub = xy[pts]
        ncell = max(1, int(np.ceil(np.sqrt(target))))
        x0, y0 = sub.min(0)
        x1, y1 = sub.max(0)
        gx = np.minimum(((sub[:, 0] - x0) / max(x1 - x0, 1e-9) * ncell).astype(int),
                        ncell - 1)
        gy = np.minimum(((sub[:, 1] - y0) / max(y1 - y0, 1e-9) * ncell).astype(int),
                        ncell - 1)
        buckets = {}
        for local_i, (cx, cy) in enumerate(zip(gx, gy)):
            buckets.setdefault((cx, cy), []).append(pts[local_i])
        picks = [rng.choice(v) for v in buckets.values()]
        if len(picks) > target:
            picks = list(rng.choice(picks, size=target, replace=False))
        chosen.extend(picks)

    chosen = np.array(sorted(set(int(c) for c in chosen)), dtype=np.int64)
    return chosen


def interp_era5(era5_path, station_xy, var_name="t2m", hours=None):
    """
    Bilinearly interpolate every snapshot of `var_name` onto station_xy
    (lon, lat). If `hours` is given (list of ints in 0..23), keep only the
    snapshots whose UTC hour is in that set (e.g. [3,9,15] for 6-hour spacing).
    Returns T of shape (K_time, N_obs).
    """
    try:
        import xarray as xr
    except ImportError:
        sys.exit("ERROR: xarray not installed. Run: pip install xarray netCDF4 scipy")
    from scipy.interpolate import RegularGridInterpolator

    ds = xr.open_dataset(era5_path)
    # Coordinate names vary ('latitude'/'longitude' or 'lat'/'lon');
    # time may be 'time' or 'valid_time'.
    if var_name not in ds:
        sys.exit(f"ERROR: variable '{var_name}' not in {era5_path}; "
                 f"available: {list(ds.data_vars)}")
    var = ds[var_name]
    lat_name = "latitude" if "latitude" in var.coords else "lat"
    lon_name = "longitude" if "longitude" in var.coords else "lon"
    time_name = "valid_time" if "valid_time" in var.dims else (
        "time" if "time" in var.dims else var.dims[0])

    if hours is not None:
        tvals = ds[time_name].values
        keep = np.isin(tvals.astype("datetime64[h]").astype(int) % 24, hours)
        var = var.isel({time_name: np.where(keep)[0]})
        print(f"  time subsampling to UTC hours {sorted(hours)}: "
              f"{keep.sum()} of {keep.size} snapshots kept")

    lats = ds[lat_name].values.astype(float)
    lons = ds[lon_name].values.astype(float)
    arr = var.transpose(time_name, lat_name, lon_name).values.astype(float)

    # RegularGridInterpolator needs strictly increasing axes.
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        arr = arr[:, ::-1, :]
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        arr = arr[:, :, ::-1]

    pts = station_xy[:, ::-1]  # (lat, lon) order for the interpolator
    K = arr.shape[0]
    T = np.empty((K, station_xy.shape[0]), dtype=float)
    for k in range(K):
        f = RegularGridInterpolator((lats, lons), arr[k],
                                    bounds_error=False, fill_value=None)
        T[k] = f(pts)
    ds.close()
    return T


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dof-points", required=True,
                   help="dof_support_points.txt from the solver.")
    p.add_argument("--era5", required=True, help="ERA5 NetCDF file.")
    p.add_argument("--var", default="t2m",
                   help="Variable to extract: t2m (2m temp), skt (skin temp), "
                        "sst (sea surface temp, water only), tcrw, tp. "
                        "Default t2m.")
    p.add_argument("--n-obs", type=int, default=120,
                   help="Approx number of observation stations (default 120).")
    p.add_argument("--remove-spatial-mean", action="store_true",
                   help="Also subtract per-snapshot spatial mean.")
    p.add_argument("--hours", type=int, nargs="+", default=None,
                   help="Keep only snapshots at these UTC hours, e.g. "
                        "--hours 3 9 15 for 6-hour spacing (reduces temporal "
                        "autocorrelation). Default: keep all.")
    p.add_argument("--outdir", default=".", help="Output directory.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    idx, xy, uidx, free = load_dof_points(args.dof_points)
    print(f"Loaded {len(idx)} interior DoFs "
          f"(land={np.isin(uidx, [1,3]).sum()}, water={np.isin(uidx,[2,4]).sum()}; "
          f"{int(free.sum())} unconstrained)")

    sel = thin_subset(xy, uidx, args.n_obs, seed=args.seed, free=free)
    obs_idx = idx[sel]
    obs_xy = xy[sel]
    obs_uidx = uidx[sel]
    print(f"Selected {len(sel)} stations "
          f"(land={np.isin(obs_uidx,[1,3]).sum()}, water={np.isin(obs_uidx,[2,4]).sum()})")

    T = interp_era5(args.era5, obs_xy, var_name=args.var, hours=args.hours)
    print(f"Interpolated ERA5 '{args.var}': "
          f"{T.shape[0]} snapshots x {T.shape[1]} stations")
    if not np.all(np.isfinite(T)):
        nbad = int((~np.isfinite(T)).any(axis=0).sum())
        print(f"  WARNING: {nbad} stations have non-finite values for "
              f"'{args.var}' (e.g. sst is undefined over land).")

    # De-trend: remove per-location temporal mean (mean-zero in time).
    Y = T - T.mean(axis=0, keepdims=True)
    if args.remove_spatial_mean:
        Y = Y - Y.mean(axis=1, keepdims=True)

    import os
    os.makedirs(args.outdir, exist_ok=True)
    np.savetxt(os.path.join(args.outdir, "obs_dof_indices.txt"),
               obs_idx, fmt="%d")
    np.savetxt(os.path.join(args.outdir, "obs_coords.txt"),
               np.column_stack([obs_xy, obs_uidx]),
               fmt=["%.8f", "%.8f", "%d"], header="x y user_index")
    np.save(os.path.join(args.outdir, "obs_replicates.npy"), Y)
    print(f"Wrote obs_dof_indices.txt, obs_coords.txt, obs_replicates.npy "
          f"to {args.outdir}")


if __name__ == "__main__":
    main()
