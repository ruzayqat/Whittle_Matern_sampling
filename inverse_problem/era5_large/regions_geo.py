#!/usr/bin/env python3
"""Regions of domain B from static geography and climate zone (no clustering).

Land (ERA5 land--sea mask >= 0.5):
  1 mountains & plateaus   ERA5 orography >= 1000 m
  2 cold lowlands          below 1000 m, annual-mean skin temperature < 6 C (boreal / continental)
  3 temperate lowlands     below 1000 m, 6 C <= annual mean < 18 C
  4 warm lowlands          below 1000 m, annual mean >= 18 C (subtropical / tropical)
Water:
  5 Great Lakes            inland water not connected to the ocean
  6 continental shelf      ocean shallower than 200 m (ETOPO1, NOAA NGDC)
  7 Gulf of Mexico & Caribbean (deep water of the two enclosed seas)
  8 northern open Atlantic deep water, annual-mean SST < 20 C (slope water, Gulf Stream north wall)
  9 southern open Atlantic deep water, annual-mean SST >= 20 C (Sargasso Sea, tropical Atlantic)

The annual-mean temperature (1979-2022) is smoothed within land and within
water before the thresholds (Gaussian, sigma grid points) and fragments
smaller than min_size grid points are merged into the neighbouring region of
the same surface type.  The label grid is the 0.25 deg grid of the
observations (as regions_cluster.py), so relabel_mesh.py can use it directly.
"""
import argparse
import json
import os

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label, uniform_filter

import era5_domain as E
from regions_cluster import masked_smooth, merge_fragments
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))

NAMES = ["mountains", "cold_lowland", "temperate_lowland", "warm_lowland", "great_lakes", "shelf", "gulf_carib",
         "north_atlantic", "south_atlantic"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clusters", default=os.path.join(DATA, "era5_B/regions/regions_cluster.npz"))
    p.add_argument("--etopo", default=os.path.join(DATA, "geo/etopo1_box_5min.nc"))
    p.add_argument("--out", default=os.path.join(DATA, "era5_B/regions/regions_geo.npz"))
    p.add_argument("--z_high", type=float, default=1000.0)
    p.add_argument("--t_cold", type=float, default=6.0)
    p.add_argument("--t_warm", type=float, default=18.0)
    p.add_argument("--sst_split", type=float, default=20.0)
    p.add_argument("--shelf_depth", type=float, default=200.0)
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--min_size", type=int, default=60)
    args = p.parse_args()
    rc = np.load(args.clusters)
    glon, glat, land, interior, active, Tm = rc["lon"], rc["lat"], rc["land"], rc["interior"], rc["active"], rc["Tm"]
    LON, LAT = np.meshgrid(glon, glat)
    lon_g, lat_g, _ = E.load_lsm()
    lon_w = np.where(lon_g > 180, lon_g - 360, lon_g)
    ii = np.array([int(np.argmin(np.abs(lat_g - a))) for a in glat])
    jj = np.array([int(np.argmin(np.abs(lon_w - o))) for o in glon])
    elev = E.load_elevation()[np.ix_(ii, jj)]
    # ETOPO1 (5 arc-min) averaged over 3x3 (~ one 0.25 deg cell), then interpolated
    with xr.open_dataset(args.etopo) as ds:
        z = ds["altitude"].values.astype(float)
        elat, elon = ds["latitude"].values, ds["longitude"].values
    z = uniform_filter(np.where(np.isfinite(z), z, 0.0), 3)
    zf = RegularGridInterpolator((elat, elon), z, bounds_error=False, fill_value=np.nan)
    topo = zf(np.column_stack([LAT.ravel(), LON.ravel()])).reshape(LAT.shape)
    # ocean / lakes by connectivity (as classify_b7)
    lab, _ = label(~land)
    i0 = int(np.argmin(np.abs(glat - 30.0)))
    j0 = int(np.argmin(np.abs(glon + 60.0)))
    ocean = lab == lab[i0, j0]
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    ocean = ocean | np.isin(lab, edge[edge > 0])
    lakes = (~land) & (~ocean)
    t_land = masked_smooth(Tm, land, args.sigma)
    t_sea = masked_smooth(Tm, ~land, args.sigma)
    gulf = ocean & (LON < -81.0) & (LAT > 17.8) & (LAT < 31.0)
    carib = ocean & (((LON < -74.0) & (LAT < 21.5)) | ((LON >= -74.0) & (LON < -64.0) & (LAT < 18.5)))
    reg = np.full(land.shape, -1, dtype=int)
    lowland = land & (elev < args.z_high)
    reg[lowland & (t_land < args.t_cold)] = 1
    reg[lowland & (t_land >= args.t_cold) & (t_land < args.t_warm)] = 2
    reg[lowland & (t_land >= args.t_warm)] = 3
    reg[land & (elev >= args.z_high)] = 0
    reg[lakes] = 4
    deep = ocean & ~(topo > -args.shelf_depth)
    reg[ocean & (topo > -args.shelf_depth)] = 5
    reg[deep & (gulf | carib)] = 6
    reg[deep & ~(gulf | carib) & (t_sea < args.sst_split)] = 7
    reg[deep & ~(gulf | carib) & (t_sea >= args.sst_split)] = 8
    reg = np.where(active, reg, -1)
    reg = merge_fragments(reg, land, active, args.min_size)
    info = dict(names=NAMES, thresholds=dict(z_high=args.z_high, t_cold=args.t_cold, t_warm=args.t_warm,
                                             sst_split=args.sst_split, shelf_depth=args.shelf_depth),
                n_interior={NAMES[r]: int(((reg == r) & interior).sum()) for r in range(9)},
                mean_annual_temperature={NAMES[r]: float(Tm[(reg == r) & interior].mean()) for r in range(9)
                                         if ((reg == r) & interior).any()},
                median_elevation_or_depth={NAMES[r]: float(np.median(np.where(land, elev, topo)[(reg == r) & interior]))
                                           for r in range(9) if ((reg == r) & interior).any()})
    np.savez_compressed(args.out, lon=glon, lat=glat, reg_geo9=reg, names=np.array(NAMES))
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
