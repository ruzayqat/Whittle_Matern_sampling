#!/usr/bin/env python3
"""Data-driven local smoothness of the ERA5 July replicates.

For every 0.25 deg grid point, the empirical semivariogram of the n_r = 46
July-mean replicates (grand mean removed, as in the likelihood) is evaluated at
lags of one and two grid steps along both axes, using only pairs that stay
inside the same surface class (land / water), and averaged over the replicates.
For a Matern field with smoothness nu < 1 the semivariogram behaves like
h^{2 nu} at small lags, so

    nu_hat(x) = 0.5 * log2( gamma(2 delta) / gamma(delta) )

is a local smoothness index (block-averaged over 1 x 1 degree).  The index is
summarised by surface class (ocean, lakes, lowland, upland, mountain, cold
water) and per candidate domain, to choose a domain with a clear land/water
contrast and, if useful, additional regions.

Writes smoothness_map.npz and a figure.
"""
import os
import sys

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation, label, uniform_filter

import era5_domain as E
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))

RAW = E.RAW
BOX = (-130.0, -20.0, 5.0, 66.0)  # lon0, lon1, lat0, lat1


def load_box():
    lon, lat, lsm = E.load_lsm()
    lon_w = np.where(lon > 180, lon - 360, lon)
    ii = np.where((lat >= BOX[2]) & (lat <= BOX[3]))[0]
    jj = np.where((lon_w >= BOX[0]) & (lon_w <= BOX[1]))[0]
    zf = xr.open_dataset(os.path.join(RAW, "e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc"))
    zname = [v for v in zf.data_vars if v.upper() == "Z"][0]
    elev = zf[zname].values[0][np.ix_(ii, jj)] / 9.80665
    zf.close()
    years, F = E.july_fields(ii, jj)
    return lon_w[jj], lat[ii], lsm[np.ix_(ii, jj)], elev, years, F - 273.15


def local_nu(F, land, block=4):
    """Local smoothness index from within-class increments at lags 1 and 2."""
    Y = F - F.mean()  # single global scalar, as in the likelihood
    g1 = np.zeros(F.shape[1:])
    g2 = np.zeros(F.shape[1:])
    c1 = np.zeros(F.shape[1:])
    c2 = np.zeros(F.shape[1:])
    lat_c = None
    for axis in (1, 2):
        for lag, g, c in ((1, g1, c1), (2, g2, c2)):
            a = np.take(Y, np.arange(Y.shape[axis] - lag), axis=axis)
            b = np.take(Y, np.arange(lag, Y.shape[axis]), axis=axis)
            la = np.take(land, np.arange(land.shape[axis - 1] - lag), axis=axis - 1)
            lb = np.take(land, np.arange(lag, land.shape[axis - 1]), axis=axis - 1)
            same = la == lb
            d2 = 0.5 * ((a - b) ** 2).mean(axis=0) * same
            sl = [slice(None), slice(None)]
            sl[axis - 1] = slice(0, -lag)
            g[tuple(sl)] += d2
            c[tuple(sl)] += same
    g1 = uniform_filter(g1, block) / np.maximum(uniform_filter(c1, block), 1e-9)
    g2 = uniform_filter(g2, block) / np.maximum(uniform_filter(c2, block), 1e-9)
    return 0.5 * np.log2(np.maximum(g2, 1e-12) / np.maximum(g1, 1e-12)), g1


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "era5_large")
    lon, lat, lsm, elev, years, F = load_box()
    land = lsm >= 0.5
    nu, g1 = local_nu(F, land)
    clim = F.mean(axis=0)
    # surface classes
    lab, nlab = label(~land)
    sizes = np.bincount(lab.ravel())
    ocean_lab = np.argmax(sizes[1:]) + 1
    ocean = lab == ocean_lab
    lakes = (~land) & ~ocean
    cold = ocean & (clim < 12.0)
    cls = {
        "ocean (warm, SST>=12C)": ocean & ~cold,
        "ocean (cold, SST<12C)": cold,
        "lakes / inland water": lakes,
        "land <500 m": land & (elev < 500),
        "land 500-1500 m": land & (elev >= 500) & (elev < 1500),
        "land >=1500 m": land & (elev >= 1500),
    }
    print("local smoothness index nu_hat = 0.5 log2 g(2d)/g(d)  (median [IQR]) and lag-1 semivariogram (median, C^2)")
    for k, m in cls.items():
        if m.sum() == 0:
            continue
        q = np.nanpercentile(nu[m], [25, 50, 75])
        print(f"  {k:26s} n={int(m.sum()):7d}  nu_hat={q[1]:.2f} [{q[0]:.2f},{q[2]:.2f}]  g1={np.nanmedian(g1[m]):.3f}")
    np.savez(os.path.join(out, "smoothness_map.npz"), lon=lon, lat=lat, nu=nu, g1=g1, land=land, elev=elev,
             clim=clim, ocean=ocean, lakes=lakes, cold=cold)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    LON, LAT = np.meshgrid(lon, lat)
    p0 = ax[0].pcolormesh(LON, LAT, np.clip(nu, 0, 1), cmap="viridis", shading="nearest", rasterized=True)
    ax[0].contour(LON, LAT, land.astype(float), levels=[0.5], colors="w", linewidths=0.4)
    ax[0].set_title("local smoothness index nu_hat (July replicates, 1979-2024)")
    fig.colorbar(p0, ax=ax[0])
    p1 = ax[1].pcolormesh(LON, LAT, np.log10(np.maximum(g1, 1e-4)), cmap="magma", shading="nearest", rasterized=True)
    ax[1].contour(LON, LAT, land.astype(float), levels=[0.5], colors="c", linewidths=0.4)
    ax[1].set_title("log10 lag-1 semivariogram (C^2)")
    fig.colorbar(p1, ax=ax[1])
    for a in ax:
        a.set_aspect(1.3)
    fig.savefig(os.path.join(out, "smoothness_map.png"), dpi=110)


if __name__ == "__main__":
    main()
