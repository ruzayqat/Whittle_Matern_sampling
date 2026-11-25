#!/usr/bin/env python3
"""
Two-panel ERA5 skin-temperature (skt) data-snapshot figure for the paper.

Left  : a single-day/time July snapshot (15 July 2023, 18 UTC = mid-afternoon
        local) -- the land is much warmer than the ocean, so the land/sea
        contrast is strong.
Right : the July monthly average for the same year (July 2023).

Both panels are the raw ERA5 skin temperature (in degrees Celsius) over the
eastern-Massachusetts box, on the native 0.25 deg longitude/latitude grid.
"""
import argparse
import os

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP_NC = os.path.join(HERE, "era5_ma_skt_20230715_18utc.nc")
MONTHLY_NC = os.path.join(HERE, "era5_ma_july_skt_monthly.nc")
OUT_PDF = "era5_skt_realization.pdf"


def load_snapshot():
    ds = xr.open_dataset(SNAP_NC)
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    skt = np.asarray(ds["skt"].values, dtype=float)
    ds.close()
    skt = np.squeeze(skt)          # (n_lat, n_lon)
    return lon, lat, skt - 273.15  # Kelvin -> Celsius


def load_july_mean(year=2023):
    ds = xr.open_dataset(MONTHLY_NC)
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    t = ds["valid_time"].values
    yrs = t.astype("datetime64[Y]").astype(int) + 1970
    k = int(np.where(yrs == year)[0][0])
    skt = np.asarray(ds["skt"].values, dtype=float)[k]
    ds.close()
    return lon, lat, skt - 273.15


def _grid_edges(coord):
    coord = np.asarray(coord, dtype=float)
    d = np.diff(coord)
    edges = np.empty(coord.size + 1)
    edges[1:-1] = coord[:-1] + d / 2.0
    edges[0] = coord[0] - d[0] / 2.0
    edges[-1] = coord[-1] + d[-1] / 2.0
    return edges


def panel(ax, lon, lat, field, title):
    xe = _grid_edges(lon)
    ye = _grid_edges(lat)
    pcm = ax.pcolormesh(xe, ye, field, cmap=cm.RdYlBu_r, shading="auto")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(r"longitude ($^\circ$E)", fontsize=11)
    ax.set_ylabel(r"latitude ($^\circ$N)", fontsize=11)
    ax.set_aspect("equal")
    cb = ax.figure.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"skin temperature ($^\circ$C)", fontsize=10)
    return pcm


def main():
    lon1, lat1, snap = load_snapshot()
    lon2, lat2, jmean = load_july_mean(2023)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    panel(axes[0], lon1, lat1, snap,
          r"(a) 15 July 2023, 18\,UTC (single snapshot)")
    panel(axes[1], lon2, lat2, jmean,
          r"(b) July 2023 monthly average")
    plt.rcParams["text.usetex"] = False
    for ax, lab in zip(axes, ["(a) 15 July 2023, 18 UTC snapshot",
                              "(b) July 2023 monthly average"]):
        ax.set_title(lab, fontsize=12)

    fig.savefig(OUT_PDF, dpi=200, bbox_inches="tight")
    print(f"wrote {OUT_PDF}")
    print(f"snapshot range  [{snap.min():.1f}, {snap.max():.1f}] C "
          f"(land-sea contrast {snap.max()-snap.min():.1f} C)")
    print(f"July-mean range [{jmean.min():.1f}, {jmean.max():.1f}] C "
          f"(contrast {jmean.max()-jmean.min():.1f} C)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap", default=SNAP_NC, help="hourly snapshot (NetCDF, variable skt)")
    ap.add_argument("--monthly", default=MONTHLY_NC, help="July monthly means (NetCDF, variable skt)")
    ap.add_argument("--out", default=OUT_PDF, help="output file (PDF or PNG)")
    a = ap.parse_args()
    SNAP_NC, MONTHLY_NC, OUT_PDF = a.snap, a.monthly, a.out
    main()
