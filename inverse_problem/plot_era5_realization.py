#!/usr/bin/env python3
"""Plot a single ERA5 skin-temperature (skt) realization over the MA domain.

Renders one snapshot of the ERA5 `skt` field (converted to degrees Celsius)
on the native 0.25-degree grid, with the finite-element mesh footprint
(land/water nodes) overlaid to show the domain geography.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--era5", default="era5_data/era5_ma_instant_2023.nc")
    p.add_argument("--dof-points", default="era5_data/dof_support_points.txt")
    p.add_argument("--var", default="skt")
    p.add_argument("--time-index", type=int, default=0,
                   help="Snapshot index to plot (default 0 = first).")
    p.add_argument("--out", default=None,
                   help="Output path (.png and .pdf written).")
    args = p.parse_args()

    ds = xr.open_dataset(args.era5)
    var = ds[args.var]
    lat = ds["latitude"].values.astype(float)
    lon = ds["longitude"].values.astype(float)
    tvals = ds["valid_time"].values
    k = args.time_index
    field_C = var.isel(valid_time=k).values.astype(float) - 273.15  # K -> C
    tstr = np.datetime_as_string(tvals[k], unit="h").replace("T", " ") + " UTC"

    # cell edges for pcolormesh (grid is regular)
    def edges(a):
        a = np.asarray(a, float)
        d = np.diff(a)
        return np.concatenate([[a[0] - d[0] / 2],
                               a[:-1] + d / 2,
                               [a[-1] + d[-1] / 2]])
    lon_e, lat_e = edges(lon), edges(lat)

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    pc = ax.pcolormesh(lon_e, lat_e, field_C, cmap="RdYlBu_r", shading="auto")
    cb = fig.colorbar(pc, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label(r"skin temperature $[^\circ\mathrm{C}]$")

    # overlay mesh-domain footprint (land/water nodes) if available
    try:
        d = np.loadtxt(args.dof_points)
        x, y, tag = d[:, 1], d[:, 2], d[:, 3].astype(int)
        land, water = tag == 1, tag == 2
        ax.scatter(x[land], y[land], s=3, c="0.15", marker=".",
                   alpha=0.35, linewidths=0, label="land nodes")
        ax.scatter(x[water], y[water], s=3, c="navy", marker=".",
                   alpha=0.35, linewidths=0, label="water nodes")
        ax.legend(loc="upper right", framealpha=0.9, markerscale=4,
                  fontsize=9)
    except OSError:
        pass

    ax.set_xlabel("longitude [deg]")
    ax.set_ylabel("latitude [deg]")
    ax.set_title(f"ERA5 {args.var} snapshot: {tstr}")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    out = args.out or f"era5_{args.var}_realization"
    for ext in (".png", ".pdf"):
        fig.savefig(out + ext, dpi=200, bbox_inches="tight")
        print("wrote", out + ext)
    ds.close()


if __name__ == "__main__":
    main()
