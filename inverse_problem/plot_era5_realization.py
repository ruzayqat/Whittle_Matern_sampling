#!/usr/bin/env python3
"""Plot ERA5 skin-temperature (skt) realizations on the MA finite-element mesh.

Two snapshots (a summer and a winter afternoon) are interpolated bilinearly
from the native ERA5 grid onto the mesh vertices and rendered with tripcolor
so that the triangular cells are visible and the land/water temperature
contrast is clear (water cooler than land in summer, warmer in winter).
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import xarray as xr
from scipy.interpolate import RegularGridInterpolator


def read_vtk_tri(path):
    """Parse an ASCII VTK UNSTRUCTURED_GRID of triangles.

    Returns (points[N,2], triangles[M,3]).
    """
    with open(path) as f:
        lines = f.read().split("\n")
    i = 0
    pts = tris = None
    while i < len(lines):
        tok = lines[i].split()
        if tok and tok[0] == "POINTS":
            n = int(tok[1])
            vals = []
            i += 1
            while len(vals) < 3 * n:
                vals += lines[i].split()
                i += 1
            pts = np.array(vals, float).reshape(n, 3)[:, :2]
            continue
        if tok and tok[0] == "CELLS":
            m = int(tok[1])
            conn = []
            i += 1
            while len(conn) < m and i < len(lines):
                row = lines[i].split()
                if row:
                    conn.append([int(x) for x in row[1:4]])
                i += 1
            tris = np.array(conn, int)
            continue
        i += 1
    return pts, tris


def snapshot_on_mesh(ds, var, verts, k):
    """Bilinearly interpolate snapshot k of `var` onto mesh vertices (deg C)."""
    lat = ds["latitude"].values.astype(float)
    lon = ds["longitude"].values.astype(float)
    arr = ds[var].isel(valid_time=k).values.astype(float)
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        arr = arr[::-1, :]
    if lon[0] > lon[-1]:
        lon = lon[::-1]
        arr = arr[:, ::-1]
    f = RegularGridInterpolator((lat, lon), arr, bounds_error=False,
                                fill_value=None)
    return f(verts[:, ::-1]) - 273.15  # (lat,lon) query; K -> C


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--era5", default="era5_data/era5_ma_instant_2023.nc")
    p.add_argument("--mesh",
                   default="../solver/resources/gmsh/ma_domain.vtk")
    p.add_argument("--var", default="skt")
    p.add_argument("--summer-index", type=int, default=1120,
                   help="Snapshot index for the summer panel.")
    p.add_argument("--winter-index", type=int, default=2044,
                   help="Snapshot index for the winter panel.")
    p.add_argument("--out", default="era5_skt_realization",
                   help="Output path (.png and .pdf written).")
    args = p.parse_args()

    pts, tris = read_vtk_tri(args.mesh)
    triang = Triangulation(pts[:, 0], pts[:, 1], tris)

    ds = xr.open_dataset(args.era5)
    tvals = ds["valid_time"].values

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    for ax, k in zip(axes, (args.summer_index, args.winter_index)):
        z = snapshot_on_mesh(ds, args.var, pts, k)
        tc = ax.tripcolor(triang, z, cmap="RdYlBu_r", shading="gouraud")
        # overlay the triangular cells as thin edges
        ax.triplot(triang, color="k", linewidth=0.12, alpha=0.35)
        cb = fig.colorbar(tc, ax=ax, shrink=0.85, pad=0.02)
        cb.set_label(r"skin temperature $[^\circ\mathrm{C}]$")
        tstr = np.datetime_as_string(tvals[k], unit="h").replace("T", " ") + " UTC"
        ax.set_title(tstr)
        ax.set_xlabel("longitude [deg]")
        ax.set_ylabel("latitude [deg]")
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    for ext in (".png", ".pdf"):
        fig.savefig(args.out + ext, dpi=200, bbox_inches="tight")
        print("wrote", args.out + ext)
    ds.close()


if __name__ == "__main__":
    main()
