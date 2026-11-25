#!/usr/bin/env python3
"""Mesh regions of the large ERA5 domain (analogue of the MA mesh figure).

Reads the VTK mesh written by era5_domain.py (MaterialID per cell) and draws
the cells coloured by region: lowland (MaterialID 1/3), warm water (2/4),
highland (5/6), cold water (7/8); the exterior pad (3, 4, 6, 8) is drawn in
lighter shades.  Model coordinates (LCC, degree units) with a 10-degree
graticule; the observation count per region is given in the legend.
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch

import era5_domain as E


def read_vtk(path):
    with open(path) as f:
        lines = f.read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("POINTS"))
    n = int(lines[i].split()[1])
    pts = np.array([list(map(float, lines[i + 1 + k].split()[:2])) for k in range(n)])
    j = next(k for k, l in enumerate(lines) if l.startswith("CELLS"))
    m = int(lines[j].split()[1])
    cells = np.array([list(map(int, lines[j + 1 + k].split()[1:4])) for k in range(m)])
    k0 = next(k for k, l in enumerate(lines) if l.startswith("LOOKUP_TABLE"))
    mat = np.array([int(lines[k0 + 1 + k]) for k in range(m)])
    return pts, cells, mat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", required=True)
    p.add_argument("--obs_lonlat", default=None)
    p.add_argument("--rect", type=float, nargs=4, default=[-28.6, 23.4, -19.0, 19.0])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    pts, cells, mat = read_vtk(args.mesh)
    x0, x1, y0, y1 = args.rect
    col = {1: "#7fae5a", 3: "#c9dfb8", 2: "#4c8fd6", 4: "#b8d4f2", 5: "#9a6a3a", 6: "#d9c1a6", 7: "#1f3f7a",
           8: "#9fb0d0"}
    fig, ax = plt.subplots(figsize=(9.5, 6.4), constrained_layout=True)
    polys = pts[cells]
    pc = PolyCollection(polys, facecolors=[col[int(m)] for m in mat], edgecolors="none", rasterized=True)
    ax.add_collection(pc)
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=0.8)
    for la in range(10, 71, 10):
        gl = np.linspace(-150, -10, 400)
        gx, gy = E.proj.fwd(gl, np.full_like(gl, la))
        ax.plot(gx, gy, color="0.3", lw=0.35, ls=(0, (3, 3)))
    for lo in range(-130, -9, 10):
        gl = np.linspace(5, 75, 300)
        gx, gy = E.proj.fwd(np.full_like(gl, lo), gl)
        ax.plot(gx, gy, color="0.3", lw=0.35, ls=(0, (3, 3)))
    pad = 4.2
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ (degrees)")
    ax.set_ylabel(r"$y$ (degrees)")
    labels = [("lowland land (<1000 m)", 1), ("warm water", 2), ("highland land (≥1000 m)", 5),
              ("cold water (July SST <12°C)", 7)]
    counts = {}
    info = os.path.splitext(args.mesh)[0] + "_info.json"
    handles = []
    for name, m in labels:
        nc = int((mat == m).sum())
        handles.append(Patch(color=col[m], label=f"{name}: {nc} cells"))
    handles.append(Patch(color="#dddddd", label="exterior pad (lighter shades)"))
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
    fig.savefig(args.out, dpi=220)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
