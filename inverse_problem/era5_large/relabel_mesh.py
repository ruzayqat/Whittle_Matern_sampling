#!/usr/bin/env python3
"""Relabel an existing domain-B mesh with a region grid (same nodes and cells).

Every cell gets the region of the label-grid point nearest to its centroid
(the label grid is the 0.25 deg ERA5 grid of the observations, so cells and
observations are classified consistently).  MaterialID encoding read by
solver/source/dealii_utilities.cc: 100 + u for interior cells and 200 + u for
exterior (pad) cells of region u = label + 1, so both share user_index u.
The interior/exterior split is taken from the input mesh.

Usage:
  python relabel_mesh.py --mesh_in era5_B_mesh_b7.vtk --labels regions_cluster.npz --key reg_4x4 \
         --out era5_B_mesh_c8.vtk --names cold_land highplains midlat_land subtrop_land lakes_stl shelf subtrop_sea tropical
"""
import argparse
import json
import os

import numpy as np

import era5_domain as E


def read_vtk(path):
    with open(path) as f:
        lines = f.read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("POINTS"))
    n = int(lines[i].split()[1])
    pts = np.array([list(map(float, lines[i + 1 + k].split()[:3])) for k in range(n)])
    j = next(k for k, l in enumerate(lines) if l.startswith("CELLS"))
    m = int(lines[j].split()[1])
    cells = np.array([list(map(int, lines[j + 1 + k].split()[1:4])) for k in range(m)])
    k0 = next(k for k, l in enumerate(lines) if l.startswith("LOOKUP_TABLE"))
    mat = np.array([int(lines[k0 + 1 + k]) for k in range(m)])
    return pts, cells, mat


def is_interior(mat):
    """Interior cells of the earlier encodings (1, 2, odd 5..15, 101..115)."""
    return np.isin(mat, [1, 2]) | ((mat >= 5) & (mat <= 15) & (mat % 2 == 1)) | ((mat >= 101) & (mat <= 115))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh_in", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--key", default="reg_4x4")
    p.add_argument("--out", required=True)
    p.add_argument("--names", nargs="*", default=None)
    args = p.parse_args()
    E.set_proj(E.DOMAIN_B["lam0"], E.DOMAIN_B["phi0"])
    pts, cells, mat = read_vtk(args.mesh_in)
    lab = np.load(args.labels)
    glon, glat, reg = lab["lon"], lab["lat"], lab[args.key].copy()
    # fill unlabelled grid points (outside the labelled area) with the nearest label
    if np.any(reg < 0):
        from scipy.ndimage import distance_transform_edt
        _, (ii, jj) = distance_transform_edt(reg < 0, return_indices=True)
        reg = reg[ii, jj]
    cx = pts[cells, 0].mean(axis=1)
    cy = pts[cells, 1].mean(axis=1)
    clon, clat = E.proj.inv(cx, cy)
    jn = np.clip(np.rint((clon - glon[0]) / (glon[1] - glon[0])).astype(int), 0, len(glon) - 1)
    inn = np.clip(np.rint((clat - glat[0]) / (glat[1] - glat[0])).astype(int), 0, len(glat) - 1)
    code = reg[inn, jn]
    inter = is_interior(mat)
    new = np.where(inter, 100 + code + 1, 200 + code + 1)
    R = int(code.max()) + 1
    names = args.names or [f"region{r + 1}" for r in range(R)]
    info = dict(source_mesh=os.path.basename(args.mesh_in), labels=os.path.basename(args.labels), key=args.key,
                encoding="MaterialID 100+u interior, 200+u exterior; user_index u = label + 1", regions={})
    for r in range(R):
        ni = int(((code == r) & inter).sum())
        ne = int(((code == r) & ~inter).sum())
        info["regions"][names[r]] = dict(user_index=r + 1, interior_cells=ni, exterior_cells=ne)
        print(f"  region {r + 1} {names[r]:14s}: interior cells {ni:6d}, exterior cells {ne:6d}")
    with open(args.mesh_in) as f:
        text = f.read()
    head = text[:text.index("LOOKUP_TABLE")]
    head = head + "LOOKUP_TABLE default\n"
    with open(args.out, "w") as f:
        f.write(head)
        for v in new:
            f.write(f"{int(v)}\n")
    with open(os.path.splitext(args.out)[0] + "_info.json", "w") as f:
        json.dump(info, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
