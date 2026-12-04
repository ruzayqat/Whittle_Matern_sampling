#!/usr/bin/env python3
"""Inputs for re-running Sections 5.2.2, 5.2.3, 5.3.1 and Supplement S2 with the
region-aware assembly (direct far field with region-dependent kernels,
local-order Duffy rules) of the TLR likelihood server.

The older runs used the H2 far field, whose admissible blocks take s and kappa
from the default "Fractional Power Function" of the prm file instead of the
per-user-index values, and Duffy rules built for the global maximal order.

Sub-commands (all write into --out):
  points concentric       plotting grid over [-3.1, 3.1]^2 and the lines y = 0, x = 0 (obs_coords.txt),
                          a dummy replicate file and the sampling parameters (s_in, s_out) = (0.55, 0.9),
                          kappa = 0.7, mu = 1, no noise (params.json)
  points ma --mesh VTK    plotting grid over the land--water mesh (0.01 deg) and the lines y = 41.75, 42.25
                          (lon/lat degrees), parameters (s_land, s_water) = (0.55, 0.9), kappa = 0.7
  nested                  the 19 x 19 observation grid of Supplement S2 (points with r < 0.65, n_o = 249) and
                          the true parameters s = (0.80, 0.62), kappa = (1, 3), mu = (1, 2), sigma_o = 0.1
  reps --samples NPZ --n_raw N --file F
                          the samples y of a sampling run as a replicate file (n_raw x n, input-row order)
"""
import argparse
import json
import os

import numpy as np


def write_common(out, pts, params, meta):
    os.makedirs(out, exist_ok=True)
    np.savetxt(os.path.join(out, "obs_coords.txt"), pts, fmt="%.8f", header="x y")
    np.savetxt(os.path.join(out, "obs_dummy.txt"), np.zeros((len(pts), 1)), fmt="%.1f")
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(params, f, indent=1)
    with open(os.path.join(out, "points_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{len(pts)} points -> {out}")


def read_vtk(path):
    with open(path) as f:
        lines = f.read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("POINTS"))
    n = int(lines[i].split()[1])
    pts = np.array([list(map(float, lines[i + 1 + k].split()[:2])) for k in range(n)])
    j = next(k for k, l in enumerate(lines) if l.startswith("CELLS"))
    m = int(lines[j].split()[1])
    tri = np.array([list(map(int, lines[j + 1 + k].split()[1:4])) for k in range(m)])
    c = next(k for k, l in enumerate(lines) if l.startswith("SCALARS"))
    mat = np.array([int(lines[c + 2 + k]) for k in range(m)])
    return pts, tri, mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["points", "nested", "reps"])
    ap.add_argument("case", nargs="?", default=None)
    ap.add_argument("--out", default=".")
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--n_raw", type=int, default=0)
    ap.add_argument("--file", default=None)
    args = ap.parse_args()

    if args.what == "points" and args.case == "concentric":
        g = np.round(np.arange(-3.1, 3.1 + 1e-9, 0.02), 6)
        X, Y = np.meshgrid(g, g)
        ln = np.round(np.arange(-3.0, 3.0 + 1e-9, 0.004), 6)
        pts = np.concatenate([np.column_stack([X.ravel(), Y.ravel()]),
                              np.column_stack([ln, np.zeros_like(ln)]),
                              np.column_stack([np.zeros_like(ln), ln])])
        params = dict(s_in=0.55, s_out=0.9, kappa_in=0.7, kappa_out=0.7, mu_in=1.0, mu_out=1.0, sigma2_o=0.0)
        meta = dict(case="concentric", grid=[len(g), len(g)], gx=g.tolist(), gy=g.tolist(),
                    lines=[dict(name="y = 0", axis="x", start=int(X.size), n=len(ln), t=ln.tolist()),
                           dict(name="x = 0", axis="y", start=int(X.size + len(ln)), n=len(ln), t=ln.tolist())],
                    radii=[1.0, 2.0, 3.0])
        write_common(args.out, pts, params, meta)
    elif args.what == "points" and args.case == "ma":
        mp, tri, mat = read_vtk(args.mesh)
        x0, y0 = mp.min(axis=0)
        x1, y1 = mp.max(axis=0)
        gx = np.round(np.arange(x0, x1 + 1e-9, 0.01), 6)
        gy = np.round(np.arange(y0, y1 + 1e-9, 0.01), 6)
        X, Y = np.meshgrid(gx, gy)
        ln = np.round(np.arange(x0, x1 + 1e-9, 0.0025), 6)
        pts = np.concatenate([np.column_stack([X.ravel(), Y.ravel()]),
                              np.column_stack([ln, np.full_like(ln, 41.75)]),
                              np.column_stack([ln, np.full_like(ln, 42.25)])])
        params = dict(s_land=0.55, s_water=0.9, kappa_land=0.7, kappa_water=0.7, mu_land=1.0, mu_water=1.0,
                      sigma2_o=0.0)
        meta = dict(case="ma", grid=[len(gy), len(gx)], gx=gx.tolist(), gy=gy.tolist(), mesh=os.path.abspath(args.mesh),
                    lines=[dict(name="y = 41.75", axis="x", value=41.75, start=int(X.size), n=len(ln), t=ln.tolist()),
                           dict(name="y = 42.25", axis="x", value=42.25, start=int(X.size + len(ln)), n=len(ln),
                                t=ln.tolist())])
        write_common(args.out, pts, params, meta)
    elif args.what == "nested":
        axis = np.linspace(-0.65, 0.65, 19)
        pts = np.array([(x, y) for x in axis for y in axis if x * x + y * y < 0.65 ** 2])
        params = dict(s_core=0.80, s_ring=0.62, kappa_core=1.0, kappa_ring=3.0, mu_core=1.0, mu_ring=2.0,
                      sigma2_o=0.01)
        r = np.hypot(pts[:, 0], pts[:, 1])
        meta = dict(case="nested", n_o=len(pts), n_core_by_radius=int((r < 0.40).sum()),
                    n_ring_by_radius=int((r >= 0.40).sum()))
        write_common(args.out, pts, params, meta)
    elif args.what == "reps":
        S = np.load(args.samples, allow_pickle=True)
        Y = np.zeros((args.n_raw, S["y"].shape[1]))
        Y[S["rows"]] = S["y"]
        np.savetxt(args.file, Y, fmt="%.10e")
        print(f"replicates {Y.shape} -> {args.file}; located rows {len(S['rows'])} of {args.n_raw}")
    else:
        ap.error("unknown combination")


if __name__ == "__main__":
    main()
