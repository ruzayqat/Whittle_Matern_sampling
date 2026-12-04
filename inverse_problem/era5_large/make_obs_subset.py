"""Observations of the continental domain at distance >= MARGIN from its boundary (Section 5.3 of the paper).

    python make_obs_subset.py --src $WM_DATA/era5_B --dst $WM_DATA/era5_B_m4 [--margin 4]

The latent field vanishes outside D, so its variance decays towards the boundary of D; the fit of the paper uses
only the grid points at distance at least 4 (degrees of arc, projected coordinates) from the boundary of the
rectangle D.  The script keeps those rows of every per-point file of --src (header lines starting with '#' are
copied, data lines are copied verbatim), writes the kept row numbers to obs_rows_in_full.txt and copies the
metadata files unchanged.  With the data of the paper it gives the 25,900 points of data/era5_B_m4.
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import era5_domain as E  # noqa: E402

PER_POINT = ["obs_coords.txt", "obs_lonlat.txt", "obs_replicates.txt", "obs_replicates_detrend.txt",
             "obs_replicates_helmert.txt"]
META = ["obs_detrend_meta.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with the observations of the whole domain")
    ap.add_argument("--dst", required=True, help="output folder")
    ap.add_argument("--margin", type=float, default=4.0, help="minimum distance to the boundary of D")
    args = ap.parse_args()
    x0, x1, y0, y1 = E.DOMAIN_B["rect"]
    xy = np.loadtxt(os.path.join(args.src, "obs_coords.txt"))[:, :2]
    dist = np.minimum.reduce([xy[:, 0] - x0, x1 - xy[:, 0], xy[:, 1] - y0, y1 - xy[:, 1]])
    keep = np.flatnonzero(dist >= args.margin)
    os.makedirs(args.dst, exist_ok=True)
    for f in PER_POINT:
        src = os.path.join(args.src, f)
        if not os.path.exists(src):
            continue
        lines = open(src).read().splitlines(keepends=True)
        head = [l for l in lines if l.startswith("#")]
        data = [l for l in lines if not l.startswith("#") and l.strip()]
        if len(data) != len(xy):
            sys.exit(f"{f}: {len(data)} data lines, expected {len(xy)}")
        with open(os.path.join(args.dst, f), "w") as out:
            out.writelines(head + [data[i] for i in keep])
    np.savetxt(os.path.join(args.dst, "obs_rows_in_full.txt"), keep, fmt="%d")
    for f in META:
        if os.path.exists(os.path.join(args.src, f)):
            shutil.copy(os.path.join(args.src, f), args.dst)
    print(f"kept {len(keep)} of {len(xy)} points at distance >= {args.margin} from the boundary of D -> {args.dst}")


if __name__ == "__main__":
    main()
