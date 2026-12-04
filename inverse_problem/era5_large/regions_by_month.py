#!/usr/bin/env python3
"""Do the data-driven regions change from month to month?

For every calendar month m the 4 land + 4 water regions are recomputed from
that month alone (1979-2022): k-means (separately over land and water) on
the month's climatological mean, the interannual SD of its anomalies and the
log lag-1 semivariogram (roughness) of its anomalies, smoothed within land
and water.  Each monthly partition is compared with the year-round partition
of regions_cluster.py (reg_4x4): agreement = fraction of interior points
with the same region under the best one-to-one matching of the regions
(separately for land and water), and the fractions of the month's feature
variances explained by the monthly and by the year-round partition (R2).

Writes regions_by_month.npz (label grids reg_m01 ... reg_m12),
regions_by_month.json and regions_by_month.png.
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.optimize import linear_sum_assignment

import era5_domain as E
from regions_cluster import MONTHS, kmeans, load_box, masked_smooth, merge_fragments, mode_filter, r2
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))


def roughness(anom, land):
    """log lag-1 semivariogram of anom (n_year, nlat, nlon), same-type pairs."""
    shp = anom.shape[1:]
    g = np.zeros(shp)
    c = np.zeros(shp)
    for axis in (0, 1):
        a = np.take(anom, np.arange(shp[axis] - 1), axis=axis + 1)
        b = np.take(anom, np.arange(1, shp[axis]), axis=axis + 1)
        la = np.take(land, np.arange(shp[axis] - 1), axis=axis)
        lb = np.take(land, np.arange(1, shp[axis]), axis=axis)
        same = (la == lb).astype(float)
        d2 = 0.5 * ((a - b) ** 2).mean(axis=0) * same
        s0 = [slice(None), slice(None)]
        s1 = [slice(None), slice(None)]
        s0[axis] = slice(0, -1)
        s1[axis] = slice(1, None)
        g[tuple(s0)] += d2
        c[tuple(s0)] += same
        g[tuple(s1)] += d2
        c[tuple(s1)] += same
    g1 = np.where(c > 0, g / np.maximum(c, 1), np.nan)
    return np.log(np.maximum(g1, 1e-8))


def cluster(sm, names, land, active, KL, KW, min_size):
    reg = np.full(land.shape, -1, dtype=int)
    off = 0
    for surf, K in ((True, KL), (False, KW)):
        m = active & (land == surf)
        X = np.column_stack([sm[k][m] for k in names])
        X = np.where(np.isfinite(X), X, np.nanmean(X, axis=0))
        mu, sg = X.mean(0), X.std(0)
        lab, C, _ = kmeans((X - mu) / sg, K, seed=1 + K + 10 * int(surf))
        order = np.argsort(C[:, 0])  # coldest first
        rank = np.empty(K, int)
        rank[order] = np.arange(K)
        reg[m] = off + rank[lab]
        off += K
    reg = mode_filter(reg, land, active)
    return merge_fragments(reg, land, active, min_size)


def agreement(a, b, mask, land, KL):
    """Best one-to-one matching agreement of two partitions (land and water separately)."""
    agree = 0
    for surf, labels in ((True, range(0, KL)), (False, range(KL, int(max(a[mask].max(), b[mask].max())) + 1))):
        m = mask & (land == surf)
        la, lb = list(labels), list(labels)
        C = np.array([[np.sum(m & (a == i) & (b == j)) for j in lb] for i in la])
        r, c = linear_sum_assignment(-C)
        agree += C[r, c].sum()
    return agree / mask.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(DATA, "era5_B/regions"))
    p.add_argument("--sigma", type=float, default=1.5)
    p.add_argument("--min_size", type=int, default=60)
    p.add_argument("--pad", type=float, default=4.5)
    p.add_argument("--K", default="4x4")
    args = p.parse_args()
    KL, KW = (int(v) for v in args.K.split("x"))
    E.set_proj(E.DOMAIN_B["lam0"], E.DOMAIN_B["phi0"])
    yr = np.load(os.path.join(args.out, "regions_cluster.npz"))
    glon, glat, land = yr["lon"], yr["lat"], yr["land"]
    interior, active = yr["interior"], yr["active"]
    reg_year = yr[f"reg_{args.K}"]
    LON, LAT = np.meshgrid(glon, glat)
    px, py = E.proj.fwd(LON, LAT)
    x0, x1, y0, y1 = E.DOMAIN_B["rect"]

    F = load_box(glon, glat)  # (n_year, 12, nlat, nlon)
    names = ["Tm", "sd", "lg1"]
    out = dict(K=args.K, months={})
    grids = {}
    for m in range(12):
        Fm = F[:, m]
        Tm = Fm.mean(axis=0)
        anom = Fm - Tm
        feats = dict(Tm=Tm, sd=anom.std(axis=0), lg1=roughness(anom, land))
        sm = {k: np.where(land, masked_smooth(v, land, args.sigma), masked_smooth(v, ~land, args.sigma))
              for k, v in feats.items()}
        reg = cluster(sm, names, land, active, KL, KW, args.min_size)
        grids[f"reg_m{m + 1:02d}"] = reg
        okf = {k: np.where(np.isfinite(v), v, np.nanmean(v[interior])) for k, v in feats.items()}
        rec = dict(agreement_with_year_round=float(agreement(reg, reg_year, interior, land, KL)),
                   R2_month_regions={k: r2(okf[k], reg, interior) for k in names},
                   R2_year_regions={k: r2(okf[k], reg_year, interior) for k in names},
                   n_interior=[int(((reg == r) & interior).sum()) for r in range(KL + KW)])
        out["months"][MONTHS[m]] = rec
        print(f"{MONTHS[m]}: agreement with year-round {rec['agreement_with_year_round']:.2f}; R2 monthly regions "
              + ", ".join(f"{k} {rec['R2_month_regions'][k]:.2f}" for k in names) + " | year-round regions "
              + ", ".join(f"{k} {rec['R2_year_regions'][k]:.2f}" for k in names), flush=True)
    # agreement between consecutive months and with July
    for m in range(12):
        a = grids[f"reg_m{m + 1:02d}"]
        out["months"][MONTHS[m]]["agreement_with_next_month"] = float(
            agreement(a, grids[f"reg_m{(m + 1) % 12 + 1:02d}"], interior, land, KL))
        out["months"][MONTHS[m]]["agreement_with_July"] = float(agreement(a, grids["reg_m07"], interior, land, KL))
    np.savez_compressed(os.path.join(args.out, "regions_by_month.npz"), lon=glon, lat=glat, **grids)
    with open(os.path.join(args.out, "regions_by_month.json"), "w") as f:
        json.dump(out, f, indent=1)

    land_cols = plt.cm.YlOrBr(np.linspace(0.3, 0.95, KL))
    sea_cols = plt.cm.Blues(np.linspace(0.3, 0.95, KW))
    cmap = ListedColormap(list(land_cols) + list(sea_cols))
    fig, axs = plt.subplots(3, 4, figsize=(18, 10.5), constrained_layout=True)
    for m, ax in enumerate(axs.ravel()):
        reg = grids[f"reg_m{m + 1:02d}"]
        ax.pcolormesh(px, py, np.ma.masked_where(~interior, reg), cmap=cmap, vmin=-0.5, vmax=KL + KW - 0.5,
                      shading="auto", rasterized=True)
        for r in range(KL + KW):
            ax.contour(px, py, np.where(active, (reg == r).astype(float), np.nan), levels=[0.5], colors="k",
                       linewidths=0.4)
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=0.8)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        rec = out["months"][MONTHS[m]]
        ax.set_title(f"{MONTHS[m]}: same as year-round {100 * rec['agreement_with_year_round']:.0f}%, "
                     f"as July {100 * rec['agreement_with_July']:.0f}%", fontsize=10)
    fig.suptitle(f"{KL} land + {KW} water regions from each month alone (mean, interannual SD, roughness of the "
                 f"anomalies, 1979-2022); colours ordered by the month's mean temperature", fontsize=12)
    fig.savefig(os.path.join(args.out, "regions_by_month.png"), dpi=120)
    print("wrote", os.path.join(args.out, "regions_by_month.png"))


if __name__ == "__main__":
    main()
