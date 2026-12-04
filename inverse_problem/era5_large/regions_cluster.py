#!/usr/bin/env python3
"""Data-driven regions for domain B from the full 1979-2022 monthly record.

Instead of thresholds on one month, every 0.25 deg grid point of domain B (and
of its exterior pad) is described by the average behaviour of its skin
temperature over all 528 monthly means 1979-2022:

  Tm   annual-mean temperature (C)
  A1   amplitude of the mean annual cycle (first harmonic, C)
  sd   interannual variability: SD of the deseasonalized monthly anomalies (C)
  lg1  log roughness: lag-1 semivariogram of the anomalies (pairs of the same
       surface type), i.e. the size of the small-scale increments

The features are smoothed within land and within water (Gaussian, sigma grid
points), standardized, and clustered by k-means separately over land and over
water, so that every region is purely land or purely water and groups the
points with the same climate behaviour.  Fragments smaller than min_size grid
points are merged into the neighbouring region of the same surface type.

For each candidate (K_land, K_water) the fraction of the variance of every
feature and of every monthly climatology explained by the partition (R2) is
reported, together with the current threshold-based scheme b7.  Writes
regions_cluster.npz, regions_cluster.json and figures.
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import era5_domain as E
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))

YEARS = list(range(1979, 2023))
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_box(glon, glat):
    """Monthly means (n_year, 12, nlat, nlon) in C on the label grid."""
    import xarray as xr
    lon, lat, _ = E.load_lsm()
    lon_w = np.where(lon > 180, lon - 360, lon)
    ii = np.array([int(np.argmin(np.abs(lat - a))) for a in glat])
    jj = np.array([int(np.argmin(np.abs(lon_w - o))) for o in glon])
    assert np.all(np.diff(ii) == 1) and np.all(np.diff(jj) == 1)
    F = np.zeros((len(YEARS), 12, len(glat), len(glon)), dtype=np.float32)
    for k, y in enumerate(YEARS):
        f = os.path.join(E.RAW, f"e5.moda.an.sfc.128_235_skt.ll025sc.{y}010100_{y}120100.nc")
        with xr.open_dataset(f) as ds:
            v = ds["SKT"].isel(latitude=slice(ii[0], ii[-1] + 1), longitude=slice(jj[0], jj[-1] + 1)).values
            mon = ds["time"].values.astype("datetime64[M]").astype(int) % 12
        for t in range(v.shape[0]):
            F[k, mon[t]] = v[t] - 273.15
    return F


def masked_smooth(field, mask, sigma):
    from scipy.ndimage import gaussian_filter
    if sigma <= 0:
        return np.where(mask, field, np.nan)
    f = np.where(mask & np.isfinite(field), field, 0.0)
    w = gaussian_filter((mask & np.isfinite(field)).astype(float), sigma)
    return np.where(mask, gaussian_filter(f, sigma) / np.maximum(w, 1e-12), np.nan)


def kmeans(X, K, restarts=20, iters=200, seed=0):
    """k-means++ / Lloyd, best of several restarts (deterministic seed)."""
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)
    for _ in range(restarts):
        C = [X[rng.integers(len(X))]]
        for _k in range(1, K):
            d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
            C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        C = np.array(C)
        for _it in range(iters):
            lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
            Cn = np.array([X[lab == k].mean(0) if np.any(lab == k) else C[k] for k in range(K)])
            if np.allclose(Cn, C):
                break
            C = Cn
        sse = float(((X - C[lab]) ** 2).sum())
        if sse < best[0]:
            best = (sse, lab, C)
    return best[1], best[2], best[0]


def merge_fragments(reg, land, active, min_size):
    from scipy.ndimage import label
    for _ in range(4):
        changed = 0
        for k in np.unique(reg[active]):
            labk, nk = label((reg == k) & active)
            sizes = np.bincount(labk.ravel())
            for comp in np.where(sizes[1:] < min_size)[0] + 1:
                mk = labk == comp
                ring = np.zeros_like(mk)
                ring[1:] |= mk[:-1]
                ring[:-1] |= mk[1:]
                ring[:, 1:] |= mk[:, :-1]
                ring[:, :-1] |= mk[:, 1:]
                ring &= ~mk & active & (land == land[mk][0])
                cand = reg[ring]
                cand = cand[cand != k]
                if cand.size == 0:
                    continue
                reg[mk] = np.bincount(cand).argmax()
                changed += 1
        if changed == 0:
            break
    return reg


def mode_filter(reg, land, active, passes=2):
    out = reg.copy()
    for _ in range(passes):
        src = out.copy()
        H, W = src.shape
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                if not active[i, j]:
                    continue
                blk = src[i - 1:i + 2, j - 1:j + 2]
                ok = active[i - 1:i + 2, j - 1:j + 2] & (land[i - 1:i + 2, j - 1:j + 2] == land[i, j])
                v = blk[ok]
                if v.size:
                    c = np.bincount(v)
                    if c.max() >= 5:
                        out[i, j] = c.argmax()
    return out


def r2(field, reg, mask):
    f = field[mask]
    g = reg[mask]
    tot = np.sum((f - f.mean()) ** 2)
    within = sum(np.sum((f[g == r] - f[g == r].mean()) ** 2) for r in np.unique(g))
    return float(1 - within / tot)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(DATA, "era5_B/regions"))
    p.add_argument("--sigma", type=float, default=1.5)
    p.add_argument("--min_size", type=int, default=60)
    p.add_argument("--pad", type=float, default=4.5, help="exterior pad (projected degrees) that needs labels")
    p.add_argument("--klist", default="3x3,3x4,4x3,4x4,5x3,5x4", help="candidate K_land x K_water")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    E.set_proj(E.DOMAIN_B["lam0"], E.DOMAIN_B["phi0"])
    glon, glat, greg_b7 = E.b7_grid()  # label grid of the mesh (0.25 deg) and the scheme b7
    LON, LAT = np.meshgrid(glon, glat)
    px, py = E.proj.fwd(LON, LAT)
    x0, x1, y0, y1 = E.DOMAIN_B["rect"]
    interior = (px > x0) & (px < x1) & (py > y0) & (py < y1)
    active = (px > x0 - args.pad) & (px < x1 + args.pad) & (py > y0 - args.pad) & (py < y1 + args.pad)
    lon_g, lat_g, lsm_full = E.load_lsm()
    lon_w = np.where(lon_g > 180, lon_g - 360, lon_g)
    ii = np.array([int(np.argmin(np.abs(lat_g - a))) for a in glat])
    jj = np.array([int(np.argmin(np.abs(lon_w - o))) for o in glon])
    land = lsm_full[np.ix_(ii, jj)] >= 0.5

    F = load_box(glon, glat)
    clim12 = F.mean(axis=0)  # (12, nlat, nlon)
    Tm = clim12.mean(axis=0)
    w = 2 * np.pi / 12
    c1 = np.tensordot(np.exp(-1j * w * np.arange(12)), clim12, axes=(0, 0))
    A1 = 2 * np.abs(c1) / 12
    phase = (-np.angle(c1) / w) % 12  # month index (0 = Jan) of the maximum
    anom = F - clim12[None]
    sd = anom.reshape(-1, *Tm.shape).std(axis=0)
    # lag-1 semivariogram of the anomalies, pairs of the same surface type
    g = np.zeros(Tm.shape)
    c = np.zeros(Tm.shape)
    for axis in (0, 1):
        a = np.take(anom, np.arange(Tm.shape[axis] - 1), axis=axis + 2)
        b = np.take(anom, np.arange(1, Tm.shape[axis]), axis=axis + 2)
        la = np.take(land, np.arange(Tm.shape[axis] - 1), axis=axis)
        lb = np.take(land, np.arange(1, Tm.shape[axis]), axis=axis)
        same = (la == lb).astype(float)
        d2 = 0.5 * ((a - b) ** 2).mean(axis=(0, 1)) * same
        s0 = [slice(None), slice(None)]
        s1 = [slice(None), slice(None)]
        s0[axis] = slice(0, -1)
        s1[axis] = slice(1, None)
        g[tuple(s0)] += d2
        c[tuple(s0)] += same
        g[tuple(s1)] += d2
        c[tuple(s1)] += same
    g1 = np.where(c > 0, g / np.maximum(c, 1), np.nan)  # no same-type neighbour: undefined
    lg1 = np.log(np.maximum(g1, 1e-8))
    feats = dict(Tm=Tm, A1=A1, sd=sd, lg1=lg1)
    names = list(feats)
    sm = {k: np.where(land, masked_smooth(v, land, args.sigma), masked_smooth(v, ~land, args.sigma))
          for k, v in feats.items()}

    results = {}
    label_grids = {}
    for spec in args.klist.split(","):
        KL, KW = (int(v) for v in spec.split("x"))
        reg = np.full(Tm.shape, -1, dtype=int)
        off = 0
        centers = {}
        for surf, K in ((True, KL), (False, KW)):
            m = active & (land == surf)
            X = np.column_stack([sm[k][m] for k in names])
            X = np.where(np.isfinite(X), X, np.nanmean(X, axis=0))
            mu, sg = X.mean(0), X.std(0)
            lab, C, _ = kmeans((X - mu) / sg, K, seed=1 + K + 10 * int(surf))
            # order the clusters by annual-mean temperature (coldest first)
            order = np.argsort(C[:, 0])
            rank = np.empty(K, int)
            rank[order] = np.arange(K)
            reg[m] = off + rank[lab]
            for k in range(K):
                centers[off + rank[k]] = dict(surface="land" if surf else "water",
                                              **{n: float(C[k, q] * sg[q] + mu[q]) for q, n in enumerate(names)})
            off += K
        reg = mode_filter(reg, land, active)
        reg = merge_fragments(reg, land, active, args.min_size)
        label_grids[spec] = reg
        ev = {f"R2_{n}": r2(feats[n], reg, interior) for n in names}
        ev.update({f"R2_clim_{MONTHS[m]}": r2(clim12[m], reg, interior) for m in range(12)})
        ev["n_interior"] = {int(r): int(((reg == r) & interior).sum()) for r in np.unique(reg[interior])}
        ev["centers"] = {int(k): v for k, v in centers.items()}
        results[spec] = ev
        print(f"{spec}: " + "  ".join(f"{n} {ev['R2_' + n]:.2f}" for n in names) +
              "  clim Jan/Apr/Jul/Oct " + "/".join(f"{ev['R2_clim_' + mm]:.2f}" for mm in ("Jan", "Apr", "Jul", "Oct")),
              flush=True)
    b7 = np.where(active, greg_b7, -1)
    ev = {f"R2_{n}": r2(feats[n], b7, interior) for n in names}
    ev.update({f"R2_clim_{MONTHS[m]}": r2(clim12[m], b7, interior) for m in range(12)})
    results["b7"] = ev
    print("b7 : " + "  ".join(f"{n} {ev['R2_' + n]:.2f}" for n in names) +
          "  clim Jan/Apr/Jul/Oct " + "/".join(f"{ev['R2_clim_' + mm]:.2f}" for mm in ("Jan", "Apr", "Jul", "Oct")))

    np.savez_compressed(os.path.join(args.out, "regions_cluster.npz"), lon=glon, lat=glat, land=land,
                        interior=interior, active=active, Tm=Tm, A1=A1, phase=phase, sd=sd, g1=g1,
                        **{f"reg_{k}": v for k, v in label_grids.items()})
    with open(os.path.join(args.out, "regions_cluster.json"), "w") as f:
        json.dump(results, f, indent=1)

    # ------------------------------------------------------------ figures
    pad = 1.0
    def frame(ax):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=0.8)
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    def bounds(ax, reg, lw=0.6):
        for r in np.unique(reg[interior]):
            ax.contour(px, py, np.where(active, (reg == r).astype(float), np.nan), levels=[0.5], colors="k",
                       linewidths=lw)

    show = np.where(interior, 1.0, np.nan)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    for ax, (k, title, cmap) in zip(axs.ravel(), (("Tm", "annual-mean skin temperature (C)", "RdYlBu_r"),
                                                 ("A1", "amplitude of the annual cycle (C)", "viridis"),
                                                 ("sd", "interannual SD of monthly anomalies (C)", "magma"),
                                                 ("lg1", "log lag-1 semivariogram of anomalies", "cividis"))):
        v = feats[k] * show
        lo, hi = np.nanpercentile(v, [1, 99])
        pc = ax.pcolormesh(px, py, v, cmap=cmap, vmin=lo, vmax=hi, shading="auto", rasterized=True)
        bounds(ax, label_grids[args.klist.split(",")[0]], lw=0.4)
        frame(ax)
        ax.set_title(title, fontsize=11)
        fig.colorbar(pc, ax=ax, fraction=0.03)
    fig.savefig(os.path.join(args.out, "regions_features.png"), dpi=130)

    specs = args.klist.split(",")
    ncol = 3
    nrow = int(np.ceil(len(specs) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.6 * nrow + 0.4), constrained_layout=True)
    from matplotlib.colors import ListedColormap
    land_cols = plt.cm.YlOrBr(np.linspace(0.3, 0.95, 5))
    sea_cols = plt.cm.Blues(np.linspace(0.3, 0.95, 5))
    for ax, spec in zip(np.ravel(axs), specs):
        reg = label_grids[spec]
        KL, KW = (int(v) for v in spec.split("x"))
        cols = [land_cols[k] for k in range(KL)] + [sea_cols[k] for k in range(KW)]
        ax.pcolormesh(px, py, np.ma.masked_where(~interior, reg), cmap=ListedColormap(cols), vmin=-0.5,
                      vmax=KL + KW - 0.5, shading="auto", rasterized=True)
        bounds(ax, reg)
        frame(ax)
        ev = results[spec]
        ax.set_title(f"{KL} land + {KW} water: R$^2$ Tm {ev['R2_Tm']:.2f}, A1 {ev['R2_A1']:.2f}, "
                     f"sd {ev['R2_sd']:.2f}, Jul {ev['R2_clim_Jul']:.2f}", fontsize=10)
        hs = []
        for r, cen in sorted(ev["centers"].items()):
            n = ev["n_interior"].get(r, 0)
            hs.append(Patch(color=cols[r], label=f"{r}: {cen['surface']} Tm {cen['Tm']:.0f}C, A1 {cen['A1']:.0f}C, "
                                                 f"sd {cen['sd']:.1f}C ({n} pts)"))
        ax.legend(handles=hs, fontsize=6.5, loc="lower right", framealpha=0.9)
    for ax in np.ravel(axs)[len(specs):]:
        ax.axis("off")
    fig.savefig(os.path.join(args.out, "regions_candidates.png"), dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
