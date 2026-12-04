#!/usr/bin/env python3
"""Samples of the fitted regional model versus the July anomalies (Section 5.3).

The model of the July anomalies is y(x) = u(x) / mu_r(x) + sigma_o eps(x) with
u ~ N(0, Q^{-1}), Q = A M^{-1} A at the fitted (s_r, kappa_r); the samples of u
at the observation points come from ``tlr_mle_driver.py sample`` (samples.npz).

Figures (prefix --out):
  _maps     four observed July anomalies (July mean minus the 1979-2024 July
            mean at every grid point; years at the 20/40/60/80 % quantiles of
            the spatial SD, i.e. not hand-picked) above four model samples,
            same colour scale, region boundaries;
  _vario    empirical semivariograms within every region, gamma(h) =
            E[(y(x) - y(x'))^2] / 2 for pairs x, x' of the same region at
            distance h: data (the 45 Helmert contrasts, which are iid with the
            covariance of the anomalies) against the model (groups of 45
            samples: median and range over the groups, i.e. the spread of a
            45-replicate estimate under the model);
  _sd       pointwise standard deviation of the anomalies: data, model, ratio.
A JSON summary (variance and small-lag semivariogram ratios per region) is
written next to the figures.

With --final a final_point.json of the same theta_s (e.g. the high-accuracy
re-evaluation of the best point) the samples are rescaled with its
(mu_r, sigma_o); the samples of u depend on theta_s only.
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy.spatial import cKDTree

import era5_domain as E
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))

KM = 111.19  # km per projected degree unit
PRETTY = dict(cold_land="cold continental land", highplains="western high plains", midlat_land="mid-latitude land",
              subtrop_land="subtropical land", lakes_stl="Great Lakes & St. Lawrence", shelf="shelf water",
              subtrop_sea="subtropical Atlantic & Gulf", tropical="tropical sea", mountains="mountains & plateaus",
              cold_lowland="cold lowlands", temperate_lowland="temperate lowlands", warm_lowland="warm lowlands",
              great_lakes="Great Lakes", gulf_carib="Gulf of Mexico & Caribbean", north_atlantic="northern Atlantic",
              south_atlantic="southern Atlantic")


def edges(c):
    c = np.asarray(c, float)
    d = np.diff(c)
    e = np.empty(c.size + 1)
    e[1:-1] = c[:-1] + d / 2
    e[0] = c[0] - d[0] / 2
    e[-1] = c[-1] + d[-1] / 2
    return e


def region_pairs(P, bins, cap, rng, r_small=1.6, n_random=6_000_000):
    """Pairs of points of P (local indices) binned by distance, at most cap per bin.

    Small lags: all pairs within r_small (KD-tree); larger lags: uniformly
    random pairs, so every bin is an unbiased sample of the region's pairs.
    """
    n = len(P)
    tree = cKDTree(P)
    near = tree.query_pairs(r_small, output_type="ndarray")
    a = rng.integers(0, n, n_random)
    b = rng.integers(0, n, n_random)
    keep = a != b
    far = np.column_stack([a[keep], b[keep]])
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        src = near if hi <= r_small else far
        d = np.hypot(*(P[src[:, 0]] - P[src[:, 1]]).T)
        sel = np.where((d >= lo) & (d < hi))[0]
        if sel.size > cap:
            sel = rng.choice(sel, cap, replace=False)
        out.append((src[sel], d[sel]))
    return out


def semivariogram(Y, pairs):
    """0.5 mean over pairs of (Y[a] - Y[b])^2, per column of Y."""
    acc = np.zeros(Y.shape[1])
    step = max(1000, min(50_000, int(1e8 // max(Y.shape[1], 1))))
    for s in range(0, len(pairs), step):
        p = pairs[s:s + step]
        D = Y[p[:, 0]] - Y[p[:, 1]]
        acc += np.einsum("ij,ij->j", D, D, dtype=np.float64)
    return 0.5 * acc / max(len(pairs), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--final", default=None, help="final_point.json: rescale with its (mu_r, sigma_o)")
    ap.add_argument("--data", default=os.path.join(DATA, "era5_B"))
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--first_year", type=int, default=1979)
    ap.add_argument("--group", type=int, default=0, help="samples per group (default: number of data replicates)")
    ap.add_argument("--contrasts", default=None, help="replicates file of the fit (default: Helmert contrasts)")
    ap.add_argument("--detrend", action="store_true", help="maps: anomalies about a per-location linear trend")
    ap.add_argument("--cap", type=int, default=150_000, help="max pairs per distance bin")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--paper", action="store_true", help="figure sizes and fonts for a 7-inch text width")
    ap.add_argument("--zoom", action="store_true", help="limit the maps to the extent of the observations")
    ap.add_argument("--match", action="store_true",
                    help="maps: for every year take the sample with the largest pattern correlation and show the "
                         "four years with the closest samples (default: years at SD quantiles, first four samples)")
    ap.add_argument("--n_show", type=int, default=4, help="number of years (columns) in the maps figure")
    ap.add_argument("--no_ratio", action="store_true",
                    help="SD figure with two panels (data and model), without the map of their ratio")
    ap.add_argument("--only", default="maps,vario,sd",
                    help="comma-separated subset of maps,vario,sd to draw (the summary json needs vario)")
    ap.add_argument("--n_stats", type=int, default=0,
                    help="number of samples used for the semivariograms and the SD maps (default: all); "
                         "the remaining samples only enlarge the pool of --match")
    args = ap.parse_args()
    if args.paper:  # drawn at the printed width (5.65 in text width) with 7 pt fonts
        plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                             "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.5,
                             "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
                             "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                             "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.pad": 2,
                             "ytick.major.pad": 2, "axes.labelpad": 1.5, "axes.titlepad": 3,
                             "lines.linewidth": 1.0, "lines.markersize": 2.5, "pdf.fonttype": 42})
    SZ = dict(maps=(5.65, 2.35), vario=(5.65, 3.6), sd=(5.65, 1.75), lw=0.3, tfs=7) if args.paper else \
        dict(maps=(19, 7.6), vario=None, sd=(19, 4.6), lw=0.45, tfs=11)
    E.set_proj(E.DOMAIN_B["lam0"], E.DOMAIN_B["phi0"])
    x0, x1, y0, y1 = E.DOMAIN_B["rect"]
    rng = np.random.default_rng(args.seed)

    S = np.load(args.samples, allow_pickle=True)
    rows, reg, names = S["rows"], S["reg"], [str(v) for v in S["names"]]
    s_hat, mu = S["s"], S["mu"]
    R = len(names)
    sig = np.broadcast_to(np.atleast_1d(np.asarray(S["sigma_o"], float)), (R,)).copy()  # nugget SD per region
    sdn = S["sd"] if "sd" in S.files else np.ones(len(rows))  # normalization of the latent field
    U = S["u"].astype(np.float64)
    eps = np.random.default_rng(int(S["seed"]) + 7919).standard_normal(U.shape)
    if args.final:
        fp = json.load(open(args.final))
        mu = np.array([fp[f"mu_{n}"] for n in names])
        sig = np.array([np.sqrt(fp.get(f"sigma2_o_{n}", fp["sigma2_o"])) for n in names])
        assert np.allclose([fp[f"s_{n}"] for n in names], s_hat), "final point has a different theta_s"
    Ym = (U / (mu[reg] * sdn)[:, None] + sig[reg][:, None] * eps).astype(np.float32)  # model samples
    del U, eps
    n_all = Ym.shape[1]
    n_s = min(args.n_stats, n_all) if args.n_stats > 0 else n_all
    Ys = Ym[:, :n_s]  # the samples of the statistics

    ll = np.loadtxt(os.path.join(args.data, "obs_lonlat.txt"))
    XY = np.loadtxt(os.path.join(args.data, "obs_coords.txt"))[rows]
    Yraw = np.loadtxt(os.path.join(args.data, "obs_replicates.txt"))[rows]  # July means minus a scalar
    Z = np.loadtxt(args.contrasts or os.path.join(args.data, "obs_replicates_helmert.txt"))[rows].astype(np.float32)
    n_c = Z.shape[1]
    if not args.group:
        args.group = n_c
    if args.detrend:  # residuals of a per-location linear trend in the year
        t = np.arange(Yraw.shape[1]) - (Yraw.shape[1] - 1) / 2.0
        Xd = np.column_stack([np.ones_like(t), t])
        A = Yraw - (Yraw @ Xd) @ np.linalg.solve(Xd.T @ Xd, Xd.T)
    else:
        A = Yraw - Yraw.mean(axis=1, keepdims=True)  # anomalies: per-point July mean removed
    years = args.first_year + np.arange(A.shape[1])
    lon, lat = ll[rows, 0], ll[rows, 1]
    if args.zoom:  # the observations fill an inner rectangle of the domain
        x0, x1, y0, y1 = XY[:, 0].min() - 0.15, XY[:, 0].max() + 0.15, XY[:, 1].min() - 0.15, XY[:, 1].max() + 0.15
        if args.paper:  # figure heights for the aspect ratio of the observation rectangle
            asp = (y1 - y0) / (x1 - x0)
            SZ["maps"] = (SZ["maps"][0], 2 * (1.27 * 4 / args.n_show) * asp + 0.48)
            SZ["sd"] = (SZ["sd"][0], (2.45 if args.no_ratio else 1.55) * asp + 0.42)

    # 0.25 deg grid of the observations, drawn in the projected coordinates
    dl = 0.25
    gj = np.rint((lon - lon.min()) / dl).astype(int)
    gi = np.rint((lat - lat.min()) / dl).astype(int)
    lon_c = lon.min() + dl * np.arange(gj.max() + 1)
    lat_c = lat.min() + dl * np.arange(gi.max() + 1)
    XE, YE = E.proj.fwd(*np.meshgrid(edges(lon_c), edges(lat_c)))
    XC, YC = E.proj.fwd(*np.meshgrid(lon_c, lat_c))

    def grid(v):
        G = np.full((lat_c.size, lon_c.size), np.nan)
        G[gi, gj] = v
        return np.ma.masked_invalid(G)

    Greg = grid(reg.astype(float))

    def frame(ax, lw=None):
        lw = SZ["lw"] if lw is None else lw
        for k in range(R):
            ind = np.ma.masked_where(Greg.mask, (Greg.filled(-1) == k).astype(float))
            ax.contour(XC, YC, ind, levels=[0.5], colors="k", linewidths=lw)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # ------------------------------------------------------------------ maps
    only = set(args.only.split(","))
    match, pick = None, []
    if "maps" in only:
        sd_year = A.std(axis=0)
        order = np.argsort(sd_year)
        match = None
        if args.match:
            # pattern correlation (uncentred, over the observation points) of every year with every sample
            An = (A / np.linalg.norm(A, axis=0)).astype(np.float32)
            C = np.empty((A.shape[1], n_all), dtype=np.float32)
            for j0 in range(0, n_all, 1000):
                blk = Ym[:, j0:j0 + 1000]
                C[:, j0:j0 + 1000] = An.T @ (blk / np.linalg.norm(blk, axis=0))
            best_j, best_c = C.argmax(axis=1), C.max(axis=1)
            pick, shown = [], []
            for k in np.argsort(-best_c):  # the four years with the closest samples (distinct samples)
                if int(best_j[k]) not in shown:
                    pick.append(int(k))
                    shown.append(int(best_j[k]))
                if len(pick) == args.n_show:
                    break
            o4 = np.argsort(pick)  # chronological order
            pick, shown = [pick[i] for i in o4], [shown[i] for i in o4]
            match = dict(pool=int(n_all), years=[int(years[k]) for k in pick], samples=shown,
                         corr=[float(best_c[k]) for k in pick],
                         best_corr_by_year={int(years[k]): float(best_c[k]) for k in range(A.shape[1])},
                         best_corr_quantiles_0_25_50_75_100=list(map(float, np.percentile(best_c, [0, 25, 50, 75, 100]))),
                         corr_sd_year_vs_sample=float(C.std()))
            print(f"closest of {n_all} samples: " + ", ".join(
                f"{years[k]} sample {j} corr {best_c[k]:.3f}" for k, j in zip(pick, shown)) +
                f" | best correlation over the {A.shape[1]} years: median {np.median(best_c):.3f}, "
                f"min {best_c.min():.3f}, max {best_c.max():.3f}", flush=True)
            del C
        else:
            qs = np.linspace(0.2, 0.8, args.n_show)
            pick = [int(order[int(round(q * (len(order) - 1)))]) for q in qs]
            shown = list(range(args.n_show))
        vmax = float(np.percentile(np.abs(np.concatenate([A[:, pick].ravel(), Ym[:, shown].ravel()])), 99.5))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
        fig, axs = plt.subplots(2, args.n_show, figsize=SZ["maps"], constrained_layout=True)
        for c, k in enumerate(pick):
            pcm = axs[0, c].pcolormesh(XE, YE, grid(A[:, k]), cmap="RdBu_r", norm=norm, shading="flat", rasterized=True)
            frame(axs[0, c])
            axs[0, c].set_title(f"July {years[k]}, SD {sd_year[k]:.2f}" if args.paper else
                                f"ERA5: July {years[k]} (SD {sd_year[k]:.2f}$^\\circ$C)", fontsize=SZ["tfs"])
            y = Ym[:, shown[c]]
            axs[1, c].pcolormesh(XE, YE, grid(y), cmap="RdBu_r", norm=norm, shading="flat", rasterized=True)
            frame(axs[1, c])
            if match is not None:
                axs[1, c].set_title(f"SD {y.std():.2f}, corr. {match['corr'][c]:.2f}" if args.paper else
                                    f"closest sample (SD {y.std():.2f}$^\\circ$C, correlation {match['corr'][c]:.2f})",
                                    fontsize=SZ["tfs"])
            else:
                axs[1, c].set_title(f"sample {c + 1}, SD {y.std():.2f}" if args.paper else
                                    f"model sample {c + 1} (SD {y.std():.2f}$^\\circ$C)", fontsize=SZ["tfs"])
        cb = fig.colorbar(pcm, ax=axs, fraction=0.025, pad=0.01)
        cb.set_label(r"anomaly ($^\circ$C)" if args.paper else r"July skin-temperature anomaly ($^\circ$C)",
                     fontsize=SZ["tfs"])
        if args.paper:
            cb.ax.tick_params(labelsize=6.5, width=0.5, length=2.5, pad=2)
            cb.outline.set_linewidth(0.5)
        fig.savefig(args.out + "_maps.png", dpi=300 if args.paper else 170)
        fig.savefig(args.out + "_maps.pdf", dpi=300 if args.paper else 170)
        plt.close(fig)

    summary = dict(names=names, s=list(map(float, s_hat)), mu=list(map(float, mu)), sigma_o=list(map(float, sig)),
                   years_shown=[int(years[k]) for k in pick], n_samples=int(n_s), n_pool=int(n_all), match=match,
                   group=args.group, n_groups=int(n_s // args.group), regions={})
    # ------------------------------------------------------- semivariograms
    if "vario" in only:
        bins = np.geomspace(0.12, 12.0, 17)
        n_grp = n_s // args.group
        ncol = int(np.ceil(R / 2))
        fig, axs = plt.subplots(2, ncol, figsize=SZ["vario"] or (4.3 * ncol, 7.8), constrained_layout=True)
        for g in range(R):
            ax = axs.ravel()[g]
            loc = np.where(reg == g)[0]
            pb = region_pairs(XY[loc], bins, args.cap, rng)
            h, gd, gm_med, gm_lo, gm_hi, gm_all, npair = [], [], [], [], [], [], []
            for p, d in pb:
                if len(p) < 50:
                    continue
                p = loc[p]
                h.append(d.mean() * KM)
                gd.append(semivariogram(Z, p).mean())
                gs = semivariogram(Ys, p)
                grp = gs[:n_grp * args.group].reshape(n_grp, args.group).mean(axis=1)
                gm_med.append(np.median(grp))
                if n_grp >= 20:  # many groups: central 90% of the group semivariograms
                    q_lo, q_hi = np.percentile(grp, [5, 95])
                else:            # a few groups: their range
                    q_lo, q_hi = grp.min(), grp.max()
                gm_lo.append(q_lo)
                gm_hi.append(q_hi)
                gm_all.append(gs.mean())
                npair.append(len(p))
            h, gd, gm_med, gm_lo, gm_hi, gm_all = map(np.array, (h, gd, gm_med, gm_lo, gm_hi, gm_all))
            band = "90% range" if n_grp >= 20 else "range"
            ax.fill_between(h, gm_lo, gm_hi, color="C0", alpha=0.25, lw=0,
                            label=f"model, {band}" if args.paper else f"model: {band} of {n_grp} groups")
            ax.plot(h, gm_med, "-", color="C0", lw=1.6, label="model, median" if args.paper else "model: median")
            ax.plot(h, gd, "o-", color="k", ms=2.2 if args.paper else 3.5, lw=0.8 if args.paper else 1.0,
                    label="ERA5" if args.paper else f"ERA5 ({n_c} contrasts)")
            ax.axhline(sig[g] ** 2, color="0.5", ls=":", lw=1.0, label=r"nugget $\sigma_o^2$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{PRETTY.get(names[g], names[g])}" + ("" if args.paper else f"\n$\\hat s$ = {s_hat[g]:.3f}, "
                         f"$\\hat\\mu$ = {mu[g]:.3f}"), fontsize=SZ["tfs"] if args.paper else 10)
            if g % ncol == 0:
                ax.set_ylabel(r"semivariogram ($^\circ$C$^2$)")
            if g >= ncol:
                ax.set_xlabel("distance (km)")
            ax.grid(True, which="both", lw=0.3, alpha=0.5)
            inside = float(np.mean((gd >= gm_lo) & (gd <= gm_hi)))
            summary["regions"][names[g]] = dict(
                n_obs=int(loc.size), var_data=float(np.mean(Z[loc] ** 2)), var_model=float(np.mean(Ys[loc] ** 2)),
                h_km=list(map(float, h)), gamma_data=list(map(float, gd)), gamma_model=list(map(float, gm_all)),
                ratio_data_model_first3=list(map(float, gd[:3] / gm_all[:3])),
                fraction_of_bins_inside_model_range=inside, n_pairs=npair)
            print(f"{names[g]:>18s}: n={loc.size:5d} var data {summary['regions'][names[g]]['var_data']:.4f} "
                  f"model {summary['regions'][names[g]]['var_model']:.4f} | gamma ratio data/model (3 smallest lags) "
                  + " ".join(f"{v:.2f}" for v in gd[:3] / gm_all[:3]) + f" | bins inside model range {inside:.2f}",
                  flush=True)
        axs.ravel()[0].legend(fontsize=6 if args.paper else 7.5, loc="lower right" if args.paper else "upper left",
                              frameon=not args.paper, handlelength=1.6, labelspacing=0.3, borderaxespad=0.3)
        for ax in axs.ravel()[R:]:
            ax.axis("off")
        fig.savefig(args.out + "_vario.png", dpi=300 if args.paper else 170)
        fig.savefig(args.out + "_vario.pdf", dpi=300)
        plt.close(fig)

    # ---------------------------------------------------------- SD maps
    if "sd" in only:
        sd_d = np.sqrt(np.mean(Z.astype(np.float64) ** 2, axis=1))
        sd_m = np.sqrt(np.mean(Ys.astype(np.float64) ** 2, axis=1))
        fig, axs = plt.subplots(1, 2 if args.no_ratio else 3, figsize=SZ["sd"], constrained_layout=True)
        lo, hi = np.percentile(np.concatenate([sd_d, sd_m]), [1, 99.5])
        for ax, v, t in ((axs[0], sd_d, "ERA5: SD of the July anomalies"),
                         (axs[1], sd_m, f"model: SD of {n_s} samples")):
            if args.paper:
                t = t.replace("ERA5: SD of the July anomalies", "SD of the ERA5 anomalies").replace(
                    f"model: SD of {n_s} samples", "SD of the model samples")
            pcm = ax.pcolormesh(XE, YE, grid(v), cmap="magma_r", vmin=lo, vmax=hi, shading="flat", rasterized=True)
            frame(ax)
            ax.set_title(t, fontsize=SZ["tfs"])
        cb = fig.colorbar(pcm, ax=axs[:2], fraction=0.03 if args.no_ratio else 0.02, pad=0.01)
        cb.set_label(r"$^\circ$C")
        if args.paper:
            cb.ax.tick_params(labelsize=6.5, width=0.5, length=2.5, pad=2)
            cb.outline.set_linewidth(0.5)
    if "sd" in only and not args.no_ratio:
        pcm = axs[2].pcolormesh(XE, YE, grid(sd_m / sd_d), cmap="PuOr_r", norm=LogNorm(0.5, 2.0), shading="flat",
                                rasterized=True)
        frame(axs[2])
        axs[2].set_title("ratio model to ERA5", fontsize=SZ["tfs"])
        cb = fig.colorbar(pcm, ax=axs[2], fraction=0.035, pad=0.01)
        cb.ax.minorticks_off()
        cb.set_ticks([0.5, 0.71, 1.0, 1.41, 2.0])
        cb.set_ticklabels(["0.5", "0.71", "1", "1.41", "2"])
    if "sd" in only:
        fig.savefig(args.out + "_sd.png", dpi=300 if args.paper else 170)
        fig.savefig(args.out + "_sd.pdf", dpi=300 if args.paper else 170)
        plt.close(fig)
    sd_d = np.sqrt(np.mean(Z.astype(np.float64) ** 2, axis=1))
    sd_m = np.sqrt(np.mean(Ys.astype(np.float64) ** 2, axis=1))
    ratio = sd_m / sd_d
    summary["sd_ratio_quantiles_5_50_95"] = list(map(float, np.percentile(ratio, [5, 50, 95])))
    summary["sd_ratio_fraction_in_067_150"] = float(np.mean((ratio > 0.67) & (ratio < 1.5)))
    # by distance to the boundary of the domain, and within the regions
    rx0, rx1, ry0, ry1 = E.DOMAIN_B["rect"]
    dist = np.minimum.reduce([XY[:, 0] - rx0, rx1 - XY[:, 0], XY[:, 1] - ry0, ry1 - XY[:, 1]])
    summary["sd_ratio_by_distance"] = {
        f"{a:g}-{b:g}": float(np.median(ratio[(dist >= a) & (dist < b)]))
        for a, b in ((4, 5), (5, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 18)) if np.any((dist >= a) & (dist < b))}
    summary["sd_ratio_regions"] = {
        names[g]: float(np.sqrt(np.mean(Ys[reg == g].astype(np.float64) ** 2) /
                                np.mean(Z[reg == g].astype(np.float64) ** 2))) for g in range(R)}
    summary["sd_all"] = dict(model=float(np.sqrt(np.mean(Ys.astype(np.float64) ** 2))),
                             data=float(np.sqrt(np.mean(Z.astype(np.float64) ** 2))))
    print("SD ratio model/data by distance to the boundary: " + " ".join(
        f"[{k}) {v:.2f}" for k, v in summary["sd_ratio_by_distance"].items()), flush=True)
    print("SD ratio model/data within the regions: " + " ".join(
        f"{k} {v:.2f}" for k, v in summary["sd_ratio_regions"].items()), flush=True)
    if "vario" in only:
        with open(args.out + "_summary.json", "w") as f:
            json.dump(summary, f, indent=1)
    print("wrote", args.out + "_{" + ",".join(sorted(only)) + "}.{png,pdf}",
          "and " + args.out + "_summary.json" if "vario" in only else "(no summary: partial run)")


if __name__ == "__main__":
    main()
