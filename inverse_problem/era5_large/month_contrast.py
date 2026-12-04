#!/usr/bin/env python3
"""Which calendar month gives the clearest contrast between the seven regions?

For every month m = 1..12 the monthly means 1979-2022 (n_r = 44) of ERA5 skt
are extracted at the n_o = 38,901 domain-B observation points and, with the
fixed seven-region partition b7 (era5_domain.classify_b7), the following
diagnostics are computed:

  climatology C_m (mean over the years):
    R2      fraction of the spatial variance of C_m explained by the regions
            (1 - within-region / total sum of squares); R2 -> 1 means homo-
            geneous regions with distinct levels
    sd_in   within-region standard deviation of C_m (deg C), per region
  anomalies A = field - C_m (interannual variability, zero mean):
    sd_an   standard deviation per region (deg C)
    nu      local smoothness index 0.5 log2(gamma(2)/gamma(1)) per region
            (gamma(k): semivariogram at lag k grid steps, both directions,
            pairs inside the region)
  full fields (only the global scalar removed, as in Section 5.3):
    nu_f, g1_f  the same index and the lag-1 semivariogram per region

Writes month_contrast.json and month_contrast.png (12 monthly climatologies
with the region boundaries + the diagnostics against the month).
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

import era5_domain as E
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))

D = os.path.join(DATA, "era5_B")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SHORT = ["N low", "warm Atl", "high", "cool Atl", "S low", "Gulf/Car", "Lakes"]


def load_fields(lon_o, lat_o, years):
    import xarray as xr
    gi = np.rint((90.0 - lat_o) / 0.25).astype(int)
    gj = np.rint((lon_o % 360.0) / 0.25).astype(int)
    i0, i1, j0, j1 = gi.min(), gi.max(), gj.min(), gj.max()
    F = np.zeros((12, len(years), lon_o.size))
    for k, y in enumerate(years):
        f = os.path.join(E.RAW, f"e5.moda.an.sfc.128_235_skt.ll025sc.{y}010100_{y}120100.nc")
        with xr.open_dataset(f) as ds:
            v = ds["SKT"].isel(latitude=slice(i0, i1 + 1), longitude=slice(j0, j1 + 1)).values
            mon = ds["time"].values.astype("datetime64[M]").astype(int) % 12
        for t in range(v.shape[0]):
            F[mon[t], k] = v[t][gi - i0, gj - j0] - 273.15
    return F, gi, gj


def neighbour_pairs(gi, gj, reg, lag):
    key = {(a, b): n for n, (a, b) in enumerate(zip(gi, gj))}
    P, Q = [], []
    for n, (a, b) in enumerate(zip(gi, gj)):
        for (da, db) in ((0, lag), (lag, 0)):
            m = key.get((a + da, b + db))
            if m is not None and reg[m] == reg[n]:
                P.append(n)
                Q.append(m)
    return np.array(P), np.array(Q)


def semivariogram(F, P, Q, reg, R):
    d2 = 0.5 * np.mean((F[:, P] - F[:, Q]) ** 2, axis=0)
    rp = reg[P]
    return np.array([d2[rp == r].mean() if np.any(rp == r) else np.nan for r in range(R)])


def main():
    global SHORT
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    scheme = sys.argv[2] if len(sys.argv) > 2 else "b7"
    ll = np.loadtxt(os.path.join(D, "obs_lonlat.txt"))
    xy = np.loadtxt(os.path.join(D, "obs_coords.txt"))
    lon_o, lat_o = ll[:, 0], ll[:, 1]
    if scheme == "c8":
        lab = np.load(os.path.join(D, "regions", "regions_cluster.npz"))
        glon, glat, greg = lab["lon"], lab["lat"], lab["reg_4x4"]
        SHORT = ["cold land", "high plains", "mid-lat land", "subtrop land", "lakes/StL", "shelf", "subtrop sea",
                 "tropical"]
    else:
        glon, glat, greg = E.b7_grid()
    jj = np.rint((lon_o - glon[0]) / (glon[1] - glon[0])).astype(int)
    ii = np.rint((lat_o - glat[0]) / (glat[1] - glat[0])).astype(int)
    reg = greg[ii, jj]
    R = int(reg.max()) + 1
    years = list(range(1979, 2023))
    F, gi, gj = load_fields(lon_o, lat_o, years)
    P1, Q1 = neighbour_pairs(gi, gj, reg, 1)
    P2, Q2 = neighbour_pairs(gi, gj, reg, 2)
    out = dict(n_o=int(lon_o.size), n_r=len(years), years=[years[0], years[-1]],
               regions=SHORT, n_region=[int((reg == r).sum()) for r in range(R)], months={})
    for m in range(12):
        Fm = F[m]
        C = Fm.mean(axis=0)
        A = Fm - C
        tot = np.sum((C - C.mean()) ** 2)
        within = sum(np.sum((C[reg == r] - C[reg == r].mean()) ** 2) for r in range(R))
        g1a = semivariogram(A, P1, Q1, reg, R)
        g2a = semivariogram(A, P2, Q2, reg, R)
        Ff = Fm - Fm.mean()
        g1f = semivariogram(Ff, P1, Q1, reg, R)
        g2f = semivariogram(Ff, P2, Q2, reg, R)
        # R2 of each single year's field, averaged (what one replicate looks like)
        r2y = []
        for y in range(Fm.shape[0]):
            f = Fm[y]
            t = np.sum((f - f.mean()) ** 2)
            w = sum(np.sum((f[reg == r] - f[reg == r].mean()) ** 2) for r in range(R))
            r2y.append(1 - w / t)
        out["months"][MONTHS[m]] = dict(
            R2=float(1 - within / tot), R2_single_year=float(np.mean(r2y)),
            mean=[float(C[reg == r].mean()) for r in range(R)],
            sd_in=[float(C[reg == r].std()) for r in range(R)],
            sd_an=[float(A[:, reg == r].std()) for r in range(R)],
            nu=[float(0.5 * np.log2(g2a[r] / g1a[r])) for r in range(R)],
            g1_an=[float(v) for v in g1a],
            nu_f=[float(0.5 * np.log2(g2f[r] / g1f[r])) for r in range(R)],
            g1_f=[float(v) for v in g1f],
            land_minus_water=float(C[np.isin(reg, [0, 2, 4])].mean() - C[np.isin(reg, [1, 3, 5, 6])].mean()))
    with open(os.path.join(outdir, f"month_contrast_{scheme}.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out["months"].items():
        print(f"{k}: R2={v['R2']:.3f} (single year {v['R2_single_year']:.3f})  land-water={v['land_minus_water']:+.1f}C  "
              f"sd_in=" + ",".join(f"{a:.1f}" for a in v["sd_in"]) +
              "  sd_an=" + ",".join(f"{a:.2f}" for a in v["sd_an"]) +
              "  nu_an=" + ",".join(f"{a:.2f}" for a in v["nu"]))

    # ---------------------------------------------------------------- figure
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    # drop long triangles (outside the domain / across gaps)
    t = tri.triangles
    e = np.max(np.stack([np.hypot(*(xy[t[:, a]] - xy[t[:, b]]).T) for a, b in ((0, 1), (1, 2), (2, 0))]), axis=0)
    tri.set_mask(e > 0.6)
    fig = plt.figure(figsize=(16, 13.5))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.9], hspace=0.22, wspace=0.06)
    for m in range(12):
        ax = fig.add_subplot(gs[m // 4, m % 4])
        C = F[m].mean(axis=0)
        lo, hi = np.percentile(C, [1, 99])
        tc = ax.tripcolor(tri, C, cmap="RdYlBu_r", vmin=lo, vmax=hi, shading="gouraud", rasterized=True)
        for r in range(R):
            ax.tricontour(tri, (reg == r).astype(float), levels=[0.5], colors="k", linewidths=0.45)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        v = out["months"][MONTHS[m]]
        ax.set_title(f"{MONTHS[m]} mean 1979-2022   R$^2$={v['R2']:.2f}", fontsize=10)
        cb = fig.colorbar(tc, ax=ax, fraction=0.035, pad=0.01)
        cb.ax.tick_params(labelsize=7)
    mm = np.arange(1, 13)
    ax = fig.add_subplot(gs[3, 0])
    ax.plot(mm, [out["months"][k]["R2"] for k in MONTHS], "ko-", label="climatology")
    ax.plot(mm, [out["months"][k]["R2_single_year"] for k in MONTHS], "o--", color="0.5", label="single year")
    ax.set_xticks(mm, [k[0] for k in MONTHS])
    ax.set_title("variance explained by the 7 regions", fontsize=10)
    ax.legend(fontsize=8)
    cols = plt.cm.tab10(np.arange(R))
    for idx, (key, title) in enumerate((("sd_in", "within-region SD of the mean (C)"),
                                       ("sd_an", "interannual SD per region (C)"),
                                       ("nu", "smoothness index of anomalies"))):
        ax = fig.add_subplot(gs[3, idx + 1])
        for r in range(R):
            ax.plot(mm, [out["months"][k][key][r] for k in MONTHS], "o-", ms=3, color=cols[r], label=SHORT[r])
        ax.set_xticks(mm, [k[0] for k in MONTHS])
        ax.set_title(title, fontsize=10)
        if idx == 2:
            ax.legend(fontsize=6.5, ncol=2)
    fig.savefig(os.path.join(outdir, f"month_contrast_{scheme}.png"), dpi=130, bbox_inches="tight")
    print("wrote", os.path.join(outdir, f"month_contrast_{scheme}.png"))


if __name__ == "__main__":
    main()
