#!/usr/bin/env python3
"""ERA5 skin temperature over the large land--water domain (analogue of Fig. 10).

(a) a single July snapshot, 15 July 2023, 18 UTC (early afternoon in the
    eastern US), where the land is much warmer than the ocean;
(b) the July 2023 monthly mean (mean of the 744 hourly analyses);
(c) the four regions of the model: lowland land (< 1000 m), warm water,
    highland land (>= 1000 m, ERA5 orography) and cold water (1979-2024 July
    mean skin temperature < 12 C: Hudson/James Bay, Labrador Sea), whose
    boundaries are also drawn on (a) and (b).

Both panels are drawn in the model coordinates (Lambert conformal conic
projection in degree units, see era5_domain.py) over the interior rectangle,
with the ERA5 coastline (land--sea mask = 0.5) and a 10-degree graticule.
"""
import argparse
import os

import numpy as np
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

import era5_domain as E
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))


def edges(c):
    c = np.asarray(c, float)
    d = np.diff(c)
    e = np.empty(c.size + 1)
    e[1:-1] = c[:-1] + d / 2
    e[0] = c[0] - d[0] / 2
    e[-1] = c[-1] + d[-1] / 2
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rect", type=float, nargs=4, default=list(E.DOMAIN_B["rect"]))
    p.add_argument("--proj", type=float, nargs=2, default=[E.DOMAIN_B["lam0"], E.DOMAIN_B["phi0"]])
    p.add_argument("--out", required=True)
    p.add_argument("--highland", type=float, default=1000.0)
    p.add_argument("--cold_sst", type=float, default=0.0, help="cold-water region threshold (C); 0 = none")
    p.add_argument("--scheme", default="b7", help="'b7' (seven regions) or '' (land/water/highland[/cold])")
    p.add_argument("--clim_file", default=os.path.join(DATA, "era5_large/smoothness_map.npz"))
    p.add_argument("--labels", default=os.path.join(DATA, "era5_B/regions/regions_cluster.npz"),
                   help="label grid of the data-driven scheme c8 (regions_cluster.py)")
    p.add_argument("--labels_key", default="reg_4x4")
    p.add_argument("--paper", action="store_true",
                   help="paper layout at the printed width: (a), (b) on top, (c) with the legend beside it below")
    p.add_argument("--paper_width", type=float, default=5.65, help="printed width of the paper figure (inches)")
    p.add_argument("--inner_margin", type=float, default=0.0,
                   help="draw the rectangle of the points at least this far from the boundary (observations used)")
    args = p.parse_args()
    FS = 0.667 if args.paper else 1.0  # font scale (titles 8 pt in the paper figure)
    LW = 0.6 if args.paper else 1.0    # line-width scale
    if args.paper:
        plt.rcParams.update({"xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.5,
                             "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
                             "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
                             "axes.labelpad": 1.5, "pdf.fonttype": 42})
    # geometry of the paper figure (inches): two columns, each with a left band (tick and axis labels), the
    # panel, a gap, a colour bar and its labels
    PW_FIG = args.paper_width
    P_LEFT, P_GAP, P_CBW, P_CBR = 0.38, 0.05, 0.07, 0.40
    P_PANEL_W = PW_FIG / 2 - (P_LEFT + P_GAP + P_CBW + P_CBR)
    E.set_proj(*args.proj)
    x0, x1, y0, y1 = args.rect
    lon, lat, lsm = E.load_lsm()
    # index box covering the rectangle with a margin
    ii, jj, LON, LAT, px, py, inside = E.interior_points((x0 - 1, x1 + 1, y0 - 1, y1 + 1), lon, lat)
    lon_w = np.where(lon > 180, lon - 360, lon)
    f = os.path.join(E.RAW, "e5.oper.an.sfc.128_235_skt.ll025sc.2023070100_2023073123.nc")
    ds = xr.open_dataset(f)
    v = ds["SKT"].isel(latitude=slice(int(ii[0]), int(ii[-1]) + 1),
                       longitude=slice(int(jj[0]), int(jj[-1]) + 1))
    t = ds["time"].values
    k = int(np.where(t == np.datetime64("2023-07-15T18:00"))[0][0])
    snap = v.isel(time=k).values.astype(float) - 273.15
    jmean = v.values.astype(float).mean(axis=0) - 273.15
    ds.close()

    # cell corners in the projection
    LOE, LAE = np.meshgrid(edges(lon_w[jj]), edges(lat[ii]))
    XE, YE = E.proj.fwd(LOE, LAE)
    XC, YC = E.proj.fwd(*np.meshgrid(lon_w[jj], lat[ii]))
    L = lsm[np.ix_(ii, jj)]
    outside = (XC < x0) | (XC > x1) | (YC < y0) | (YC > y1)
    # region classes on the ERA5 grid
    elev = E.load_elevation()[np.ix_(ii, jj)]
    sm = np.load(args.clim_file)
    li = np.array([int(np.argmin(np.abs(sm["lat"] - a))) for a in lat[ii]])
    lj = np.array([int(np.argmin(np.abs(sm["lon"] - o))) for o in lon_w[jj]])
    clim = sm["clim"][np.ix_(li, lj)]
    land = L >= 0.5
    high = land & (elev >= args.highland)
    cold = (~land) & (clim < args.cold_sst) if args.cold_sst > 0 else np.zeros_like(land)
    region = np.where(land, np.where(high, 2, 0), np.where(cold, 3, 1))
    nreg = 4
    if args.scheme == "b7":
        glon, glat, greg = E.b7_grid(clim_file=args.clim_file)
        gi = np.array([int(np.argmin(np.abs(glat - a))) for a in lat[ii]])
        gj = np.array([int(np.argmin(np.abs(glon - o))) for o in lon_w[jj]])
        region = greg[np.ix_(gi, gj)]
        nreg = 7
    if args.scheme in ("c8", "geo9"):
        lab = np.load(args.labels)
        glon, glat, greg = lab["lon"], lab["lat"], lab[args.labels_key]
        gi = np.array([int(np.argmin(np.abs(glat - a))) for a in lat[ii]])
        gj = np.array([int(np.argmin(np.abs(glon - o))) for o in lon_w[jj]])
        region = greg[np.ix_(gi, gj)]
        nreg = int(region.max()) + 1
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rcol = ["#7fae5a", "#4c8fd6", "#9a6a3a", "#1f3f7a"]
    if args.scheme == "b7":
        rcol = ["#9cc56e", "#5aa0e0", "#9a6a3a", "#1f3f7a", "#d8a03a", "#2bb3a8", "#7b4fa0"]
    if args.scheme == "c8":
        rcol = ["#f3dc8a", "#c98b3c", "#e8a33d", "#a8471c", "#cfe3f3", "#8fbbe0", "#3f86c6", "#1a4f8c"]
    if args.scheme == "geo9":
        rcol = ["#8c5a2b", "#f3dc8a", "#e8a33d", "#c4501d", "#cfe3f3", "#9cc9e8", "#2bb3a8", "#4f7fc0", "#1a4f8c"]
    rlabel = ["LOWLAND", "WATER", "HIGHLAND", "COLD WATER"]
    if args.scheme == "c8":
        rlabel = ["COLD LAND", "HIGH PLAINS", "MID-LATITUDE LAND", "SUBTROPICAL LAND", "LAKES & ST. LAWRENCE",
                  "SHELF WATER", "SUBTROPICAL SEA", "TROPICAL SEA"]
    if args.scheme == "geo9":
        rlabel = ["MOUNTAINS", "COLD LOWLANDS", "TEMPERATE LOWLANDS", "WARM LOWLANDS", "GREAT LAKES", "SHELF",
                  "GULF & CARIBBEAN", "N. ATLANTIC", "S. ATLANTIC"]
    if args.scheme == "b7":
        rlabel = ["N. LOWLAND", "WARM ATLANTIC", "HIGHLAND", "COOL ATLANTIC", "S. LOWLAND", "GULF & CARIB.",
                  "GREAT LAKES"]
    rname = ["lowland land (<%d m)" % args.highland, "warm water", "highland land (≥%d m)" % args.highland,
             "cold water (July SST <%g°C)" % args.cold_sst]

    if args.paper:  # numbered tags on the map, names in the legend
        rlabel = [str(k + 1) for k in range(len(rlabel))]

    def outlines(ax, lw=0.55 * LW):
        if args.scheme in ("b7", "c8", "geo9"):
            # every region boundary: contours of each region indicator
            for k in range(nreg):
                ind = np.ma.masked_where(outside, (region == k).astype(float))
                if (region[~outside] == k).any():
                    ax.contour(XC, YC, ind, levels=[0.5], colors="k", linewidths=lw)
            return
        # boundaries of every region: land/water, lowland/highland, warm/cold water
        ax.contour(XC, YC, np.ma.masked_where(outside, L), levels=[0.5], colors="k", linewidths=lw)
        if high.any():
            ax.contour(XC, YC, np.ma.masked_where(outside, high.astype(float)), levels=[0.5], colors="#3d2208",
                       linewidths=lw * 1.6, linestyles="-")
        if (cold & ~outside).any():
            ax.contour(XC, YC, np.ma.masked_where(outside, cold.astype(float)), levels=[0.5], colors="#08306b",
                       linewidths=lw * 1.6, linestyles="-")

    def inner_box(ax):
        if args.inner_margin > 0:
            m = args.inner_margin
            ax.plot([x0 + m, x1 - m, x1 - m, x0 + m, x0 + m], [y0 + m, y0 + m, y1 - m, y1 - m, y0 + m], color="k",
                    ls=(0, (4, 2)), lw=0.9 if args.paper else 1.6, zorder=6)

    def labels(ax, fs=7.0 if args.paper else 9.0):
        # one label per region at the point of its largest part farthest from the
        # region boundary, moved to the next-best point if it would collide
        from scipy.ndimage import distance_transform_edt, label as cc_label
        placed = []
        order = np.argsort([-((region == k) & ~outside).sum() for k in range(nreg)])
        for k in order:
            mk = (region == k) & ~outside
            if mk.sum() < 20:
                continue
            lab, n = cc_label(mk)
            sizes = np.bincount(lab.ravel())[1:]
            dist = distance_transform_edt(lab == np.argmax(sizes) + 1)
            flat = np.argsort(dist.ravel())[::-1]
            # label box (half sizes, data units): data units per point of the
            # panel (about 5.6 in wide, 1.95 in for --paper), bold characters
            # ~0.55 em wide
            upp = (x1 - x0) / ((P_PANEL_W if args.paper else 5.6) * 72.0)
            hw, hh = 0.275 * len(rlabel[k]) * fs * upp + 0.6, 0.65 * fs * upp + 0.1
            for idx in flat[:20000]:
                a_, b_ = np.unravel_index(idx, dist.shape)
                xq, yq = XC[a_, b_], YC[a_, b_]
                inside_frame = (x0 + hw < xq < x1 - hw) and (y0 + hh < yq < y1 - hh)
                if inside_frame and all(abs(xq - px) > hw + pw or abs(yq - py) > hh + ph for px, py, pw, ph in placed):
                    break
            placed.append((xq, yq, hw, hh))
            ax.text(xq, yq, rlabel[k], ha="center", va="center", fontsize=fs, fontweight="bold",
                    color="white" if rcol[k] in ("#1f3f7a", "#7b4fa0", "#5aa0e0", "#2bb3a8", "#4c8fd6", "#a8471c",
                                                 "#3f86c6", "#1a4f8c", "#8c5a2b", "#c4501d", "#4f7fc0") else "black",
                    bbox=dict(boxstyle="round,pad=0.2", fc=rcol[k], ec="k", lw=0.6 * LW, alpha=0.9))

    caxes = [None, None]
    if args.paper:
        P_PANEL_H = P_PANEL_W * (y1 - y0) / (x1 - x0)
        P_TOP, P_MID, P_BOT = 0.19, 0.37, 0.30  # title band, band between the rows, bottom band (inches)
        PH_FIG = P_TOP + 2 * P_PANEL_H + P_MID + P_BOT
        fig = plt.figure(figsize=(PW_FIG, PH_FIG))

        def place(col, row, x_in, w_in):  # row 0 = top
            return fig.add_axes([(col * PW_FIG / 2 + x_in) / PW_FIG,
                                 (P_BOT + (1 - row) * (P_PANEL_H + P_MID)) / PH_FIG, w_in / PW_FIG,
                                 P_PANEL_H / PH_FIG])

        P_SHIFT = 0.55  # panel (c) and its legend are centred as a group in the lower row
        axes = [place(0, 0, P_LEFT, P_PANEL_W), place(1, 0, P_LEFT, P_PANEL_W),
                place(0, 1, P_SHIFT + P_LEFT, P_PANEL_W)]
        caxes = [place(c, 0, P_LEFT + P_PANEL_W + P_GAP, P_CBW) for c in (0, 1)]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), constrained_layout=True)
    for ax, cax, fld, title in zip(axes[:2], caxes, (snap, jmean),
                                   ("(a) 15 July 2023, 18 UTC snapshot", "(b) July 2023 monthly average")):
        data = np.ma.masked_where(outside, fld)
        lo, hi = np.percentile(fld[~outside], [0.5, 99.5])
        pcm = ax.pcolormesh(XE, YE, data, cmap=cm.RdYlBu_r, vmin=lo, vmax=hi, shading="flat", rasterized=True)
        outlines(ax)
        # graticule
        for la in range(20, 61, 10):
            gl = np.linspace(-140, -20, 400)
            gx, gy = E.proj.fwd(gl, np.full_like(gl, la))
            ax.plot(gx, gy, color="0.35", lw=0.4 * LW, ls=(0, (3, 3)))
            # label where the parallel crosses the left edge x = x0
            s_ = np.where(np.diff(np.sign(gx - x0)) != 0)[0]
            for q in s_:
                yq = gy[q] + (x0 - gx[q]) * (gy[q + 1] - gy[q]) / (gx[q + 1] - gx[q])
                if y0 + 1.0 < yq < y1 - 1.0:
                    ax.text(x0 + 0.3, yq + 0.2, f"{la}°N", fontsize=5.5 if args.paper else 7, color="0.2",
                            va="bottom")
        for lo_ in range(-120, -29, 10):
            gl = np.linspace(10, 70, 300)
            gx, gy = E.proj.fwd(np.full_like(gl, lo_), gl)
            ax.plot(gx, gy, color="0.35", lw=0.4 * LW, ls=(0, (3, 3)))
            # label where the meridian crosses the bottom edge y = y0
            s_ = np.where(np.diff(np.sign(gy - y0)) != 0)[0]
            for q in s_:
                xq = gx[q] + (y0 - gy[q]) * (gx[q + 1] - gx[q]) / (gy[q + 1] - gy[q])
                if x0 + 1.5 < xq < x1 - 1.5:
                    ax.text(xq, y0 + 0.3, f"{-lo_}°W", fontsize=5.5 if args.paper else 7, color="0.2",
                            ha="center")
        inner_box(ax)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12 * FS)
        if not args.paper:
            ax.set_xlabel(r"$x$ (degrees)", fontsize=10 * FS)
        ax.set_ylabel(r"$y$ (degrees)", fontsize=10 * FS)
        if cax is not None:
            cb = fig.colorbar(pcm, cax=cax)
            cb.ax.tick_params(labelsize=6.5, width=0.5, length=2.5, pad=2)
            cb.outline.set_linewidth(0.5)
        else:
            cb = fig.colorbar(pcm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(r"skin temperature ($^\circ$C)", fontsize=10 * FS)
    # (c) regions
    ax = axes[2]
    ax.pcolormesh(XE, YE, np.ma.masked_where(outside, region), cmap=ListedColormap(rcol), vmin=-0.5, vmax=nreg - 0.5,
                  shading="flat", rasterized=True)
    outlines(ax, lw=0.6 * LW)
    inner_box(ax)
    labels(ax)
    counts = [int(((region == k) & ~outside).sum()) for k in range(nreg)]
    if args.scheme == "b7":
        rname = ["northern lowland (July <26\u00b0C)", "warm Atlantic (SST \u226524\u00b0C)",
                 "highland (\u22651000 m)", "cool Atlantic (SST <24\u00b0C)", "southern lowland (July \u226526\u00b0C)",
                 "Gulf of Mexico & Caribbean", "Great Lakes"]
    elif args.scheme == "c8":
        rname = ["cold continental land", "western high plains", "mid-latitude land", "subtropical land",
                 "Great Lakes & Gulf of St. Lawrence", "shelf and coastal water", "subtropical Atlantic & Gulf",
                 "tropical sea"]
    elif args.scheme == "geo9":
        rname = ["mountains & plateaus (\u22651000 m)", "cold lowlands (annual mean <6\u00b0C)",
                 "temperate lowlands (6-18\u00b0C)", "warm lowlands (\u226518\u00b0C)", "Great Lakes",
                 "continental shelf (<200 m)", "Gulf of Mexico & Caribbean (deep)",
                 "northern open Atlantic (SST <20\u00b0C)", "southern open Atlantic (SST \u226520\u00b0C)"]
    elif counts[3] == 0:
        rname[1] = "water"
    if args.paper:
        # names as in the table of estimates; the legend stands beside panel (c), without the counts
        if args.scheme == "c8":
            rname = ["Cold continental land", "Western high plains", "Mid-latitude land", "Subtropical land",
                     "Great Lakes & St. Lawrence", "Shelf and coastal water", "Subtropical Atlantic & Gulf",
                     "Tropical sea"]
        fig.legend(handles=[Patch(facecolor=rcol[k], edgecolor="k", linewidth=0.4, label=f"{k + 1}  {rname[k]}")
                            for k in range(nreg) if counts[k] > 0],
                   loc="center left", bbox_to_anchor=((P_SHIFT + P_LEFT + P_PANEL_W + 0.22) / PW_FIG,
                                                      (P_BOT + P_PANEL_H / 2) / PH_FIG),
                   ncol=1, fontsize=8, frameon=False, handlelength=1.5, handleheight=0.9, labelspacing=0.42,
                   borderaxespad=0.0, title="Regions", title_fontsize=8, alignment="left")
    else:
        ax.legend(handles=[Patch(color=rcol[k], label=f"{rname[k]}: {counts[k]}") for k in range(nreg) if counts[k] > 0],
                  loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8, framealpha=0.95,
                  title="region: number of ERA5 grid points (observations)", title_fontsize=8)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_title("(c) regions" if args.paper else "(c) regions with their own $(s, \\kappa, \\mu, \\sigma_o)$",
                 fontsize=12 * FS)
    ax.set_xlabel(r"$x$ (degrees)", fontsize=10 * FS)
    ax.set_ylabel(r"$y$ (degrees)", fontsize=10 * FS)
    hs = ([Line2D([], [], color="k", lw=1, label="region boundaries")] if args.scheme in ("b7", "c8", "geo9") else
          [Line2D([], [], color="k", lw=1, label="coastline (land/water)"),
           Line2D([], [], color="#3d2208", lw=1.6, label="lowland/highland")])
    if (cold & ~outside).any():
        hs.append(Line2D([], [], color="#08306b", lw=1.6, label="warm/cold water"))
    if not args.paper:
        axes[0].legend(handles=hs, loc="lower right", fontsize=7.5, framealpha=0.85)
    fig.savefig(args.out, dpi=300 if args.paper else 220, bbox_inches="tight", pad_inches=0.02)
    land = (L >= 0.5) & ~outside
    sea = (L < 0.5) & ~outside
    print(f"wrote {args.out}")
    print(f"snapshot: land mean {snap[land].mean():.1f} C, water mean {snap[sea].mean():.1f} C, "
          f"range [{snap[~outside].min():.1f}, {snap[~outside].max():.1f}]")
    print(f"July mean: land mean {jmean[land].mean():.1f} C, water mean {jmean[sea].mean():.1f} C, "
          f"range [{jmean[~outside].min():.1f}, {jmean[~outside].max():.1f}]")


if __name__ == "__main__":
    main()
