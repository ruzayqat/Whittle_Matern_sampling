#!/usr/bin/env python3
"""Figures of the re-run sampling experiments (Sections 5.2.2 and 5.2.3), in the
layout of the original figures: (1) ensemble mean and first sample, (2) s(x)
with two cuts, mean +- one standard deviation and all samples along the cuts.
The figures are drawn at their printed size (text width 5.65 in) with 7-8 pt
fonts, so that they are included in the paper without rescaling.

Input: a directory written by sampling_setup.py (obs_coords.txt, points_meta.json,
params.json) with the sampling run in <dir>/run/samples.npz (tlr_mle_driver.py
sample; the fields are the samples u, since mu = 1 and there is no noise).
Points outside the interior domain, where u = 0, are not located by the
server and are set to 0.
Usage: make_sampling_figures.py concentric|ma --dir DIR --out PREFIX
       make_sampling_figures.py square --dir RUN --out PREFIX   (RUN/output_results: VTU files of
       MPISquareTest.GenerateSamples, see cluster_jobs/sample_square.sh)
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

TEXT_W = 5.65  # text width of the paper (inches)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 1.5, "axes.titlepad": 3,
                     "pdf.fonttype": 42})


def load(d):
    meta = json.load(open(os.path.join(d, "points_meta.json")))
    par = json.load(open(os.path.join(d, "params.json")))
    pts = np.loadtxt(os.path.join(d, "obs_coords.txt"))
    S = np.load(os.path.join(d, "run", "samples.npz"), allow_pickle=True)
    F = np.zeros((len(pts), S["y"].shape[1]))
    F[S["rows"]] = S["y"]
    located = np.zeros(len(pts), bool)
    located[S["rows"]] = True
    return meta, par, pts, F, located


def read_vtk(path):
    with open(path) as f:
        lines = f.read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("POINTS"))
    n = int(lines[i].split()[1])
    p = np.array([list(map(float, lines[i + 1 + k].split()[:2])) for k in range(n)])
    j = next(k for k, l in enumerate(lines) if l.startswith("CELLS"))
    m = int(lines[j].split()[1])
    tri = np.array([list(map(int, lines[j + 1 + k].split()[1:4])) for k in range(m)])
    c = next(k for k, l in enumerate(lines) if l.startswith("SCALARS"))
    mat = np.array([int(lines[c + 2 + k]) for k in range(m)])
    return p, tri, mat


def mean_sample_figure(out, gx, gy, mean, s0, n, xlabel, ylabel, lims=None, decorate=None, nxt=None,
                       width=0.8 * TEXT_W):
    """Ensemble mean (left) and first sample (right), each with its colour bar, at the printed width."""
    left, gap, cbw, right, top, bot = 0.40, 0.04, 0.06, 0.50, 0.17, 0.29
    x0, x1, y0, y1 = lims if lims else (gx[0], gx[-1], gy[0], gy[-1])
    pw = width / 2 - (left + gap + cbw + right)
    ph = pw * (y1 - y0) / (x1 - x0)
    height = top + ph + bot
    fig = plt.figure(figsize=(width, height))
    for col, (Z, title) in enumerate(((mean, f"Ensemble mean ($n={n}$)"), (s0, "Sample 1"))):
        xl = col * width / 2 + left
        ax = fig.add_axes([xl / width, bot / height, pw / width, ph / height])
        cax = fig.add_axes([(xl + pw + gap) / width, bot / height, cbw / width, ph / height])
        v = float(np.nanmax(np.abs(Z)))
        pcm = ax.pcolormesh(gx, gy, Z, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -v, v), shading="nearest",
                            rasterized=True)
        if decorate:
            decorate(ax)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        if nxt:
            ax.xaxis.set_major_locator(MaxNLocator(nxt))
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        cb = fig.colorbar(pcm, cax=cax)
        cb.ax.tick_params(labelsize=7, width=0.5, length=2.5, pad=2)
        cb.locator = MaxNLocator(5)
        cb.update_ticks()
        cb.outline.set_linewidth(0.5)
        cb.set_label(r"$u$")
    fig.savefig(out + "_mean_sample.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + "_mean_sample.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def profile_panels(fig, gs, row, last, t, V, label, xlabel, shade):
    """Row of two panels for one cut: mean +- one standard deviation, and all samples."""
    axm, axs = fig.add_subplot(gs[row, 1]), fig.add_subplot(gs[row, 2])
    m, sd = V.mean(axis=1), V.std(axis=1)
    for a in (axm, axs):
        for lo, hi, col in shade:
            a.axvspan(lo, hi, color=col, alpha=0.6, lw=0)
        a.grid(True, lw=0.25, alpha=0.6)
        a.set_xlim(t[0], t[-1])
        a.xaxis.set_major_locator(MaxNLocator(5))
        if last:
            a.set_xlabel(xlabel)
        else:
            a.tick_params(labelbottom=False)
    axm.fill_between(t, m - sd, m + sd, color="0.55", alpha=0.5, lw=0)
    axm.plot(t, m, "k-", lw=0.9)
    axm.set_title(f"{label}, mean $\\pm$ one SD")
    axm.set_ylabel(r"$u$")
    axs.plot(t, V, color="0.3", lw=0.15, alpha=0.6, rasterized=True)
    axs.set_title(f"{label}, {V.shape[1]} samples")


def profiles_figure(out, draw_map, legend, rows, xlabel, height=2.95):
    """s(x) with the cuts (left) and, for each cut, the profile panels (right), at the text width."""
    fig = plt.figure(figsize=(TEXT_W, height), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.02, hspace=0.02)
    gs = fig.add_gridspec(len(rows), 3, width_ratios=[0.95, 1.25, 1.25])
    ax0 = fig.add_subplot(gs[:, 0])
    draw_map(ax0)
    ax0.set_aspect("equal")
    ax0.set_title(r"$s(x)$")
    ax0.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, frameon=False,
               handlelength=1.4, handleheight=0.9, borderaxespad=0.0)
    for row, (t, V, label, shade) in enumerate(rows):
        profile_panels(fig, gs, row, row == len(rows) - 1, t, V, label, xlabel, shade)
    fig.savefig(out + "_profiles.pdf", dpi=400, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + "_profiles.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def spans(t, cls):
    """Contiguous intervals of the class labels along a cut."""
    out, k0 = [], 0
    for k in range(1, len(t) + 1):
        if k == len(t) or cls[k] != cls[k0]:
            out.append((t[k0], t[k - 1], cls[k0]))
            k0 = k
    return out


def concentric(d, out):
    meta, par, pts, F, located = load(d)
    gx, gy = np.array(meta["gx"]), np.array(meta["gy"])
    ny, nx = meta["grid"]
    G = F[: nx * ny].reshape(ny, nx, -1)
    X, Y = np.meshgrid(gx, gy)
    R = np.hypot(X, Y)
    mask = R > 3.0
    mean = np.ma.masked_where(mask, G.mean(axis=2))
    s0 = np.ma.masked_where(mask, G[:, :, 0])
    th = np.linspace(0, 2 * np.pi, 400)

    def circles(ax, lw=0.7):
        for r, ls in ((1, "--"), (2, "--"), (3, ":")):
            ax.plot(r * np.cos(th), r * np.sin(th), "k", ls=ls, lw=lw)

    mean_sample_figure(out, gx, gy, mean, s0, G.shape[2], r"$x$", r"$y$", lims=(-3.15, 3.15, -3.15, 3.15),
                       decorate=circles)

    def cls_r(r):
        return np.where(r < 1, 0, np.where(r < 2, 1, 2))

    cols = {0: "#f6d5d5", 1: "#d7e3f1", 2: "#ececec"}
    mapc = ["#e07b6a", "#9db4f0", "#dfe6fa"]

    def draw_map(ax0):
        klass = np.ma.masked_where(R > 3, cls_r(R).astype(float))  # 0 inner, 1 annulus, 2 buffer
        ax0.pcolormesh(gx, gy, klass, shading="nearest", cmap=ListedColormap(mapc), vmin=-0.5, vmax=2.5,
                       rasterized=True)
        circles(ax0, lw=0.5)
        ax0.axhline(0, color="k", lw=1.2)
        ax0.axvline(0, color="k", lw=1.2)
        ax0.set_xlim(-3.15, 3.15)
        ax0.set_ylim(-3.15, 3.15)
        ax0.set_xlabel(r"$x$")
        ax0.set_ylabel(r"$y$")

    rows = []
    for ln in meta["lines"]:
        t = np.array(ln["t"])
        V = F[ln["start"]: ln["start"] + ln["n"]]
        rows.append((t, V, f"${ln['name']}$", [(a, b, cols[c]) for a, b, c in spans(t, cls_r(np.abs(t)))]))
    legend = [Patch(facecolor=mapc[0], label=f"Inner disk ($s={par['s_in']}$)"),
              Patch(facecolor=mapc[1], label=f"Outer annulus ($s={par['s_out']}$)"),
              Patch(facecolor=mapc[2], label=r"Buffer ($u=0$)")]
    profiles_figure(out, draw_map, legend, rows, "position along the cut")
    print("wrote", out + "_{mean_sample,profiles}.{pdf,png}")


def ma(d, out):
    meta, par, pts, F, located = load(d)
    gx, gy = np.array(meta["gx"]), np.array(meta["gy"])
    ny, nx = meta["grid"]
    mp, tri, mat = read_vtk(meta["mesh"])
    T = mtri.Triangulation(mp[:, 0], mp[:, 1], tri)
    finder = T.get_trifinder()
    X, Y = np.meshgrid(gx, gy)
    cell = finder(X, Y)
    inside = cell >= 0
    land = np.where(inside, np.isin(mat[np.maximum(cell, 0)], (1, 3)), False)
    G = F[: nx * ny].reshape(ny, nx, -1)
    mean = np.ma.masked_where(~inside, G.mean(axis=2))
    s0 = np.ma.masked_where(~inside, G[:, :, 0])
    mean_sample_figure(out, gx, gy, mean, s0, G.shape[2], "Longitude (°)", "Latitude (°)", nxt=4)

    cols = {True: "#f6d5d5", False: "#d7e3f1"}
    mapc = {True: "#e07b6a", False: "#9db4f0"}

    def draw_map(ax0):
        ax0.pcolormesh(gx, gy, np.ma.masked_where(~inside, land.astype(float)), shading="nearest",
                       cmap=ListedColormap([mapc[False], mapc[True]]), vmin=0, vmax=1, rasterized=True)
        for ln in meta["lines"]:
            ax0.axhline(ln["value"], color="k", lw=1.2)
            ax0.text(gx[-1] - 0.06, ln["value"] + 0.07, f"${ln['value']}^\\circ$", fontsize=6.5, ha="right",
                     va="bottom", bbox=dict(fc="w", ec="k", lw=0.4, boxstyle="round,pad=0.15"))
        ax0.xaxis.set_major_locator(MaxNLocator(4))
        ax0.set_xlabel("Longitude (°)")
        ax0.set_ylabel("Latitude (°)")

    rows = []
    for ln in meta["lines"]:
        t = np.array(ln["t"])
        V = F[ln["start"]: ln["start"] + ln["n"]]
        c = finder(t, np.full_like(t, ln["value"]))
        lc = np.where(c >= 0, np.isin(mat[np.maximum(c, 0)], (1, 3)), False)
        rows.append((t, V, f"$y = {ln['value']}^\\circ$", [(a, b, cols[bool(k)]) for a, b, k in spans(t, lc)]))
    legend = [Patch(facecolor=mapc[True], label=f"Land ($s={par['s_land']}$)"),
              Patch(facecolor=mapc[False], label=f"Water ($s={par['s_water']}$)")]
    profiles_figure(out, draw_map, legend, rows, "Longitude (°)")
    print("wrote", out + "_{mean_sample,profiles}.{pdf,png}")


def read_vtu(path):
    """Points and the first point-data array of a deal.II VTU file (zlib-compressed binary or ASCII)."""
    import base64
    import struct
    import xml.etree.ElementTree as ET
    import zlib
    root = ET.parse(path).getroot()
    compressed = root.get("compressor") == "vtkZLibDataCompressor"
    dt = {"Float32": "<f4", "Float64": "<f8"}

    def decode(da):
        txt = "".join(da.itertext()).strip()
        if da.get("format") != "binary":
            return np.array(txt.split(), dtype=float)
        if not compressed:
            raw = base64.b64decode(txt)
            return np.frombuffer(raw[4:], dtype=dt[da.get("type")]).astype(float)
        nblocks = struct.unpack("<I", base64.b64decode(txt[:8])[:4])[0]
        hchars = 4 * ((4 * (3 + nblocks) + 2) // 3)
        sizes = struct.unpack(f"<{nblocks}I", base64.b64decode(txt[:hchars])[12:12 + 4 * nblocks])
        data, out, off = base64.b64decode(txt[hchars:]), b"", 0
        for sz in sizes:
            out += zlib.decompress(data[off:off + sz])
            off += sz
        return np.frombuffer(out, dtype=dt[da.get("type")]).astype(float)

    piece = root.find(".//Piece")
    pts = decode(piece.find("Points/DataArray")).reshape(-1, 3)
    u = decode(piece.find("PointData/DataArray"))
    return pts[:, 0], pts[:, 1], u


def square(d, out, level="l1", s_left=0.55, s_right=0.9, cuts=(0.5, -0.5)):
    """Square experiment (Section 5.2.1): the samples are the VTU files of MPISquareTest.GenerateSamples."""
    import glob
    from scipy.interpolate import LinearNDInterpolator
    od = os.path.join(d, "output_results")
    cache = os.path.join(d, "square_grid_samples.npz")
    gx = gy = np.linspace(-2.0, 2.0, 321)
    t = np.linspace(-2.0, 2.0, 641)
    if os.path.exists(cache):
        C = np.load(cache)
        mean, s0, P = C["mean"], C["s0"], C["P"]
    else:
        n = len(glob.glob(os.path.join(od, f"square_sample_{level}_*_00.pvtu")))
        X, Y = np.meshgrid(gx, gy)
        tri, P, acc, s0 = None, np.zeros((len(cuts), len(t), n)), 0.0, None
        for k in range(n):
            parts = [read_vtu(f) for f in sorted(glob.glob(os.path.join(od, f"square_sample_{level}_{k}_00.*.vtu")))]
            x, y, u = (np.concatenate([q[c] for q in parts]) for c in range(3))
            # the nodes are repeated in the cells and across the ranks: one value per node
            key = np.round(np.c_[x, y], 9)
            pts, idx = np.unique(key, axis=0, return_index=True)
            if tri is None:
                from scipy.spatial import Delaunay
                tri, pts0 = Delaunay(pts), pts
            assert pts.shape == pts0.shape and np.allclose(pts, pts0)
            f = LinearNDInterpolator(tri, u[idx], fill_value=0.0)
            if k == 0:
                s0 = f(X, Y)
            acc = acc + u[idx]
            for c, yc in enumerate(cuts):
                P[c, :, k] = f(t, np.full_like(t, yc))
        mean = LinearNDInterpolator(tri, acc / n, fill_value=0.0)(X, Y)
        np.savez_compressed(cache, mean=mean, s0=s0, P=P)
    n = P.shape[2]

    def interface(ax):
        ax.axvline(0.0, color="k", ls="--", lw=0.7)

    mean_sample_figure(out, gx, gy, mean, s0, n, r"$x$", r"$y$", decorate=interface)

    cols = {0: "#f6d5d5", 1: "#d7e3f1", 2: "#ececec"}
    mapc = ["#e07b6a", "#9db4f0", "#dfe6fa"]

    def cls(x):  # 0: left half of the interior square, 1: right half, 2: exterior (u = 0)
        return np.where(np.abs(x) > 1, 2, np.where(x <= 0, 0, 1))

    def draw_map(ax0):
        X, Y = np.meshgrid(gx, gy)
        klass = np.where((np.abs(X) > 1) | (np.abs(Y) > 1), 2, np.where(X <= 0, 0, 1)).astype(float)
        ax0.pcolormesh(gx, gy, klass, shading="nearest", cmap=ListedColormap(mapc), vmin=-0.5, vmax=2.5,
                       rasterized=True)
        for yc in cuts:
            ax0.axhline(yc, color="k", lw=1.2)
        ax0.set_xlabel(r"$x$")
        ax0.set_ylabel(r"$y$")

    rows = [(t, P[c], f"$y = {yc}$", [(a, b, cols[k]) for a, b, k in spans(t, cls(t))]) for c, yc in enumerate(cuts)]
    legend = [Patch(facecolor=mapc[0], label=f"Left half ($s={s_left}$)"),
              Patch(facecolor=mapc[1], label=f"Right half ($s={s_right}$)"),
              Patch(facecolor=mapc[2], label=r"Exterior ($u=0$)")]
    profiles_figure(out, draw_map, legend, rows, r"$x$")
    print("wrote", out + "_{mean_sample,profiles}.{pdf,png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["concentric", "ma", "square"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"concentric": concentric, "ma": ma, "square": square}[a.case](a.dir, a.out)
