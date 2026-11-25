#!/usr/bin/env python3
"""Figures of the re-run sampling experiments (Sections 5.2.2 and 5.2.3), in the
layout of the original figures: (1) ensemble mean and first sample, (2) s(x)
with two cuts, mean +- one standard deviation and all samples along the cuts.

Input: a directory written by rerun_setup.py (obs_coords.txt, points_meta.json,
params.json) with the sampling run in <dir>/run/samples.npz (tlr_mle_driver.py
sample; the fields are the samples u, since mu = 1 and there is no noise).
Points outside the interior domain, where u = 0, are not located by the
server and are set to 0.
Usage: make_rerun_figures.py concentric|ma --dir DIR --out PREFIX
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

plt.rcParams.update({"font.size": 11})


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


def field_panel(fig, ax, gx, gy, Z, title, xlabel, ylabel):
    v = float(np.nanmax(np.abs(Z)))
    pcm = ax.pcolormesh(gx, gy, Z, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -v, v), shading="nearest", rasterized=True)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")
    cb = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$u$")
    return pcm


def profiles(axm, axs, t, V, label, xlabel, shade):
    m, sd = V.mean(axis=1), V.std(axis=1)
    for a in (axm, axs):
        for lo, hi, col in shade:
            a.axvspan(lo, hi, color=col, alpha=0.5, lw=0)
        a.grid(True, lw=0.3, alpha=0.6)
        a.set_xlabel(xlabel)
    axm.fill_between(t, m - sd, m + sd, color="0.55", alpha=0.45, lw=0)
    axm.plot(t, m, "k-", lw=1.8)
    axm.set_title(f"{label} — Mean $\\pm$ 1$\\sigma$ ($n={V.shape[1]}$)")
    axm.set_ylabel(r"$u$")
    axs.plot(t, V, color="0.3", lw=0.3, alpha=0.6)
    axs.set_title(f"{label} — {V.shape[1]} samples")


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
    sup = (f"Concentric disks: $s_{{\\rm in}} = {par['s_in']}$, $s_{{\\rm out}} = {par['s_out']}$, "
           f"$\\kappa = {par['kappa_in']}$")
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.2), constrained_layout=True)
    th = np.linspace(0, 2 * np.pi, 400)
    for ax, Z, t in ((axs[0], mean, f"Ensemble mean ($n={G.shape[2]}$)"), (axs[1], s0, "Sample 1")):
        field_panel(fig, ax, gx, gy, Z, t, r"$x$", r"$y$")
        for r, ls in ((1, "--"), (2, "--"), (3, ":")):
            ax.plot(r * np.cos(th), r * np.sin(th), "k", ls=ls, lw=1.0)
    fig.suptitle(sup, fontsize=14)
    fig.savefig(out + "_mean_sample.pdf")
    fig.savefig(out + "_mean_sample.png", dpi=130)
    plt.close(fig)

    def cls_r(r):
        return np.where(r < 1, 0, np.where(r < 2, 1, 2))

    cols = {0: "#f6d5d5", 1: "#d7e3f1", 2: "#ececec"}
    fig = plt.figure(figsize=(17, 11), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.3, 1.3])
    ax0 = fig.add_subplot(gs[:, 0])
    klass = np.ma.masked_where(R > 3, cls_r(R).astype(float))  # 0 inner, 1 annulus, 2 buffer
    ax0.pcolormesh(gx, gy, klass, shading="nearest", cmap=ListedColormap(["#e07b6a", "#9db4f0", "#dfe6fa"]),
                   vmin=-0.5, vmax=2.5, rasterized=True)
    for r, ls in ((1, "--"), (2, "--"), (3, ":")):
        ax0.plot(r * np.cos(th), r * np.sin(th), "k", ls=ls, lw=0.8)
    ax0.axhline(0, color="k", lw=2.5)
    ax0.axvline(0, color="k", lw=2.5)
    ax0.set_aspect("equal")
    ax0.set_title(r"$s(x)$")
    ax0.set_xlabel(r"$x$")
    ax0.set_ylabel(r"$y$")
    ax0.legend(handles=[Patch(color="#e07b6a", label=f"Inner $s={par['s_in']}$"),
                        Patch(color="#9db4f0", label=f"Outer $s={par['s_out']}$")], loc="lower right")
    for row, ln in enumerate(meta["lines"]):
        t = np.array(ln["t"])
        V = F[ln["start"]: ln["start"] + ln["n"]]
        shade = [(a, b, cols[c]) for a, b, c in spans(t, cls_r(np.abs(t)))]
        profiles(fig.add_subplot(gs[row, 1]), fig.add_subplot(gs[row, 2]), t, V, ln["name"],
                 r"$x$" if ln["axis"] == "x" else r"$y$", shade)
    fig.legend(handles=[Patch(color=cols[0], label=f"Inner disk ($s={par['s_in']}$)"),
                        Patch(color=cols[1], label=f"Outer annulus ($s={par['s_out']}$)"),
                        Patch(color=cols[2], label=r"Buffer ($u=0$)")], loc="lower left",
               bbox_to_anchor=(0.01, 0.08), ncol=1, fontsize=11)
    fig.suptitle(sup, fontsize=15)
    fig.savefig(out + "_profiles.pdf")
    fig.savefig(out + "_profiles.png", dpi=110)
    plt.close(fig)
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
    sup = (f"Multiply-connected domain: $s_{{\\rm land}} = {par['s_land']}$, $s_{{\\rm water}} = {par['s_water']}$, "
           f"$\\kappa = {par['kappa_land']}$")
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.2), constrained_layout=True)
    for ax, Z, t in ((axs[0], mean, f"Ensemble mean ($n={G.shape[2]}$)"), (axs[1], s0, "Sample 1")):
        field_panel(fig, ax, gx, gy, Z, t, "Longitude (°)", "Latitude (°)")
    fig.suptitle(sup, fontsize=14)
    fig.savefig(out + "_mean_sample.pdf")
    fig.savefig(out + "_mean_sample.png", dpi=130)
    plt.close(fig)

    cols = {True: "#f6d5d5", False: "#d7e3f1"}
    fig = plt.figure(figsize=(18, 11), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.35, 1.35])
    ax0 = fig.add_subplot(gs[:, 0])
    ax0.pcolormesh(gx, gy, np.ma.masked_where(~inside, land.astype(float)), shading="nearest",
                   cmap=ListedColormap(["#9db4f0", "#e07b6a"]), vmin=0, vmax=1, rasterized=True)
    for ln in meta["lines"]:
        ax0.axhline(ln["value"], color="k", lw=2.5)
        ax0.text(gx[0] + 0.05, ln["value"] + 0.08, f"$y={ln['value']}^\\circ$", fontsize=10,
                 bbox=dict(fc="w", ec="k", boxstyle="round,pad=0.2"))
    ax0.set_aspect("equal")
    ax0.set_title(r"$s(x)$")
    ax0.set_xlabel("Longitude (°)")
    ax0.set_ylabel("Latitude (°)")
    ax0.legend(handles=[Patch(color="#e07b6a", label=f"Land $s={par['s_land']}$"),
                        Patch(color="#9db4f0", label=f"Water $s={par['s_water']}$")], loc="lower right")
    for row, ln in enumerate(meta["lines"]):
        t = np.array(ln["t"])
        V = F[ln["start"]: ln["start"] + ln["n"]]
        c = finder(t, np.full_like(t, ln["value"]))
        lc = np.where(c >= 0, np.isin(mat[np.maximum(c, 0)], (1, 3)), False)
        shade = [(a, b, cols[bool(k)]) for a, b, k in spans(t, lc)]
        profiles(fig.add_subplot(gs[row, 1]), fig.add_subplot(gs[row, 2]), t, V, f"$y = {ln['value']}^\\circ$",
                 "Longitude (°)", shade)
    fig.legend(handles=[Patch(color=cols[True], label=f"Land ($s={par['s_land']}$)"),
                        Patch(color=cols[False], label=f"Water ($s={par['s_water']}$)")], loc="lower left",
               bbox_to_anchor=(0.01, 0.08), ncol=1, fontsize=11)
    fig.suptitle(sup, fontsize=15)
    fig.savefig(out + "_profiles.pdf")
    fig.savefig(out + "_profiles.png", dpi=110)
    plt.close(fig)
    print("wrote", out + "_{mean_sample,profiles}.{pdf,png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["concentric", "ma"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (concentric if a.case == "concentric" else ma)(a.dir, a.out)
