#!/usr/bin/env python3
"""Figure 2 of the paper (meshes and self-convergence rates) at its printed size with readable fonts.

The runs behind this figure were made on a workstation and their output files are not part of the repository.
The two mesh panels are therefore taken from a 600 dpi rendering of the original figure (the axes interiors
are cropped and placed in new axes), and the two rate panels are redrawn from the rates printed in the
original figure (two decimals).

Usage: paper_figure_selfconv.py ORIGINAL_600DPI.png OUT_PREFIX
"""
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT_W = 5.65
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 1.5, "axes.titlepad": 3,
                     "mathtext.fontset": "cm", "font.family": "serif", "pdf.fonttype": 42})


def frame(dark, box):
    """Axes frame near the estimated box (x0, x1, y0, y1): the outermost full-length dark lines."""
    x0, x1, y0, y1 = box
    w = 40
    rows = slice(y0 + (y1 - y0) // 5, y1 - (y1 - y0) // 5)
    cols = slice(x0 + (x1 - x0) // 5, x1 - (x1 - x0) // 5)

    def edge(lo, hi, axis, first):
        frac = dark[rows, lo:hi].mean(axis=0) if axis == "col" else dark[lo:hi, cols].mean(axis=1)
        idx = np.where(frac > 0.9)[0]
        assert idx.size, (lo, hi, axis)
        return lo + (idx[0] if first else idx[-1])

    return (edge(x0 - w, x0 + w, "col", True), edge(x1 - w, x1 + w, "col", False),
            edge(y0 - w, y0 + w, "row", True), edge(y1 - w, y1 + w, "row", False))


def main(src, out):
    img = plt.imread(src)[:, :, :3]
    H, W = img.shape[:2]
    dark = img.sum(axis=2) < 1.2
    sc = W / 408.0 * 72.0 / 110.0  # the estimates below are pixels of a 110 dpi rendering (figure 408 pt wide)
    est = {"a": (42, 302, 20, 283), "b": (355, 615, 20, 283)}
    crops = {}
    for k, (x0, x1, y0, y1) in est.items():
        fx0, fx1, fy0, fy1 = frame(dark, tuple(int(round(v * sc)) for v in (x0, x1, y0, y1)))
        print(k, "frame", fx0, fx1, fy0, fy1, "size", fx1 - fx0, fy1 - fy0)
        crops[k] = img[fy0:fy1 + 1, fx0:fx1 + 1]

    width = 0.8 * TEXT_W
    fig = plt.figure(figsize=(width, 3.95), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.04, hspace=0.03)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.72])
    titles = {"a": r"(a) square, quasi-uniform, $\ell=1$", "b": r"(b) two circles, graded, $\varsigma=2.4$, $\ell=2$"}
    for j, k in enumerate("ab"):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(crops[k], extent=(-2, 2, -2, 2), interpolation="lanczos", aspect="equal")
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        ax.set_title(titles[k])

    lv = np.arange(3)
    green, purple, red, blue = "#2ca02c", "#9467bd", "#d62728", "#1f77b4"

    def rates(ax, series, pred, ylim, xt, ylabel, title, loc, off):
        for vals, col, mk, lab in series:
            ax.plot(lv, vals, color=col, marker=mk, ms=4, lw=1.2, label=lab)
            for x, v in zip(lv, vals):
                ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=off, fontsize=7, color=col)
        for v, col in pred:
            ax.axhline(v, color=col, ls="--", lw=0.8)
        ax.plot([], [], color="0.3", ls="--", lw=0.8, label="predicted")
        ax.set_xticks(lv)
        ax.set_xticklabels(xt)
        ax.set_xlim(-0.3, 2.45)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"levels $(\ell-2,\ell-1,\ell)$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, lw=0.25, alpha=0.6)
        ax.legend(loc=loc, frameon=False, handlelength=2.2, labelspacing=0.3, borderaxespad=0.3)

    rates(fig.add_subplot(gs[1, 0]),
          [([0.54, 0.52, 0.50], green, "o", r"piecewise-constant $s$"), ([0.29, 0.28, 0.26], purple, "D", r"Gaussian $s$")],
          [(0.5, green), (0.2, purple)], (0.0, 1.0), ["1,2,3", "2,3,4", "3,4,5"], r"$\hat r_u$",
          "(c) FE solution on the square", "upper right", (4, 3))
    rates(fig.add_subplot(gs[1, 1]),
          [([0.52, 1.03, 1.14], red, "o", r"$s=0.55/0.9$"), ([1.26, 1.76, 1.91], blue, "s", r"$s=0.8/0.9$")],
          [(1.2, red), (2.0, blue)], (0.0, 2.3), ["2,3,4", "3,4,5", "4,5,6"], r"$\hat r_C$",
          "(d) covariance on the two circles", "lower right", (5, -9))
    fig.savefig(out + ".pdf", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out + ".{pdf,png}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
