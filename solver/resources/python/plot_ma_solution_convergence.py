#!/usr/bin/env python3
"""
Plot MA solution self-convergence from a 7-column data file:
  ndofs  err_ui1  err_ui2  err_ui3  err_ui4  err_ui5  err_global

Usage:
  python plot_ma_solution_convergence.py DAT_FILE [OUTPUT_BASENAME]

Outputs (in the same directory as DAT_FILE):
  <basename>.png
  <basename>.pdf
"""

import math
import os
import sys
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_data(path: str) -> List[Tuple[float, float, float, float, float, float, float]]:
    rows: List[Tuple[float, float, float, float, float, float, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            try:
                n = float(parts[0])
                e1 = float(parts[1])
                e2 = float(parts[2])
                e3 = float(parts[3])
                e4 = float(parts[4])
                e5 = float(parts[5])
                eg = float(parts[6])
            except ValueError:
                continue
            if n > 0.0 and min(e1, e2, e3, e4, e5, eg) >= 0.0:
                rows.append((n, e1, e2, e3, e4, e5, eg))
    return rows


DIM = 2  # spatial dimension; rate = log(e_c/e_f) / ((1/DIM)*log(N_f/N_c))


def compute_rates(ns: List[float], es: List[float]) -> List[Tuple[float, float, float]]:
    """h-based rate: log(e_c/e_f) / ((1/DIM)*log(N_f/N_c)), so error ~ h^rate."""
    out: List[Tuple[float, float, float]] = []
    for i in range(len(ns) - 1):
        n1, e1 = ns[i], es[i]
        n2, e2 = ns[i + 1], es[i + 1]
        if n2 <= n1 or e1 <= 0.0 or e2 <= 0.0:
            continue
        rate = math.log(e1 / e2) / ((1.0 / DIM) * math.log(n2 / n1))
        out.append((math.sqrt(n1 * n2), math.sqrt(e1 * e2), rate))
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: plot_ma_solution_convergence.py DAT_FILE [OUTPUT_BASENAME]", file=sys.stderr)
        return 2

    dat_file = os.path.abspath(sys.argv[1])
    out_base = sys.argv[2] if len(sys.argv) > 2 else "ma_sol_conv"

    if not os.path.isfile(dat_file):
        print(f"ERROR: data file not found: {dat_file}", file=sys.stderr)
        return 1

    data = read_data(dat_file)
    if not data:
        print(f"ERROR: no valid rows in {dat_file}", file=sys.stderr)
        return 1

    data.sort(key=lambda t: t[0])

    ns = [x[0] for x in data]
    curves: Dict[str, List[float]] = {
        "ui1 (MA interior)": [x[1] for x in data],
        "ui2 (MA near-sea)": [x[2] for x in data],
        "ui3 (other interior)": [x[3] for x in data],
        "ui4 (sea exterior)": [x[4] for x in data],
        "ui5 (other exterior)": [x[5] for x in data],
        "global interior": [x[6] for x in data],
    }

    fig, ax = plt.subplots(figsize=(10.0, 6.2))

    styles = [
        ("o", "C0"),
        ("s", "C1"),
        ("^", "C2"),
        ("D", "C3"),
        ("v", "C4"),
        ("*", "black"),
    ]

    for (label, vals), (marker, color) in zip(curves.items(), styles):
        ax.loglog(ns, vals, marker=marker, color=color, linewidth=2.0, markersize=6.0, label=label)

    ax.set_xlabel("n_dofs")
    ax.set_ylabel("RMS error")
    ax.set_title("MA Solution Self-Convergence by user_index")
    ax.grid(True, which="both", alpha=0.3)

    global_rates = compute_rates(ns, curves["global interior"])
    for n_mid, e_mid, rate in global_rates:
        ax.annotate(
            f"r={rate:.2f}",
            xy=(n_mid, e_mid),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", alpha=0.8),
        )

    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_dir = os.path.dirname(dat_file)
    png_path = os.path.join(out_dir, f"{out_base}.png")
    pdf_path = os.path.join(out_dir, f"{out_base}.pdf")

    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")

    if global_rates:
        print("Global interior pairwise rates:")
        for _, _, rate in global_rates:
            print(f"  {rate:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
