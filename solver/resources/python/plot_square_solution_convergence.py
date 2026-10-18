#!/usr/bin/env python3
"""
Plot square solution self-convergence from a 4-column data file:
  ndofs  error_left  error_right  error_global

where error_left and error_right are RMS errors in regions x<=0 and x>0,
and error_global is the global RMS error.

Usage:
  python plot_square_solution_convergence.py DAT_FILE [OUTPUT_BASENAME]

Outputs (in the same directory as DAT_FILE):
  <basename>.png
  <basename>.pdf

Default basename: square_sol_conv
"""

import math
import os
import sys
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_data(path: str) -> List[Tuple[float, float, float, float]]:
    """
    Read 4-column data file.
    Returns list of (ndofs, error_left, error_right, error_global).
    """
    rows: List[Tuple[float, float, float, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                n = float(parts[0])
                e_left = float(parts[1])
                e_right = float(parts[2])
                e_global = float(parts[3])
            except ValueError:
                continue
            if n > 0.0 and e_left > 0.0 and e_right > 0.0 and e_global > 0.0:
                rows.append((n, e_left, e_right, e_global))
    return rows


DIM = 2  # spatial dimension; rate = log(e_c/e_f) / ((1/DIM)*log(N_f/N_c))


def compute_rates(ndofs_list: List[float], error_list: List[float]) -> List[Tuple[float, float, float]]:
    """
    Compute pairwise h-based convergence rates:
      rate = log(e_c/e_f) / ((1/DIM) * log(N_f/N_c))
    where DIM=2, so error ~ h^rate and h ~ N^{-1/DIM}.
    Returns list of (n_mid, e_mid, rate).
    """
    out: List[Tuple[float, float, float]] = []
    for i in range(len(ndofs_list) - 1):
        n1, e1 = ndofs_list[i], error_list[i]
        n2, e2 = ndofs_list[i + 1], error_list[i + 1]
        if n2 <= n1 or e1 <= 0.0 or e2 <= 0.0:
            continue
        rate = math.log(e1 / e2) / ((1.0 / DIM) * math.log(n2 / n1))
        n_mid = math.sqrt(n1 * n2)
        e_mid = math.sqrt(e1 * e2)
        out.append((n_mid, e_mid, rate))
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: plot_square_solution_convergence.py DAT_FILE [OUTPUT_BASENAME]", file=sys.stderr)
        return 2

    dat_file = os.path.abspath(sys.argv[1])
    out_base = sys.argv[2] if len(sys.argv) > 2 else "square_sol_conv"

    if not os.path.isfile(dat_file):
        print(f"ERROR: data file not found: {dat_file}", file=sys.stderr)
        return 1

    data = read_data(dat_file)
    if not data:
        print(f"ERROR: no valid rows in {dat_file}", file=sys.stderr)
        return 1

    data.sort(key=lambda t: t[0])

    # Extract separate error curves
    ns         = [x[0] for x in data]
    es_left    = [x[1] for x in data]
    es_right   = [x[2] for x in data]
    es_global  = [x[3] for x in data]

    fig, ax = plt.subplots(figsize=(9.5, 6.0))

    # Plot three log-log curves
    ax.loglog(ns, es_left, marker="o", linewidth=2.0, markersize=6.0, 
              label="Region x≤0 (α=0.55)", color="C0")
    ax.loglog(ns, es_right, marker="s", linewidth=2.0, markersize=6.0, 
              label="Region x>0 (α=0.9)", color="C1")
    ax.loglog(ns, es_global, marker="^", linewidth=2.0, markersize=6.0, 
              label="Global", color="C2")

    ax.set_xlabel("n_dofs", fontsize=12)
    ax.set_ylabel("RMS Error", fontsize=12)
    ax.set_title("Square Solution Self-Convergence (Regional & Global)", fontsize=13)
    ax.grid(True, which="both", alpha=0.3)

    # Compute and annotate rates for each curve
    rates_left = compute_rates(ns, es_left)
    rates_right = compute_rates(ns, es_right)
    rates_global = compute_rates(ns, es_global)

    for n_mid, e_mid, rate in rates_left:
        ax.annotate(
            f"r={rate:.2f}",
            xy=(n_mid, e_mid),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="C0", ec="0.7", alpha=0.7),
        )

    for n_mid, e_mid, rate in rates_right:
        ax.annotate(
            f"r={rate:.2f}",
            xy=(n_mid, e_mid),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="C1", ec="0.7", alpha=0.7),
        )

    for n_mid, e_mid, rate in rates_global:
        ax.annotate(
            f"r={rate:.2f}",
            xy=(n_mid, e_mid),
            xytext=(4, 10),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="C2", ec="0.7", alpha=0.7),
        )

    ax.legend(loc="best", fontsize=11)
    fig.tight_layout()

    out_dir = os.path.dirname(dat_file)
    png_path = os.path.join(out_dir, f"{out_base}.png")
    pdf_path = os.path.join(out_dir, f"{out_base}.pdf")

    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")

    if rates_left or rates_right or rates_global:
        print("\nEstimated pairwise rates:")
        if rates_left:
            print(f"  Left region (x≤0):")
            for _, _, rate in rates_left:
                print(f"    {rate:.4f}")
        if rates_right:
            print(f"  Right region (x>0):")
            for _, _, rate in rates_right:
                print(f"    {rate:.4f}")
        if rates_global:
            print(f"  Global:")
            for _, _, rate in rates_global:
                print(f"    {rate:.4f}")

    return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
