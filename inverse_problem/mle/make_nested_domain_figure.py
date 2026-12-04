#!/usr/bin/env python3
"""
Nested-disk domain figure for Supplementary Material section S2.

Shows the two-region synthetic geometry on the unit domain (radius R=1):
  - core  disk  r < 0.40         (true s=0.80, kappa=1.0, mu=1.0)
  - ring        0.40 <= r < 0.72 (true s=0.62, kappa=3.0, mu=2.0)
  - buffer      0.72 <= r < 1    (absorbing outer collar, tied to the ring)
together with the n_o = 249 observation locations coloured by region.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

R1, R2, R = 0.40, 0.72, 1.0

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--coords", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "nested_coords.txt"),
                help="observation locations (x y per line), e.g. obs_coords.txt of a sampling_setup.py nested run")
ap.add_argument("--out", default="nested_domain.pdf", help="output file (PDF or PNG)")
args = ap.parse_args()
COORDS, OUT_PDF = args.coords, args.out

C = np.loadtxt(COORDS)
r = np.hypot(C[:, 0], C[:, 1])
core = r < R1
ring = r >= R1

fig, ax = plt.subplots(figsize=(5.4, 5.4))

# shaded regions (drawn largest first)
ax.add_patch(Circle((0, 0), R, facecolor="#eeeeee", edgecolor="none", zorder=0))
ax.add_patch(Circle((0, 0), R2, facecolor="#cfe8cf", edgecolor="none", zorder=1))
ax.add_patch(Circle((0, 0), R1, facecolor="#bcd6f2", edgecolor="none", zorder=2))

# region boundaries
theta = np.linspace(0, 2 * np.pi, 400)
for rad, ls in [(R1, "-"), (R2, "-"), (R, "--")]:
    ax.plot(rad * np.cos(theta), rad * np.sin(theta), color="k",
            lw=1.3, ls=ls, zorder=4)

# observation points
ax.scatter(C[core, 0], C[core, 1], s=12, c="#1f4e9c", marker="o",
           label=r"core obs ($r<0.40$)", zorder=5)
ax.scatter(C[ring, 0], C[ring, 1], s=12, c="#1a7a1a", marker="^",
           label=r"ring obs ($0.40\leq r<0.72$)", zorder=5)

# region annotations
ax.text(0, 0, "core", ha="center", va="center", fontsize=15, fontweight="bold", zorder=6)
ax.text(0, 0.56, "ring", ha="center", va="center", fontsize=15, fontweight="bold", zorder=6)
ax.text(0, 0.86, "exterior", ha="center", va="center", fontsize=14, fontweight="bold",
        color="#333333", zorder=6)

ax.set_xlim(-1.05, 1.05)
ax.set_ylim(-1.05, 1.05)
ax.set_aspect("equal")
ax.set_xlabel(r"$x_1$", fontsize=12)
ax.set_ylabel(r"$x_2$", fontsize=12)
ax.legend(loc="lower right", fontsize=11, framealpha=0.9)

fig.tight_layout()
fig.savefig(OUT_PDF, bbox_inches="tight")
print(f"wrote {OUT_PDF}")
print(f"obs: {core.sum()} core, {ring.sum()} ring, total {len(C)}")
