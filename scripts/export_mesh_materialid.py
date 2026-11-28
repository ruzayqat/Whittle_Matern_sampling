#!/usr/bin/env python3
"""Export the MA domain mesh material-region figure for the paper.

Generates docs/ma_mesh_materialid.pdf showing the four region types
from the Gmsh mesh.  Land regions are coloured green (interior land:
MaterialID 1, 3; exterior land: MaterialID 5); water regions are
coloured blue (interior water: MaterialID 2; exterior water: MaterialID 4).

Uses per-triangle Polygon rendering to avoid colour bleeding across
MaterialID boundaries that occurs with contourf interpolation.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VTK_MESH = PROJECT_ROOT / "solver" / "resources" / "gmsh" / "ma_domain.vtk"

OUTPUT_PATHS = [
    PROJECT_ROOT / "docs" / "ma_mesh_materialid.pdf",
    PROJECT_ROOT / "docs" / "Matern_sampling_part_2_" / "figures" / "ma_mesh_materialid.pdf",
]

# 4-region mesh (generate_ma_mesh.py): 1 interior land, 2 interior water, 3 exterior land, 4 exterior water.
# Interior land: dark green; exterior land: light green; interior water: dark blue; exterior water: light blue.
# (ID 5 = exterior land of the older 5-region mesh.)
MATERIAL_COLOURS = {
    1: "#1a6b1a",  # dark green   – interior land
    2: "#336699",  # dark blue    – interior water
    3: "#4ca64c",  # light green  – exterior land
    4: "#6699cc",  # light blue   – exterior water
    5: "#4ca64c",  # light green  – exterior land
}

LEGEND_ENTRIES = [
    (MATERIAL_COLOURS[1], r"Interior land ($s=0.55$)"),
    (MATERIAL_COLOURS[5], r"Exterior land ($s=0.55$)"),
    (MATERIAL_COLOURS[2], r"Interior water ($s=0.90$)"),
    (MATERIAL_COLOURS[4], r"Exterior water ($s=0.90$)"),
]


def read_legacy_vtk_mesh(filepath: str):
    """Parse legacy VTK ASCII file.

    Returns (points_xy, triangles, material_ids) where triangles is a list
    of (i, j, k) index triples into points_xy.
    """
    with open(filepath) as f:
        content = f.read()
    lines = content.split("\n")

    # --- points ---
    pts_line = next(ln for ln in lines if ln.startswith("POINTS"))
    n_pts = int(pts_line.split()[1])
    pts_start = lines.index(pts_line) + 1
    pts_flat = []
    for ln in lines[pts_start:]:
        if ln.strip() == "" or ln.startswith("CELLS"):
            break
        pts_flat.extend(float(v) for v in ln.split())
    pts_flat = np.array(pts_flat[: n_pts * 3]).reshape(-1, 3)
    pts = pts_flat[:, :2]  # (n_pts, 2)

    # --- cells ---
    cells_line = next(ln for ln in lines if ln.startswith("CELLS"))
    n_cells = int(cells_line.split()[1])
    cells_start = lines.index(cells_line) + 1
    cell_flat = []
    for ln in lines[cells_start:]:
        if ln.strip() == "" or ln.startswith("CELL_TYPES"):
            break
        cell_flat.extend(int(v) for v in ln.split())
    triangles = []
    idx = 0
    for _ in range(n_cells):
        nv = cell_flat[idx]
        indices = cell_flat[idx + 1 : idx + 1 + nv]
        triangles.append(tuple(indices))
        idx += 1 + nv

    # --- MaterialID scalars ---
    mat_idx = content.find("SCALARS MaterialID")
    mat_data = content[mat_idx:].split("\n")
    mat_values = []
    for ln in mat_data[2:]:
        ln = ln.strip()
        if ln and not ln.startswith("SCALARS") and not ln.startswith("LOOKUP"):
            try:
                mat_values.append(int(ln))
            except ValueError:
                pass
    mat_values = np.array(mat_values[:n_cells])

    return pts, triangles, mat_values


def main(mesh=None, outputs=None, paper=False, edges=True):
    """mesh: VTK mesh to draw (default VTK_MESH); outputs: list of output paths (default OUTPUT_PATHS).

    paper=True draws the figure at its printed size (3.7 in wide, 7 pt fonts, legend beside the map, no title);
    edges=True then also draws the element edges as thin lines."""
    VTK_MESH_ = Path(mesh) if mesh else VTK_MESH
    if not VTK_MESH_.exists():
        raise FileNotFoundError(f"VTK mesh not found: {VTK_MESH_}")

    pts, triangles, mat = read_legacy_vtk_mesh(str(VTK_MESH_))
    unique_ids = sorted(np.unique(mat))
    print(f"MaterialID values present: {unique_ids}")
    for mid in unique_ids:
        print(f"  {mid}: {np.sum(mat == mid)} cells")

    # Build per-triangle vertex coordinate arrays for PolyCollection
    verts = []
    face_colors = []
    for tri_indices, mat_id in zip(triangles, mat):
        verts.append([(pts[i, 0], pts[i, 1]) for i in tri_indices])
        face_colors.append(MATERIAL_COLOURS.get(int(mat_id), "#cccccc"))

    legend_patches = [
        Patch(facecolor=colour, label=label) for colour, label in LEGEND_ENTRIES
    ]
    if paper:
        plt.rcParams.update({"font.size": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5,
                             "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                             "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelpad": 1.5,
                             "pdf.fonttype": 42})
        fig, ax = plt.subplots(figsize=(3.7, 2.0), constrained_layout=True)
        pc = PolyCollection(verts, facecolors=face_colors, edgecolors=(0, 0, 0, 0.45) if edges else "none",
                            linewidths=0.08 if edges else 0, rasterized=True)
        ax.add_collection(pc)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.legend(handles=legend_patches, loc="center left", bbox_to_anchor=(1.03, 0.5), fontsize=7, frameon=False,
                  handlelength=1.4, handleheight=0.9, labelspacing=0.6, borderaxespad=0.0)
    else:
        fig, ax = plt.subplots(figsize=(8, 6.5))
        pc = PolyCollection(verts, facecolors=face_colors, edgecolors="none", linewidths=0)
        ax.add_collection(pc)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title("MA domain: material regions", fontsize=13)
        ax.tick_params(labelsize=9)
        ax.legend(handles=legend_patches, loc="upper left", bbox_to_anchor=(1, 1), fontsize=11)

    for out_path in (outputs or OUTPUT_PATHS):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", dpi=600 if paper else 150, pad_inches=0.02 if paper else 0.1)
        print(f"Saved: {out_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
