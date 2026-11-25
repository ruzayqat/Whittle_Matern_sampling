#!/usr/bin/env python3
"""
Export line profile figures from existing VTU data for experiments A, B, C.
"""

import sys, os, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, Circle

# Large font sizes throughout
matplotlib.rcParams.update({
    'font.size': 17,
    'axes.titlesize': 19,
    'axes.labelsize': 17,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 15,
    'figure.titlesize': 20,
})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FONT = {'family': 'sans-serif', 'weight': 'normal'}
matplotlib.rc('font', **FONT)

# Unified style constants
REGION_ALPHA = 0.10
SAMPLE_LW = 0.12
SAMPLE_ALPHA = 0.35
MEAN_LW = 2.0

# ============================================================
# VTU Readers
# ============================================================

def _read_vtu_xml(filepath):
    import xml.etree.ElementTree as ET
    tree = ET.parse(filepath)
    root_elem = tree.getroot()
    pts_elem = root_elem.find('.//{http://www.vtk.org/VTK}Points')
    if pts_elem is None:
        pts_elem = root_elem.find('.//Points')
    data_arrays = root_elem.findall('.//{http://www.vtk.org/VTK}DataArray')
    if not data_arrays:
        data_arrays = root_elem.findall('.//DataArray')
    pts_da = None; scalar_da = None; scalar_name = 'scalar'
    for da in data_arrays:
        name = da.get('Name', '')
        if name == 'Points' or da.get('NumberOfComponents'):
            pts_da = da
        else:
            scalar_da = da; scalar_name = name
    if pts_da is None or scalar_da is None:
        raise ValueError(f"Cannot find data in {filepath}")
    pts_text = ''.join(pts_da.itertext()).strip()
    scalar_text = ''.join(scalar_da.itertext()).strip()
    pts = np.fromstring(pts_text, sep=' ')
    sc = np.fromstring(scalar_text, sep=' ')
    n_pts = len(pts) // 3
    return pts[:n_pts], pts[n_pts:2*n_pts], sc[:n_pts], scalar_name


def read_vtu_scalar(filepath):
    try:
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy
    except ImportError:
        return _read_vtu_xml(filepath)
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(filepath))
    reader.Update()
    grid = reader.GetOutput()
    if grid is None:
        return _read_vtu_xml(filepath)
    n_pts = grid.GetNumberOfPoints()
    pts = vtk_to_numpy(grid.GetPoints().GetData())
    x, y = pts[:, 0], pts[:, 1]
    pd = grid.GetPointData()
    if pd.GetNumberOfArrays() == 0:
        return _read_vtu_xml(filepath)
    arr = pd.GetArray(0)
    return x, y, vtk_to_numpy(arr), arr.GetName()


def read_combined_across_ranks(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files: {pattern}")
    xs, ys, us = [], [], []
    name = None
    for f in files:
        x, y, u, n = read_vtu_scalar(f)
        xs.append(x); ys.append(y); us.append(u)
        if name is None: name = n
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(us), name


def collect_profiles(output_dir, prefix, level, n_samples, cut_specs):
    """Collect profiles along cut lines.

    Args:
        cut_specs: list of (axis, cut_value) where axis='y' means horizontal cut
                   (varying x), axis='x' means vertical cut (varying y).
    Returns:
        dict mapping (axis, cut_val) -> list of (coord_sorted, u_sorted) profiles
        coord is x for axis='y' cuts, y for axis='x' cuts.
    """
    TOL = 0.03
    results = {}
    for axis, cut_val in cut_specs:
        all_profs = []
        for sample_idx in range(n_samples):
            sample_files = sorted(glob.glob(
                str(output_dir / f'{prefix}_{level}_{sample_idx}_00.*.vtu')))
            if len(sample_files) < 2:
                continue
            all_coord = []; all_u = []
            for sf in sample_files:
                x, y, u, _ = read_vtu_scalar(sf)
                if axis == 'y':
                    mask = np.abs(y - cut_val) < TOL
                    coord_vals = x[mask]
                else:  # axis == 'x' — vertical cut, varying coordinate is y
                    mask = np.abs(x - cut_val) < TOL
                    coord_vals = y[mask]
                if mask.sum() > 0:
                    all_coord.append(coord_vals)
                    all_u.append(u[mask])
            if all_coord:
                all_coord = np.concatenate(all_coord)
                all_u = np.concatenate(all_u)
                # Sort by the varying coordinate
                idx = np.argsort(all_coord)
                all_profs.append((all_coord[idx], all_u[idx]))
        results[(axis, cut_val)] = all_profs
        print(f"    {axis}={cut_val}: {len(all_profs)} profiles")
    return results


def compute_profile_stats(all_profs, coord_range=None, n_pts=600):
    """Interpolate profiles onto common coord grid and compute mean/std."""
    if len(all_profs) < 2:
        return None
    if coord_range is None:
        all_c = np.concatenate([ci for ci, _ in all_profs])
        coord_range = (all_c.min(), all_c.max())
    coord_common = np.linspace(coord_range[0], coord_range[1], n_pts)
    u_interp = np.zeros((len(all_profs), len(coord_common)))
    for j, (ci, ui) in enumerate(all_profs):
        u_interp[j] = np.interp(coord_common, ci, ui, left=np.nan, right=np.nan)
    mean = np.nanmean(u_interp, axis=0)
    std = np.nanstd(u_interp, axis=0)
    return {
        'coord': coord_common, 'mean': mean, 'std': std,
        'samples': u_interp, 'n_found': len(all_profs),
    }


def add_region_spans(ax, spans, xlim=None):
    """Add shaded region spans with unified style."""
    for xmin, xmax, color in spans:
        ax.axvspan(xmin, xmax, alpha=REGION_ALPHA, color=color, zorder=0, linewidth=0)
    if xlim:
        ax.set_xlim(*xlim)


def add_region_vlines(ax, positions):
    """Add dashed vertical lines at region boundaries."""
    for p in positions:
        ax.axvline(x=p, color='gray', linewidth=0.8, linestyle=':')


def make_legend(ax, entries, loc='upper right'):
    """Create a unified-style legend."""
    patches = [Patch(facecolor=c, alpha=REGION_ALPHA * 2, label=l) for c, l in entries]
    ax.legend(handles=patches, fontsize=15, loc=loc, framealpha=0.85,
              edgecolor='gray', handlelength=1.5)


# ============================================================
# Experiment B: Square Domain
# ============================================================

def export_experiment_b(run_dir=None, out_path=None):
    """run_dir: directory with tests/output_results of the sampling run; out_path: output PDF.
    The defaults reproduce the original behaviour."""
    S_LEFT, S_RIGHT, KAPPA = 0.55, 0.9, 0.7
    LEVEL = 'l1'
    N_SAMPLES = 300

    candidates = [Path(run_dir)] if run_dir else [PROJECT_ROOT / 'solver' / 'build', PROJECT_ROOT / 'build']
    for candidate in candidates:
        output_dir = candidate / 'tests' / 'output_results'
        if output_dir.exists() and list(output_dir.glob('square_mean_*')):
            break
    else:
        print("Experiment B: no data, skipping"); return False

    print(f"Experiment B: {output_dir}")
    x_mean, y_mean, u_mean, _ = read_combined_across_ranks(
        str(output_dir / f'square_mean_{LEVEL}_00.*.vtu'))

    Y_CUTS = [-0.5, 0.5]
    profiles_raw = collect_profiles(output_dir, 'square_sample', LEVEL, N_SAMPLES,
                                     [('y', yc) for yc in Y_CUTS])
    all_profiles = {}
    for (axis, yc), profs in profiles_raw.items():
        stats = compute_profile_stats(profs, coord_range=(-1, 1))
        if stats:
            all_profiles[yc] = stats

    if not all_profiles:
        print("  No profiles, skipping"); return False

    # -- Plot --
    fig = plt.figure(figsize=(18, 12))
    gsL = gridspec.GridSpec(1, 1, left=0.04, right=0.30, top=0.94, bottom=0.07, figure=fig)
    gsR = gridspec.GridSpec(2, 2, left=0.36, right=0.98, top=0.94, bottom=0.07,
                             hspace=0.32, wspace=0.25, figure=fig)

    # Left: s(x) with two-color legend (no colorbar)
    axL = fig.add_subplot(gsL[0, 0])
    xg = np.linspace(-1, 1, 300); yg = np.linspace(-1, 1, 300)
    X, Y = np.meshgrid(xg, yg)
    s_map = np.where(X > 0, S_RIGHT, S_LEFT)
    axL.pcolormesh(X, Y, s_map, shading='auto', cmap='coolwarm_r', vmin=0.45, vmax=1.0)   # rough red, smooth blue
    axL.axvline(x=0, color='black', linewidth=2, linestyle='--')
    for yc in Y_CUTS:
        axL.axhline(y=yc, color='black', linewidth=2.5, linestyle='-')
        axL.text(-0.96, yc + 0.07, f'$y={yc}$', fontsize=16, va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))
    axL.set_xlabel('$x$'); axL.set_ylabel('$y$')
    axL.set_title('$s(x)$')
    axL.set_aspect('equal')
    axL.legend(handles=[
        Patch(facecolor=plt.cm.coolwarm_r(0.12), label=f'$s={S_LEFT}$'),
        Patch(facecolor=plt.cm.coolwarm_r(0.88), label=f'$s={S_RIGHT}$'),
    ], fontsize=16, loc='lower right', framealpha=0.9, edgecolor='black')

    # Right: profiles
    LEFT_COLOR = '#CC6677'; RIGHT_COLOR = '#4477AA'   # left (s=0.55, rough) red, right (s=0.9, smooth) blue
    for row_idx, yc in enumerate(Y_CUTS):
        if yc not in all_profiles: continue
        p = all_profiles[yc]
        spans = [(-1, 0, LEFT_COLOR), (0, 1, RIGHT_COLOR)]

        ax_m = fig.add_subplot(gsR[row_idx, 0])
        ax_m.fill_between(p['coord'], p['mean'] - p['std'], p['mean'] + p['std'],
                          alpha=0.22, color='#555555')
        ax_m.plot(p['coord'], p['mean'], 'k-', linewidth=MEAN_LW)
        add_region_spans(ax_m, spans, xlim=(-1, 1))
        ax_m.axvline(x=0, color='black', linewidth=1.5, linestyle='--')
        ax_m.set_title(f'$y={yc}$ — Mean $\\pm$ 1σ ($n={p["n_found"]}$)')
        ax_m.set_xlabel('$x$', fontsize=15); ax_m.set_ylabel('$u$')
        ax_m.grid(True, alpha=0.25)

        ax_p = fig.add_subplot(gsR[row_idx, 1])
        n = p['samples'].shape[0]
        for j in range(n):
            ax_p.plot(p['coord'], p['samples'][j], linewidth=SAMPLE_LW,
                      alpha=SAMPLE_ALPHA, color='#555555')
        add_region_spans(ax_p, spans, xlim=(-1, 1))
        ax_p.axvline(x=0, color='black', linewidth=1.5, linestyle='--')
        ax_p.set_title(f'$y={yc}$ — {n} samples')
        ax_p.set_xlabel('$x$'); ax_p.grid(True, alpha=0.25)
        make_legend(ax_p, [(LEFT_COLOR, f'Left ($s={S_LEFT}$)'),
                            (RIGHT_COLOR, f'Right ($s={S_RIGHT}$)')])

    fig.suptitle(f'Square domain: $s_{{\\rm left}}={S_LEFT}$, $s_{{\\rm right}}={S_RIGHT}$, '
                 f'$\\kappa={KAPPA}$', fontsize=20, y=1.01)
    pth = Path(out_path) if out_path else PROJECT_ROOT / 'docs' / 'experiment_b_line_profiles.pdf'
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth, bbox_inches='tight', dpi=150)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.close(fig)
    print(f"  Saved: {pth}")
    return True


# ============================================================
# Experiment C: Concentric Disks
# ============================================================

def export_experiment_c(run_dir=None, out_path=None):
    """run_dir: directory with tests/output_results of the sampling run; out_path: output PDF.
    The defaults reproduce the original behaviour."""
    S_INNER, S_OUTER, KAPPA = 0.55, 0.9, 0.7
    R_INNER, R_OUTER, R_BUFFER = 1.0, 2.0, 3.0
    LEVEL = 'l3'
    N_SAMPLES = 300

    candidates = [Path(run_dir)] if run_dir else [PROJECT_ROOT / 'solver' / 'build', PROJECT_ROOT / 'build']
    for candidate in candidates:
        output_dir = candidate / 'tests' / 'output_results'
        if output_dir.exists() and list(output_dir.glob('concentric_mean_*')):
            break
    else:
        print("Experiment C: no data, skipping"); return False

    print(f"Experiment C: {output_dir}")
    x_mean, y_mean, u_mean, _ = read_combined_across_ranks(
        str(output_dir / f'concentric_mean_{LEVEL}_00.*.vtu'))

    profiles_raw = collect_profiles(output_dir, 'concentric_sample', LEVEL, N_SAMPLES,
                                     [('y', 0.0), ('x', 0.0)])
    all_profiles = {}
    for (axis, cut_val), profs in profiles_raw.items():
        rng = (-R_BUFFER - 0.2, R_BUFFER + 0.2)
        stats = compute_profile_stats(profs, coord_range=rng)
        if stats:
            all_profiles[(axis, cut_val)] = stats

    if not all_profiles:
        print("  No profiles, skipping"); return False

    # -- Plot --
    fig = plt.figure(figsize=(18, 12))
    gsL = gridspec.GridSpec(1, 1, left=0.04, right=0.30, top=0.94, bottom=0.07, figure=fig)
    gsR = gridspec.GridSpec(2, 2, left=0.36, right=0.98, top=0.94, bottom=0.07,
                             hspace=0.32, wspace=0.25, figure=fig)
    axL = fig.add_subplot(gsL[0, 0])

    # Left: concentric disks with cut lines
    cool = plt.cm.coolwarm
    axL.add_patch(Circle((0, 0), R_BUFFER, facecolor=cool(0.15), edgecolor='black',
                          linestyle=':', linewidth=1.5, alpha=0.25))
    axL.add_patch(Circle((0, 0), R_OUTER, facecolor=cool(0.2), edgecolor='black',
                          linestyle='--', linewidth=1.5, alpha=0.45))
    axL.add_patch(Circle((0, 0), R_INNER, facecolor=cool(0.8), edgecolor='black',
                          linestyle='--', linewidth=1.5, alpha=0.7))
    axL.axhline(y=0, color='black', linewidth=2.5, linestyle='-')
    axL.axvline(x=0, color='black', linewidth=2.5, linestyle='-')
    axL.set_xlim(-R_BUFFER - 0.15, R_BUFFER + 0.15)
    axL.set_ylim(-R_BUFFER - 0.15, R_BUFFER + 0.15)
    axL.set_xlabel('$x$', fontsize=16); axL.set_ylabel('$y$')
    axL.set_title('$s(x)$')
    axL.set_aspect('equal')
    axL.legend(handles=[
        Patch(facecolor=cool(0.8), label=f'Inner $s={S_INNER}$'),
        Patch(facecolor=cool(0.2), label=f'Outer $s={S_OUTER}$'),
    ], fontsize=16, loc='lower right', framealpha=0.9, edgecolor='black')

    # Right: 2x2
    # as in the s(x) panel and the land-water figure: rough (s=0.55) red, smooth (s=0.9) blue, buffer grey
    INNER_COLOR = '#CC6677'; OUTER_COLOR = '#4477AA'; BUFFER_COLOR = '#BBBBBB'
    cut_order = [('y', 0.0), ('x', 0.0)]
    cut_labels = ['$y=0$', '$x=0$']
    spans = [(-R_INNER, R_INNER, INNER_COLOR),
             (-R_OUTER, -R_INNER, OUTER_COLOR), (R_INNER, R_OUTER, OUTER_COLOR),
             (-R_BUFFER, -R_OUTER, BUFFER_COLOR), (R_OUTER, R_BUFFER, BUFFER_COLOR)]
    vlines = [-R_BUFFER, -R_OUTER, -R_INNER, R_INNER, R_OUTER, R_BUFFER]

    for row_idx, (cut_key, clabel) in enumerate(zip(cut_order, cut_labels)):
        if cut_key not in all_profiles: continue
        p = all_profiles[cut_key]
        axis, val = cut_key
        xlabel = '$x$' if axis == 'y' else '$y$'

        ax_m = fig.add_subplot(gsR[row_idx, 0])
        ax_m.fill_between(p['coord'], p['mean'] - p['std'], p['mean'] + p['std'],
                          alpha=0.22, color='#555555')
        ax_m.plot(p['coord'], p['mean'], 'k-', linewidth=MEAN_LW)
        add_region_spans(ax_m, spans)
        add_region_vlines(ax_m, vlines)
        ax_m.set_xlim(-R_BUFFER - 0.15, R_BUFFER + 0.15)
        ax_m.set_title(f'{clabel} — Mean $\\pm$ 1σ ($n={p["n_found"]}$)')
        ax_m.set_xlabel(xlabel, fontsize=15); ax_m.set_ylabel('$u$')
        ax_m.grid(True, alpha=0.25)

        ax_p = fig.add_subplot(gsR[row_idx, 1])
        n = p['samples'].shape[0]
        for j in range(n):
            ax_p.plot(p['coord'], p['samples'][j], linewidth=SAMPLE_LW,
                      alpha=SAMPLE_ALPHA, color='#555555')
        add_region_spans(ax_p, spans)
        add_region_vlines(ax_p, vlines)
        ax_p.set_xlim(-R_BUFFER - 0.15, R_BUFFER + 0.15)
        ax_p.set_title(f'{clabel} — {n} samples')
        ax_p.set_xlabel(xlabel, fontsize=15); ax_p.grid(True, alpha=0.25)
        make_legend(ax_p, [
            (INNER_COLOR, f'Inner disk ($s={S_INNER}$)'),
            (OUTER_COLOR, f'Outer annulus ($s={S_OUTER}$)'),
            (BUFFER_COLOR, 'Buffer'),
        ])

    fig.suptitle(f'Concentric disks: $s_{{\\rm in}}={S_INNER}$, $s_{{\\rm out}}={S_OUTER}$, '
                 f'$\\kappa={KAPPA}$', fontsize=20, y=1.01)
    pth = Path(out_path) if out_path else PROJECT_ROOT / 'docs' / 'experiment_c_line_profiles.pdf'
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth, bbox_inches='tight', dpi=150)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.close(fig)
    print(f"  Saved: {pth}")
    return True


# ============================================================
# Experiment A: MA Domain (Land-Water)
# ============================================================

def read_legacy_vtk_mesh(filepath):
    """Parse legacy VTK ASCII file, return (cell_centroids_x, cell_centroids_y, cell_material_ids)."""
    with open(filepath) as f:
        content = f.read()
    lines = content.split('\n')

    # Parse points
    pts_line = [l for l in lines if l.startswith('POINTS')][0]
    n_pts = int(pts_line.split()[1])
    pts_start = lines.index(pts_line) + 1
    pts = np.zeros((n_pts, 2))
    pts_flat = []
    for l in lines[pts_start:]:
        if l.strip() == '' or l.startswith('CELLS'):
            break
        pts_flat.extend([float(v) for v in l.split()])
    pts_flat = np.array(pts_flat[:n_pts * 3]).reshape(-1, 3)
    pts = pts_flat[:, :2]

    # Parse cells (triangles: 3 p1 p2 p3)
    cells_line = [l for l in lines if l.startswith('CELLS')][0]
    n_cells = int(cells_line.split()[1])
    cells_start = lines.index(cells_line) + 1
    cells = []
    cell_flat = []
    for l in lines[cells_start:]:
        if l.strip() == '' or l.startswith('CELL_TYPES'):
            break
        cell_flat.extend([int(v) for v in l.split()])
    # Each entry is: 3 i1 i2 i3
    idx = 0
    for _ in range(n_cells):
        nv = cell_flat[idx]
        cells.append(cell_flat[idx + 1:idx + 1 + nv])
        idx += 1 + nv

    # Compute cell centroids
    centroids_x = np.array([pts[cell, 0].mean() for cell in cells])
    centroids_y = np.array([pts[cell, 1].mean() for cell in cells])

    # Parse MaterialID
    mat_idx = content.find('SCALARS MaterialID')
    mat_data = content[mat_idx:].split('\n')
    # Skip header lines (SCALARS, LOOKUP_TABLE)
    mat_values = []
    for l in mat_data[2:]:
        l = l.strip()
        if l and not l.startswith('SCALARS') and not l.startswith('LOOKUP'):
            try:
                mat_values.append(int(l))
            except ValueError:
                pass
    mat_values = np.array(mat_values[:n_cells])

    return centroids_x, centroids_y, mat_values


def export_experiment_a(run_dir=None, mesh_vtk=None, out_path=None):
    """run_dir: directory with tests/output_results of the sampling run; mesh_vtk: the mesh it used;
    out_path: output PDF. The defaults reproduce the original behaviour."""
    S_LAND, S_WATER, KAPPA = 0.55, 0.9, 0.7  # as run (notebook): land rougher, water smoother
    LEVEL = 'l0'
    N_SAMPLES = 300
    Y_CUTS = [41.75, 42.25]

    candidates = [Path(run_dir)] if run_dir else [PROJECT_ROOT / 'build', PROJECT_ROOT / 'solver' / 'build']
    for candidate in candidates:
        output_dir = candidate / 'tests' / 'output_results'
        if output_dir.exists() and list(output_dir.glob('ma_mean_*')):
            break
    else:
        print("Experiment A: no data, skipping"); return False

    print(f"Experiment A: {output_dir}")
    x_mean, y_mean, u_mean, _ = read_combined_across_ranks(
        str(output_dir / f'ma_mean_{LEVEL}_00.*.vtu'))

    profiles_raw = collect_profiles(output_dir, 'ma_sample', LEVEL, N_SAMPLES,
                                     [('y', yc) for yc in Y_CUTS])
    all_profiles = {}
    for (axis, yc), profs in profiles_raw.items():
        all_c = np.concatenate([ci for ci, _ in profs]) if profs else np.array([0, 1])
        stats = compute_profile_stats(profs, coord_range=(all_c.min(), all_c.max()))
        if stats:
            all_profiles[yc] = stats

    if not all_profiles:
        print("  No profiles, skipping"); return False

    # -- Plot --
    fig = plt.figure(figsize=(20, 13))
    gsL = gridspec.GridSpec(1, 1, left=0.04, right=0.28, top=0.94, bottom=0.07, figure=fig)
    gsR = gridspec.GridSpec(2, 2, left=0.34, right=0.98, top=0.94, bottom=0.07,
                             hspace=0.32, wspace=0.25, figure=fig)
    axL = fig.add_subplot(gsL[0, 0])

    # Left panel: s(x) from MaterialID (matching style of Figs 2 and 4)
    mesh_vtk = Path(mesh_vtk) if mesh_vtk else (PROJECT_ROOT / 'solver' / 'resources' / 'gmsh' / 'ma_domain.vtk')
    if mesh_vtk.exists():
        cx, cy, mat = read_legacy_vtk_mesh(str(mesh_vtk))
        # MaterialID {1,3,5}=land→s=0.55, {2,4}=water→s=0.9
        s_cells = np.where(np.isin(mat, [1, 3, 5]), S_LAND, S_WATER)
        triang_s = tri.Triangulation(cx, cy)
        # reversed map: land (rough, s=0.55) red and water (smooth, s=0.9) blue, as in the profile panels
        axL.tricontourf(triang_s, s_cells, levels=2, cmap='coolwarm_r', vmin=0.45, vmax=1.0)
    else:
        # Fallback: use mean mesh to approximate
        axL.tricontourf(tri.Triangulation(x_mean, y_mean), np.full_like(x_mean, S_WATER),
                        levels=2, cmap='coolwarm_r', vmin=0.45, vmax=1.0)

    axL.set_aspect('equal')
    axL.set_title('$s(x)$')
    axL.set_xlabel('Longitude (°)'); axL.set_ylabel('Latitude (°)')
    for i, yc in enumerate(Y_CUTS):
        axL.axhline(y=yc, color='black', linewidth=2.5, linestyle='-')
        axL.text(0.03, 0.94 - i * 0.10, f'$y={yc}\\degree$', fontsize=16,
                 va='center', ha='left', transform=axL.transAxes,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))
    axL.legend(handles=[
        Patch(facecolor=plt.cm.coolwarm_r(0.12), label=f'Land $s={S_LAND}$'),
        Patch(facecolor=plt.cm.coolwarm_r(0.88), label=f'Water $s={S_WATER}$'),
    ], fontsize=16, loc='lower right', framealpha=0.9, edgecolor='black')

    LAND_COLOR = '#CC6677'; WATER_COLOR = '#4477AA'

    # Compute land/water spans along each y-cut from the mesh MaterialID
    y_cut_spans = {}
    if mesh_vtk.exists():
        for yc in Y_CUTS:
            # Find cells whose y-range spans the cut line
            Y_TOL = 0.05
            mask = np.abs(cy - yc) < Y_TOL
            if mask.sum() == 0:
                continue
            x_near = cx[mask]
            s_near = np.where(np.isin(mat[mask], [1, 3, 5]), S_LAND, S_WATER)
            # Sort by x and find transitions
            order = np.argsort(x_near)
            x_sorted = x_near[order]
            s_sorted = s_near[order]
            # Build spans
            spans = []
            cur_s = s_sorted[0]
            cur_start = x_sorted[0]
            for i in range(1, len(x_sorted)):
                if s_sorted[i] != cur_s:
                    spans.append((cur_start, x_sorted[i],
                                  WATER_COLOR if cur_s == S_WATER else LAND_COLOR))
                    cur_s = s_sorted[i]
                    cur_start = x_sorted[i]
            spans.append((cur_start, x_sorted[-1],
                          WATER_COLOR if cur_s == S_WATER else LAND_COLOR))
            y_cut_spans[yc] = spans

    for row_idx, yc in enumerate([yc for yc in Y_CUTS if yc in all_profiles]):
        p = all_profiles[yc]
        spans = y_cut_spans.get(yc, [])

        ax_m = fig.add_subplot(gsR[row_idx, 0])
        if spans:
            add_region_spans(ax_m, spans)
        ax_m.fill_between(p['coord'], p['mean'] - p['std'], p['mean'] + p['std'],
                          alpha=0.22, color='#555555')
        ax_m.plot(p['coord'], p['mean'], 'k-', linewidth=MEAN_LW)
        ax_m.set_title(f'$y={yc}\\degree$ — Mean $\\pm$ 1σ ($n={p["n_found"]}$)')
        ax_m.set_xlabel('Longitude (°)'); ax_m.set_ylabel('$u$')
        ax_m.grid(True, alpha=0.25)

        ax_p = fig.add_subplot(gsR[row_idx, 1])
        if spans:
            add_region_spans(ax_p, spans)
        n = p['samples'].shape[0]
        for j in range(n):
            ax_p.plot(p['coord'], p['samples'][j], linewidth=SAMPLE_LW,
                      alpha=SAMPLE_ALPHA, color='#555555')
        ax_p.set_title(f'$y={yc}\\degree$ — {n} samples')
        ax_p.set_xlabel('Longitude (°)'); ax_p.grid(True, alpha=0.25)
        make_legend(ax_p, [
            (LAND_COLOR, f'Land ($s={S_LAND}$)'),
            (WATER_COLOR, f'Water ($s={S_WATER}$)'),
        ])

    fig.suptitle(f'Multiply-connected domain: $s_{{\\rm land}}={S_LAND}$, '
                 f'$s_{{\\rm water}}={S_WATER}$, $\\kappa={KAPPA}$', fontsize=20, y=1.01)
    pth = Path(out_path) if out_path else PROJECT_ROOT / 'docs' / 'experiment_a_line_profiles.pdf'
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth, bbox_inches='tight', dpi=150)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.close(fig)
    print(f"  Saved: {pth}")
    return True


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Exporting line profile figures")
    print("=" * 60)
    success = True
    for name, func in [('B', export_experiment_b), ('C', export_experiment_c),
                        ('A', export_experiment_a)]:
        print(f"\n--- Experiment {name} ---")
        try:
            if not func():
                success = False
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback; traceback.print_exc()
            success = False
    print("\n" + ("✓ All done." if success else "⚠ Some failed."))
    if not success:
        sys.exit(1)
