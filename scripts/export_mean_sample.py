#!/usr/bin/env python3
"""Regenerate mean+sample figures (1, 3, 5) with colorbars."""

import sys, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri

matplotlib.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
})

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_line_profiles import read_combined_across_ranks, read_legacy_vtk_mesh


def export_figure(domain_label, prefix, level, build_candidates, out_name,
                  s_left=None, s_right=None, s_inner=None, s_outer=None,
                  r_inner=None, r_outer=None, r_buffer=None, is_ma=False):
    """Generate a two-panel mean+sample figure with colorbars."""

    for candidate in build_candidates:
        output_dir = PROJECT_ROOT / candidate / 'tests' / 'output_results'
        if output_dir.exists() and list(output_dir.glob(f'{prefix}_mean_*')):
            break
    else:
        print(f"  No data for {domain_label}, skipping"); return False

    x, y, u_mean, _ = read_combined_across_ranks(
        str(output_dir / f'{prefix}_mean_{level}_00.*.vtu'))
    xs, ys, u_sample, _ = read_combined_across_ranks(
        str(output_dir / f'{prefix}_sample_{level}_0_00.*.vtu'))

    triang = tri.Triangulation(x, y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Mean
    tcf1 = ax1.tricontourf(triang, u_mean, levels=60, cmap='RdBu_r')
    ax1.set_aspect('equal'); ax1.set_title('Ensemble mean')
    cbar1 = plt.colorbar(tcf1, ax=ax1, shrink=0.78, pad=0.02)
    cbar1.set_label('$u$', fontsize=16)

    # Right: Sample 0
    tcf2 = ax2.tricontourf(triang, u_sample, levels=60, cmap='RdBu_r')
    ax2.set_aspect('equal'); ax2.set_title('Sample 0')
    cbar2 = plt.colorbar(tcf2, ax=ax2, shrink=0.78, pad=0.02)
    cbar2.set_label('$u$', fontsize=16)

    if domain_label == 'square':
        for ax in (ax1, ax2):
            ax.axvline(x=0, color='black', linewidth=1.5, linestyle='--')
            ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
        title = (f'Square domain: $s_{{\\rm left}}={s_left}$, '
                 f'$s_{{\\rm right}}={s_right}$, $\\kappa=0.7$')

    elif domain_label == 'concentric':
        for ax in (ax1, ax2):
            theta = np.linspace(0, 2*np.pi, 400)
            for rv, ls in [(r_inner, '--'), (r_outer, '--'), (r_buffer, ':')]:
                ax.plot(rv * np.cos(theta), rv * np.sin(theta), 'black',
                        linestyle=ls, linewidth=1.2)
            ax.set_xlim(-r_buffer - 0.15, r_buffer + 0.15)
            ax.set_ylim(-r_buffer - 0.15, r_buffer + 0.15)
            ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
        title = (f'Concentric disks: $s_{{\\rm in}}={s_inner}$, '
                 f'$s_{{\\rm out}}={s_outer}$, $\\kappa=0.7$')

    elif is_ma:
        for ax in (ax1, ax2):
            ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)')
        title = (f'Multiply-connected domain: $s_{{\\rm land}}=0.55$, '
                 f'$s_{{\\rm water}}=0.9$, $\\kappa=0.7$')

    fig.suptitle(title, fontsize=18, y=1.02)
    fig.tight_layout()

    export_path = PROJECT_ROOT / 'docs' / out_name
    export_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(export_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  Saved: {export_path}")
    return True


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    print("Regenerating mean+sample figures with colorbars...")

    export_figure('square', 'square', 'l1',
                  ['solver/build', 'build'],
                  'experiment_b_sl0.55_sr0.9_k0.7.pdf',
                  s_left=0.55, s_right=0.9)

    export_figure('concentric', 'concentric', 'l3',
                  ['solver/build', 'build'],
                  'experiment_c_si0.55_so0.9_k0.7.pdf',
                  s_inner=0.55, s_outer=0.9,
                  r_inner=1.0, r_outer=2.0, r_buffer=3.0)

    export_figure('ma', 'ma', 'l0',
                  ['build', 'solver/build'],
                  'experiment_a_sl0.55_sw0.9_k0.7.pdf',
                  is_ma=True)

    print("\nDone.")
