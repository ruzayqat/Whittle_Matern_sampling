#!/usr/bin/env python3
"""
ParaView Python script: Plot all MC square sample solutions along the x-axis.

Usage (from ParaView Python shell or pvpython):
    pvpython plot_square_samples_over_line.py [LEVEL] [BUILD_DIR]

Defaults: LEVEL=1, BUILD_DIR=../../../build/tests/output_results

Outputs:
    square_samples_l{level}_line.csv
    square_samples_l{level}_line.png
    square_samples_l{level}_line.pdf
"""

import os
import sys
import glob

# Try to import ParaView; fall back to VTK + matplotlib for standalone use
try:
    from paraview.simple import *
    HAS_PARAVIEW = True
except ImportError:
    HAS_PARAVIEW = False

import numpy as np


def find_sample_files(build_dir, level):
    """Find all square_sample_l{level}_*.pvtu files."""
    pattern = os.path.join(build_dir, f"square_sample_l{level}_*.pvtu")
    files = sorted(glob.glob(pattern))
    return files


def find_mean_file(build_dir, level):
    """Find the mean file square_mean_l{level}_00.pvtu."""
    pattern = os.path.join(build_dir, f"square_mean_l{level}_00.pvtu")
    matches = glob.glob(pattern)
    if not matches:
        # Try without _00 suffix
        pattern = os.path.join(build_dir, f"square_mean_l{level}.pvtu")
        matches = glob.glob(pattern)
    return matches[0] if matches else None


def _get_array(data, n_pts):
    """Return the first point-data scalar array values as a list."""
    pd = data.GetPointData()
    # Try known name patterns first, then fall back to first array
    for candidate in range(pd.GetNumberOfArrays()):
        arr = pd.GetArray(candidate)
        if arr is not None and arr.GetNumberOfComponents() == 1:
            return [arr.GetValue(j) for j in range(n_pts)]
    return [0.0] * n_pts


def plot_with_paraview(sample_files, mean_file, level, output_dir):
    """Use ParaView to create PlotOverLine data, write CSV, and save PNG/PDF."""
    import paraview.simple as pv
    from paraview import servermanager

    # Auto-detect domain bounds from the first sample file
    first_reader = pv.XMLPartitionedUnstructuredGridReader(
        FileName=[sample_files[0]])
    first_reader.UpdatePipeline()
    first_data = servermanager.Fetch(first_reader)
    bounds = first_data.GetBounds()  # (xmin, xmax, ymin, ymax, zmin, zmax)
    pv.Delete(first_reader)

    # Line along x-axis through y=0
    y_mid = 0.0
    z_mid = 0.5 * (bounds[4] + bounds[5])
    point1 = [bounds[0], y_mid, z_mid]
    point2 = [bounds[1], y_mid, z_mid]
    print(f"PlotOverLine: ({point1[0]:.4f}, {point1[1]:.4f}) -> "
          f"({point2[0]:.4f}, {point2[1]:.4f})")

    all_x = []
    all_u = []

    for fpath in sample_files:
        reader = pv.XMLPartitionedUnstructuredGridReader(FileName=[fpath])
        pol = pv.PlotOverLine(Input=reader)
        pol.Point1 = point1
        pol.Point2 = point2
        pol.Resolution = 500
        pol.UpdatePipeline()

        data = servermanager.Fetch(pol)
        n_pts = data.GetNumberOfPoints()
        xs = [data.GetPoint(j)[0] for j in range(n_pts)]
        us = _get_array(data, n_pts)
        all_x.append(xs)
        all_u.append(us)
        pv.Delete(pol)
        pv.Delete(reader)

    mean_x, mean_u = None, None
    if mean_file:
        reader = pv.XMLPartitionedUnstructuredGridReader(FileName=[mean_file])
        pol = pv.PlotOverLine(Input=reader)
        pol.Point1 = point1
        pol.Point2 = point2
        pol.Resolution = 500
        pol.UpdatePipeline()
        data = servermanager.Fetch(pol)
        n_pts = data.GetNumberOfPoints()
        mean_x = [data.GetPoint(j)[0] for j in range(n_pts)]
        mean_u = _get_array(data, n_pts)
        pv.Delete(pol)
        pv.Delete(reader)

    # Write CSV
    csv_path = os.path.join(output_dir, f"square_samples_l{level}_line.csv")
    with open(csv_path, "w") as f:
        header = ["x"] + [f"sample_{i}" for i in range(len(all_u))]
        if mean_u is not None:
            header.append("mean")
        f.write(",".join(header) + "\n")
        n = len(all_x[0]) if all_x else 0
        for j in range(n):
            row = [f"{all_x[0][j]:.8e}"]
            for i in range(len(all_u)):
                row.append(f"{all_u[i][j]:.8e}")
            if mean_u is not None:
                row.append(f"{mean_u[j]:.8e}")
            f.write(",".join(row) + "\n")
    print(f"Saved CSV: {csv_path}")

    # PNG / PDF via matplotlib
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        for i in range(len(all_u)):
            ax.plot(all_x[i], all_u[i], color="steelblue", alpha=0.15,
                    linewidth=0.8)
        if mean_u is not None:
            ax.plot(mean_x, mean_u, color="red", linewidth=2.5, label="Mean")
            ax.legend(fontsize=12)
        ax.set_xlabel("x", fontsize=12)
        ax.set_ylabel("u(x, 0)", fontsize=12)
        ax.set_title(
            f"MC Samples – square domain (level {level}) along x-axis (y=0)",
            fontsize=13)
        ax.grid(True, alpha=0.3)

        # Shade the two fractional-order regions
        ax.axvspan(bounds[0], 0.0, alpha=0.06, color="blue",
                   label="s=0.55 (x≤0)")
        ax.axvspan(0.0, bounds[1], alpha=0.06, color="orange",
                   label="s=0.9 (x>0)")
        ax.legend(fontsize=10)

        png_path = os.path.join(output_dir,
                    f"square_samples_l{level}_line.png")
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        print(f"Saved PNG: {png_path}")

        pdf_path = os.path.join(output_dir,
                    f"square_samples_l{level}_line.pdf")
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"Saved PDF: {pdf_path}")
        plt.close(fig)
    except ImportError:
        print("matplotlib not available in pvpython, CSV saved only.")

    print(f"Plotted {len(sample_files)} samples" +
          (" + mean." if mean_u is not None else "."))
    return True


def plot_with_matplotlib(sample_files, mean_file, level, output_dir):
    """Fallback: use VTK + matplotlib for standalone plotting."""
    try:
        import vtk
        from vtk.numpy_interface import dataset_adapter as dsa
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("ERROR: Neither ParaView nor VTK+matplotlib available.")
        return False

    # Auto-detect domain bounds from the first sample
    first_reader = vtk.vtkXMLPUnstructuredGridReader()
    first_reader.SetFileName(sample_files[0])
    first_reader.Update()
    bounds = first_reader.GetOutput().GetBounds()

    y_mid = 0.0
    z_mid = 0.5 * (bounds[4] + bounds[5])
    point1 = np.array([bounds[0], y_mid, z_mid])
    point2 = np.array([bounds[1], y_mid, z_mid])
    n_pts = 500

    def extract_line(filepath):
        reader = vtk.vtkXMLPUnstructuredGridReader()
        reader.SetFileName(filepath)
        reader.Update()

        line = vtk.vtkLineSource()
        line.SetPoint1(point1)
        line.SetPoint2(point2)
        line.SetResolution(n_pts)
        line.Update()

        probe = vtk.vtkProbeFilter()
        probe.SetInputConnection(line.GetOutputPort())
        probe.SetSourceData(reader.GetOutput())
        probe.Update()

        data = dsa.WrapDataObject(probe.GetOutput())
        coords = data.Points[:, 0]  # x-coordinates

        pd = probe.GetOutput().GetPointData()
        arr = pd.GetArray(0) if pd.GetNumberOfArrays() > 0 else None
        if arr is None:
            vals = np.zeros(n_pts)
        else:
            vals = np.array([arr.GetValue(j) for j in range(arr.GetNumberOfTuples())])
        return coords, vals

    fig, ax = plt.subplots(figsize=(10, 6))

    for fpath in sample_files:
        x, u = extract_line(fpath)
        ax.plot(x, u, color="steelblue", alpha=0.15, linewidth=0.8)

    if mean_file:
        x_m, u_m = extract_line(mean_file)
        ax.plot(x_m, u_m, color="red", linewidth=2.5, label="Mean")

    ax.axvspan(bounds[0], 0.0, alpha=0.06, color="blue", label="s=0.55 (x≤0)")
    ax.axvspan(0.0, bounds[1], alpha=0.06, color="orange", label="s=0.9 (x>0)")
    ax.legend(fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, 0)")
    ax.set_title(
        f"MC Samples – square domain (level {level}) along x-axis (y=0)")
    ax.grid(True, alpha=0.3)

    png_path = os.path.join(output_dir, f"square_samples_l{level}_line.png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"Saved PNG: {png_path}")

    pdf_path = os.path.join(output_dir, f"square_samples_l{level}_line.pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved PDF: {pdf_path}")
    plt.close(fig)
    return True


def main():
    level = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    build_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "build",
        "tests", "output_results"
    )
    build_dir = os.path.abspath(build_dir)

    print(f"Looking for samples in: {build_dir}")
    print(f"Level: {level}")

    sample_files = find_sample_files(build_dir, level)
    mean_file = find_mean_file(build_dir, level)

    print(f"Found {len(sample_files)} sample file(s)")
    if mean_file:
        print(f"Found mean file: {mean_file}")

    if not sample_files:
        print("No sample files found. Run MPISquareTest.GenerateSamples first.")
        return

    if HAS_PARAVIEW:
        ok = plot_with_paraview(sample_files, mean_file, level, build_dir)
    else:
        ok = plot_with_matplotlib(sample_files, mean_file, level, build_dir)

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
