# Notebooks — Whittle-Matérn Variable-Order Fractional Diffusion

Jupyter notebooks for generating Gaussian random field samples and running convergence tests.

## Prerequisites

```bash
# Python packages
pip install numpy scipy matplotlib jupyter vtk

# Build the solver first
cd solver && mkdir -p build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release .. && ninja
```

MPI is required (`openmpi`). On macOS with spack:
```bash
spack load openmpi@5.0.9
```

## Notebook Overview

| Notebook | Purpose | Domain | Samples |
|----------|---------|--------|---------|
| `experiment_b_square_sampling.ipynb` | Piecewise-constant $s(x)$ on square | $[-1,1]^2$ | 300 |
| `experiment_c_concentric_sampling.ipynb` | Curved smoothness interface | Concentric disks $r\le 3$ | 300 |
| `experiment_a_ma_sampling.ipynb` | Land-water geography | Multiply-connected (Gmsh mesh) | 300 |
| `square_variable_order_convergence.ipynb` | Solution self-convergence study | $[-1,1]^2$ | 20 |
| `run_convergence_tests.ipynb` | Unified convergence runner | Various | — |

## Quick Start

### Sampling Notebooks (A, B, C)

Each sampling notebook follows the same workflow:

1. **Cell 1–2**: Setup — imports, project root detection, parameter configuration
2. **Cell 3 (optional)**: Verify the $s(x)$ field visually before launching the solver
3. **Cell 4**: Run the MPI solver (`mpirun -np 4 ./mpi-tests --gtest_filter=...`)
4. **Cell 5**: Read VTU output, plot the ensemble mean and first sample, export to PDF
5. **Cell 5b**: Extract 1D line profiles at fixed $y$-cuts, plot mean ± 1σ and individual traces
6. **Cell 6 (optional)**: Batch parameter sweep (disabled by default)

**Key parameters** to adjust before running:
- `LEVEL`: extra mesh refinements (0–4)
- `N_SAMPLES`: number of samples (300 in paper)
- `NP`: number of MPI processes
- `S_LEFT`/`S_RIGHT` (square), `S_INNER`/`S_OUTER` (concentric), `S_LAND`/`S_WATER` (MA)

### Convergence Notebook

`square_variable_order_convergence.ipynb` computes solution self-convergence rates with regional mass norms. It requires fewer samples ($N = 20$) and runs grouped level pairs.

### Unified Runner

`run_convergence_tests.ipynb` wraps `scripts/run_convergence.py` and drives the 8 test suites defined in `scripts/convergence_suites.yaml`.

## Exporting Line Profile Figures

After running the sampling notebooks, use the standalone script to regenerate line profile figures:

```bash
python3 scripts/export_line_profiles.py
```

This reads VTU data from `build/tests/output_results/` and `solver/build/tests/output_results/` and saves PDF figures to `docs/`.

## VTU Data

Sampling output is written to `output_results/` relative to the test working directory (typically `solver/build/tests/`). Each sample produces one VTU file per MPI rank plus a `.pvtu` parallel metadata file.

To open VTU files in Python:
```python
from export_line_profiles import read_vtu_scalar
x, y, u, name = read_vtu_scalar('path/to/file.vtu')
```

## Expected Outputs

Each sampling notebook produces:
- `docs/experiment_X_*.pdf` — mean field + first sample figure
- Line profile figure (saved via `export_line_profiles.py`)
- `output_results/X_sample_l*_*.vtu` — per-sample VTU files
- `output_results/X_mean_l*_*.vtu` — ensemble mean VTU files
