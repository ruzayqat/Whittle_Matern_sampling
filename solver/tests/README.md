# Test Catalogue — Whittle-Matérn Variable-Order Fractional Diffusion

This document maps every test in the project to its parameter file, runner, and expected output.

## Quick Start

```bash
# Build
cd solver && mkdir -p build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release .. && ninja

# Run all serial unit tests
ctest --output-on-failure

# Run all convergence studies (unified Python runner)
cd ../../
python3 scripts/run_convergence.py --build-dir solver/build all

# List available test suites
python3 scripts/run_convergence.py --list

# Run a specific suite
python3 scripts/run_convergence.py exponential
```

---

## Test Categories

### 1. Unit Tests (Serial)

Binary: `solver/build/tests/tests`

| Test Class | Source File | What It Tests | Param File |
|-----------|------------|---------------|------------|
| `HmatrixInfiniteDomain` | `assembling_test.cc` | BE assembly on disjoint cells | `assembling_test.prm` |
| `IntegralFractionalLaplacianTester` | `constant_order_test.cc` | Constant fractional power assembly | `integral_fractional_laplacian_test.prm` |
| `IntegralFractionalLaplacianVariableTester` | `variable_order_test.cc` | Variable fractional power assembly | `variable_order_test.prm` |
| `VariableKernelBesselTest` | `variable_kernel_test.cc` | Bessel/Gamma kernel numeric stability | `variable_order_test.prm` |
| (quadrature tests) | `quadrature_test.cc` | Duffy/Laguerre quadrature rules | — |
| (KD-tree tests) | `kd_tree_test.cc` | H2OPUS KD-tree spatial indexing | `hmatrix_test.prm` |
| (H-matrix tests) | `hmatrix_test.cc` | H-matrix assembly & compression | `hmatrix_test.prm` |
| `H2Tester` | `h2_variable_order_test.cc` | H-matrix variable-order solver | `h2_variable_order_test.prm` |
| `MGToolsTest` | `mg_tools_test.cc` | Barycentric coords & prolongation | — |

**Run**: `./tests/tests` or `ctest --output-on-failure`

---

### 2. Convergence Studies (MPI)

Binary: `solver/build/tests/mpi-tests`

These tests validate the FEM discretization against known solutions. Each study varies the fractional power $s(x)$ across refinement levels and computes convergence rates.

| Suite | Test Filter | Param File | $s$ Values | Levels | Runner |
|-------|------------|------------|-----------|--------|--------|
| **Exponential** | `MPIConvergenceTest.ExponentialFunctionPlotData` | `mpi_exponential_function_test.prm` | 0.3, 0.5, 0.7 | 0–4 | `scripts/run_convergence.py exponential` |
| **Kappa-zero** | `MPIConvergenceTest.KappaZeroPlotData` | `mpi_kappa_zero_test.prm` | 0.3, 0.5, 0.7 | 0–4 | `scripts/run_convergence.py kappa_zero` |
| **Weak** | `RandomTest.CheckConstOrderWeakConvergence` | `mpi_weak_conv_s{VALUE}_test.prm` | 0.55, 0.75, 0.9 | 0–4 | `scripts/run_convergence.py weak` |
| **Square solution** | `MPISquareTest.SolutionSelfConvergence` | `mpi_spde_square_test.prm` | from prm | 2–6† | `scripts/run_convergence.py square_solution` |
| **MA solution** | `MPIMaTest.SolutionSelfConvergence` | `mpi_ma_test.prm` | from prm | 0–2 | `scripts/run_convergence.py ma_solution` |
| **MA covariance** | `MPIMaTest.CovarianceSelfConvergence` | `mpi_ma_test.prm` | from prm | 0–2 | `scripts/run_convergence.py ma_covariance` |

> † Square solution uses grouped refinement levels (pairs of consecutive levels) with varying MPI core counts.

#### Environment Variables Used by Convergence Tests

| Variable | Meaning | Used By |
|----------|---------|---------|
| `S_VALUE` | Fractional power value (e.g., `0.3`, `0.5`) | Exponential, Kappa-zero, Weak |
| `LEVEL` | Refinement level index (0-based) | All convergence tests |
| `MIN_LEVEL` | Starting level for grouped runs | Square solution |
| `N_SAMPLES` | Monte Carlo sample count | Weak, Square, MA |
| `DAT_FILE` | Output data file path | Square, MA |
| `NP_POLICY` | Space-separated MPI core counts per level | Square solution |

---

### 3. Sample Generation (MPI)

Binary: `solver/build/tests/mpi-tests`

Generate random field realizations and post-process for visualization.

| Suite | Test Filter | Param File | Env Vars | Runner |
|-------|------------|------------|----------|--------|
| **Square samples** | `MPISquareTest.GenerateSamples` | `mpi_spde_square_test.prm` | `LEVEL`, `N_SAMPLES`, `NP` | `scripts/run_convergence.py square_samples` |
| **MA samples** | `MPIMaTest.GenerateSamples` | `mpi_ma_test.prm` | `LEVEL`, `N_SAMPLES`, `NP` | `scripts/run_convergence.py ma_samples` |
| **Concentric samples** | `MPIConcentricTest.GenerateSamples` | `mpi_concentric_test.prm` | `LEVEL`, `N_SAMPLES`, `NP` | notebook / direct `mpirun` |

---

### 4. MPI Unit Tests

Binary: `solver/build/tests/mpi-tests`

| Test | Source File | Param File |
|------|------------|------------|
| `MPIAssemblingTest` | `mpi_assembling_test.cc` | `mpi_assembling_test.prm` |
| (Random vector gen) | `mpi_random_vector_test.cc` | `mpi_random_vector_test.prm` |
| (Covariance) | `mpi_random_test.cc` | `mpi_covariance_test.prm` |

---

## Output Files

All convergence data and plots are organized under `solver/resources/`:

```
solver/resources/
├── tests/                         ← Parameter files (.prm)
│   ├── *.prm                      ← Original parameter files
│   └── used_*.prm                 ← Auto-generated after parsing
├── latex/
│   ├── data/                      ← Convergence data (.dat)
│   │   ├── conv_exponential_s0*.dat
│   │   ├── conv_kappa_zero_s0*.dat
│   │   ├── weak_conv_s0*.dat
│   │   ├── square_sol_conv.dat
│   │   └── ma_*_conv.dat
│   ├── plots/                     ← Generated plots (.pdf, .png)
│   │   ├── conv_exponential_plot.pdf
│   │   ├── conv_kappa_zero_plot.pdf
│   │   └── weak_conv_plot.pdf
│   ├── output_files/              ← VTU/PVTU mesh & solution files
│   ├── *.tex                      ← LaTeX sources for plots/tables
│   └── *.py                       ← Python plotting scripts
└── gmsh/                          ← Mesh generation files
```

---

## Adding a New Test

1. **Add the test source** in `solver/tests/` and update `CMakeLists.txt`
2. **Add parameter file** in `solver/resources/tests/`
3. **Register the suite** in `scripts/convergence_suites.yaml` (if it's a convergence/sampling study)
4. **Run**: `python3 scripts/run_convergence.py --list` to verify it's discoverable

---

## Legacy Bash Scripts

The original bash scripts in `solver/resources/latex/` are preserved for backward compatibility but are superseded by the unified Python runner `scripts/run_convergence.py`. The Python runner provides:

- `--dry-run` to preview commands without executing
- `--list` to show all registered suites
- Consistent error handling and progress reporting
- `--build-dir` to specify build location
