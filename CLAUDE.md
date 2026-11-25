# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Solver for **variable-order fractional Laplacian PDEs** with H-matrix acceleration, used for **Whittle-Matérn Gaussian random field sampling.** The PDE is:

$$(-\Delta)^{s(x)} u(x) = \mathcal{W}(x)$$

where $s(x) \in (0,1)$ is a spatially-varying fractional power and $\mathcal{W}$ is Gaussian white noise.

## Build

```bash
cd solver && mkdir -p build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release ..
ninja
```

**Dependencies**: deal.II ≥ 9.4.0, H2OPUS, Thrust, Gmsh, Eigen3, GSL, GTest, MPI, MKL (optional — see stubs below).

**Formatting**: `ninja indent` (clang-format, deal.II style from [solver/.clang-format](solver/.clang-format)).

## Test

```bash
cd solver/build
ctest --output-on-failure                     # all tests
./tests/tests                                 # serial unit tests
mpirun -np 4 ./tests/mpi-tests               # MPI tests
./tests/mpi-tests --gtest_filter="MPISquareTest.*"   # filter by name
```

### Convergence studies (unified Python runner)

```bash
python3 scripts/run_convergence.py --list                 # list suites
python3 scripts/run_convergence.py exponential            # run one suite
python3 scripts/run_convergence.py --dry-run kappa_zero   # preview commands
python3 scripts/run_convergence.py all                    # run everything
```

Suite config in [scripts/convergence_suites.yaml](scripts/convergence_suites.yaml). Full test catalogue: [solver/tests/README.md](solver/tests/README.md).

### MPI test parameterization

MPI tests use **environment variables**, not CLI args: `MIN_LEVEL`, `LEVEL`, `N_SAMPLES`, `S_VALUE`, `DAT_FILE`. Tests read them via `std::getenv()`.

## Architecture

```
                 ┌──────────────────────────┐
                 │   mpi_variable_order.h    │  ← Main MPI solver class
                 └────────────┬─────────────┘
            ┌─────────────────┼─────────────────┐
   ┌────────▼────────┐  ┌─────▼──────┐  ┌───────▼────────┐
   │ local_assembler │  │ h2opus_    │  │ spde_utilities  │
   │ (near-field BE) │  │ wrappers   │  │ (random samples) │
   └────────┬────────┘  │ (far-field)│  └────────────────┘
   ┌────────▼────────┐  └────────────┘
   │ variable_kernel  │  ← Matérn kernel with Bessel Kν (GSL)
   │ be_integration   │  ← Duffy quadrature, singular integrals
   └─────────────────┘
```

- **Near-field**: Galerkin boundary element assembly with modified Duffy quadrature ([local_assembler.cc](solver/source/local_assembler.cc))
- **Far-field**: H-matrix compression via H2OPUS ([h2opus_wrappers.h](solver/include/FractionalVO/h2opus_wrappers.h))
- **Solver**: Geometric multigrid with Gauss-Seidel smoother + UMFPACK coarse solver
- **Domain**: MPI-distributed triangulations via deal.II `parallel::distributed::Triangulation`
- **Fractional power**: Spatially-varying $s(x)$ via `dealii::Functions::ParsedFunction`, supporting per-user-index overrides for material interfaces

### Domain types

Supported via `TestParameters::TriangulationParameters::domain_type`:
- **square** — unit square
- **disk** — unit disk
- **cube** — unit cube (3D)
- **concentric** — two concentric disks with buffer region
- **ma** — multiply-connected domain from VTK mesh file
- **ellipse** — elliptic inclusion (uses `EllipticProblemParameters`)

### Main executables (in [solver/source/](solver/source/))

| Executable | Purpose |
|---|---|
| `mpi_main_square` | General-purpose solver (most domains) |
| `mpi_main_ellipse` | Elliptic inclusion problems |
| `mpi_main_triangulation` | Mesh generation only |
| `mpi_main_assembling` | Assembly-only, no solve |

## Key Conventions

- **Namespace**: `FDAssembler` (fractional diffusion assembler)
- **C++ standard**: C++17 with deal.II idioms (`Point<dim>`, `Tensor<2,dim>`, `DoFHandler`)
- **Spatial dimension**: `dim=2` in practice; library code is `dim`-templated
- **Parameters**: Hierarchical via `TestParameters<dim>` parsed from `.prm` files; defined in [parameter.h](solver/include/FractionalVO/parameter.h)
- **Resources**: `.prm` files in [solver/resources/tests/](solver/resources/tests/); auto-generated `used_*.prm` files capture parsed output
- **MKL/OpenMP stubs**: [mkl_stub.h](solver/include/mkl_stub.h) and [omp_stub.h](solver/include/omp_stub.h) provide no-op fallbacks when MKL or OpenMP are unavailable

## Important Pitfalls

### deal.II `user_index` transfer
`create_description_from_triangulation_in_groups` does **not** preserve cell `user_index`. You must manually serialize before and restore after distributed triangulation creation.

### Kernel numerical stability
- `besselk_modified()` in [variable_kernel.h](solver/include/FractionalVO/variable_kernel.h) uses asymptotic forms for $z \le 10^{-4}$ and $z > 5 \times 10^4$
- Near $s \to 1$, Duffy quadrature weights may underflow to 0 in double precision
- Identical-panel near-field coupling should use weighted split kernel in log-space
- `gsl_sf_gamma(-power)` has poles at $s = 0, 1, 2, \ldots$

### Test parameter initialization
`TestParameters<dim>::initialize()` without an explicit file path can throw — always pass a path to a `.prm` file from `solver/resources/tests/`.

## Documentation

- Mathematical formulation: `notes/new_form.tex` (local copy only; not in the git repository)
- Test catalogue: [solver/tests/README.md](solver/tests/README.md)
- LaTeX/bash convergence scripts: [solver/resources/latex/README.md](solver/resources/latex/README.md)
- Experiment plan: `docs/simulation_experiment_plan.pdf` (local copy only; not in the git repository)
- Jupyter notebooks: [notebooks/](notebooks/) (run convergence, visualize samples)
- H2OPUS library: [h2opus/README.md](h2opus/README.md), [h2opus/INSTALL](h2opus/INSTALL)
