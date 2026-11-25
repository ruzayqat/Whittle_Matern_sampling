# AGENTS.md — Whittle-Matérn Variable-Order Fractional Diffusion

Solver for variable-order fractional Laplacian PDEs with H-matrix acceleration, used for Whittle-Matérn random field sampling.

## Build

```bash
cd solver && mkdir -p build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release ..
ninja
```

Requires: deal.II ≥ 9.4.0, H2OPUS, Thrust, Gmsh, Eigen3, GSL, GTest, MPI.

## Test

```bash
cd solver/build
ctest --output-on-failure                    # all tests
./tests/tests                                # serial unit tests
mpirun -np 4 ./tests/mpi-tests              # MPI convergence/SPDE tests
./tests/mpi-tests --gtest_filter="MPISquareTest.*"  # filter by test name
```

MPI tests use **environment variables** (not CLI args) for parameterization: `MIN_LEVEL`, `LEVEL`, `N_SAMPLES`, `S_VALUE`, `DAT_FILE`. Tests read them via `std::getenv()`.

### Convergence studies (unified Python runner)

```bash
python3 scripts/run_convergence.py --list                 # list all suites
python3 scripts/run_convergence.py exponential            # run one suite
python3 scripts/run_convergence.py --dry-run kappa_zero   # preview commands
python3 scripts/run_convergence.py all                    # run everything
```

Suite config: [scripts/convergence_suites.yaml](scripts/convergence_suites.yaml)
Full test catalogue: [solver/tests/README.md](solver/tests/README.md)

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
   │ variable_kernel  │  ← Matérn kernel + Bessel/Gamma (GSL)
   │ be_integration   │  ← Duffy quadrature, singular integrals
   └─────────────────┘
```

- **Near-field**: Galerkin boundary element assembly with modified Duffy quadrature (`local_assembler.cc`)
- **Far-field**: H-matrix compression via H2OPUS (`h2opus_wrappers.h`)
- **Solver**: Geometric multigrid with Gauss-Seidel smoother + UMFPACK coarse solver
- **Domain**: MPI-distributed triangulations via deal.II `parallel::distributed::Triangulation`

Full project exploration: [solver/ directory structure, headers, and test inventory](solver/)

## Key Conventions

- **Namespace**: `FDAssembler` (fractional diffusion assembler)
- **C++ standard**: C++17 with deal.II idioms (`Point<dim>`, `Tensor<2,dim>`, `DoFHandler`)
- **Formatting**: `clang-format` before commits
- **Parameters**: Hierarchical config via `TestParameters<dim>` parsed from `.prm` files; fractional power $s(x)$ as `dealii::Functions::ParsedFunction`
- **Spatial dimension**: `dim=2` (triangles), with `dim`-templated code ready for 3D

## Important Patterns & Pitfalls

### deal.II `user_index` transfer
`create_description_from_triangulation_in_groups` does **not** preserve cell `user_index`. You must manually serialize before and restore after distributed triangulation creation. See [repo memory](memories/repo/dealii_user_index_transfer.md).

### Convergence test orchestration
Bash scripts in `solver/resources/latex/` run parameterized MPI test groups. They group refinement levels by MPI core count to avoid matrix reassembly. Tests write `.dat` files with header-commented data rows. See [repo memory](memories/repo/convergence_test_orchestration.md).

### Kernel numerical stability
- `besselk_modified()` uses asymptotic forms for $z \le 10^{-4}$ and $z > 5 \times 10^4$
- Near $s \to 1$, Duffy quadrature weights may underflow to 0 in double precision
- Identical-panel near-field coupling should use weighted split kernel in log-space to avoid overflow/underflow
- `gsl_sf_gamma(-power)` has poles at $s = 0, 1, 2, \ldots$
See [repo memory](memories/repo/variable_kernel_testing_notes.md).

### Test parameter initialization
`TestParameters<dim>::initialize()` without an explicit file path can throw — always pass a path to a `.prm` file from `solver/resources/tests/`.

## Documentation Links

- Mathematical formulation: `notes/new_form.tex` (local copy only; not in the git repository)
- LaTeX convergence scripts guide: [solver/resources/latex/README.md](solver/resources/latex/README.md)
- H2OPUS library: [h2opus/README.md](h2opus/README.md)
- Thrust library: [thrust/README.md](thrust/README.md)
