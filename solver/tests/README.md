# Tests of the solver

Two Google Test programs are built from this folder:

* `tests`: serial unit tests of the assembly, the quadrature rules, the kernel and the hierarchical matrices;
* `mpi-tests`: MPI tests, including the convergence and sampling experiments of Sections 5.1 and 5.2.1 of the
  paper.

```bash
cd solver/build
make -j16 tests mpi-tests
ctest --output-on-failure                      # unit tests
mpirun -np 4 ./tests/mpi-tests                 # all MPI tests
./tests/mpi-tests --gtest_filter="MPISquareTest.*"
```

The parameter files are in [`../resources/tests/`](../resources/tests/). A test reads its parameter file and
writes the parsed values to `used_<name>.prm` in the same folder.

## Experiments of the paper

Each experiment is a test case of `mpi-tests`, configured by environment variables. The notebook
[`../../reproduce/01_sec5_1_convergence.ipynb`](../../reproduce/01_sec5_1_convergence.ipynb) gives the complete
commands for Fig. 2, and [`../../reproduce/02_sec5_2_sampling.ipynb`](../../reproduce/02_sec5_2_sampling.ipynb)
those for Figs. 3 and S2.

| Test case | Parameter file | Paper |
|---|---|---|
| `MPISquareTest.SolutionSelfConvergence` | `square_pc_075_090.prm` (set by `SOL_PRM`) | Fig. 2, solution convergence |
| `MPISquareTest.CovarianceSelfConvergenceFree` | `twocircles_a_s24_l128.prm`, `twocircles_b_s24_l128.prm` (set by `PRM_FILE`) | Fig. 2, covariance convergence |
| `MPISquareTest.GenerateSamples` | `experiment_b_square_sampling.prm` | Section 5.2.1, Figs. 3, S2 |

| Variable | Meaning |
|---|---|
| `MIN_LEVEL`, `LEVEL` / `MAX_LEVEL` | coarsest and finest refinement level |
| `N_SAMPLES` | number of Monte Carlo samples |
| `USE_MG` | 1: multigrid-preconditioned conjugate gradients |
| `DAT_FILE` | output file of the errors |
| `SOL_PRM`, `PRM_FILE` | parameter file (name in `resources/tests/`, or a path) |

The white noise is seeded with $42 + 123456789\,r$ on MPI rank $r$, so the samples depend on the number of
ranks.

## Other tests

| Program | Test | Source | Parameter file |
|---|---|---|---|
| `tests` | assembly on disjoint cells | `assembling_test.cc` | `assembling_test.prm`, `preconditioner.prm` |
| `tests` | constant fractional power | `constant_order_test.cc` | `integral_fractional_laplacian_test.prm` |
| `tests` | variable fractional power | `variable_order_test.cc` | `variable_order_test.prm` |
| `tests` | Bessel and Gamma functions of the kernel | `variable_kernel_test.cc` | `variable_order_test.prm` |
| `tests` | Duffy quadrature | `quadrature_test.cc` | — |
| `tests` | KD tree and $\mathcal H$ matrix | `kd_tree_test.cc`, `hmatrix_test.cc` | `hmatrix_test.prm` |
| `tests` | $\mathcal H^2$ variable-order operator | `h2_variable_order_test.cc` | `h2_variable_order_test.prm` |
| `tests` | multigrid transfer | `mg_tools_test.cc` | — |
| `mpi-tests` | finite element convergence for known solutions | `mpi_convergence_test.cc` | `mpi_exponential_function_test.prm`, `mpi_kappa_zero*_test.prm` |
| `mpi-tests` | weak convergence and random fields | `mpi_random_test.cc` | `mpi_weak_conv_s*_test.prm`, `mpi_random_*.prm`, `mpi_covariance_test.prm` |
| `mpi-tests` | land--water and concentric domains | `mpi_ma_test.cc`, `mpi_concentric_test.cc` | `mpi_ma_test.prm`, `mpi_concentric_test.prm` |
| `mpi-tests` | distributed assembly | `mpi_assembling_test.cc` | `mpi_assembling_test.prm` |
| `mpi-tests` | random vectors | `mpi_random_vector_test.cc` | `mpi_random_vector_test.prm` |
