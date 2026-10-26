# Variable-order Whittle–Matérn fields: solver and experiments

This repository contains the code behind the paper *Simulation and Inference of Gaussian Whittle–Matérn
Fields with Spatially Varying Smoothness*. It solves the variable-order fractional SPDE

$$(\kappa^2-\Delta)^{s(x)}\,u = \mathcal{W}$$

in its integral form with $P_1$ finite elements on unstructured 2D meshes. The near field is assembled with
Duffy-type quadrature, and the far field is compressed as $\mathcal{H}^2$ matrices with H2OPUS, so storage and
matrix–vector products cost $O(N)$. On top of the solver sit the sampling experiments, the convergence
studies, and the likelihood code used for maximum-likelihood estimation.

| Directory | Contents |
|---|---|
| [`solver/`](solver/) | C++ library, executables and tests (deal.II, H2OPUS). Most experiments are Google Test cases in `solver/tests`. |
| [`h2opus/`](h2opus/) | Bundled H2OPUS library (build it first, see below). |
| [`thrust/`](thrust/) | Bundled Thrust headers (needed by H2OPUS on CPUs). |
| [`inverse_problem/mle/`](inverse_problem/mle/) | Likelihood drivers for the synthetic study and the ERA5 application, and the ERA5 data. |
| [`notebooks/`](notebooks/) | Sampling experiments ([`notebooks/README.md`](notebooks/README.md)). |
| [`scripts/`](scripts/) | Figure export for the sampling experiments, convergence runner. |
| `solver/resources/tests/` | Parameter (`.prm`) files read by the tests and drivers. |

## 1. Requirements

The versions below are the ones used for the paper (Linux, x86-64). Newer versions are likely to work, but
have not been tested.

| Package | Version used | Notes |
|---|---|---|
| C++ compiler | GCC 9.4.0 | C++17 |
| MPI | OpenMPI 5.0.3 | the solver and H2OPUS are compiled with `mpicxx`/`mpicc` |
| CMake | ≥ 3.15 | |
| deal.II | **9.6.2** | needs MPI, p4est, Trilinos, GSL, Gmsh and LAPACK (see below) |
| p4est | 2.8 | for deal.II |
| Trilinos | 13.4.1 | for deal.II; see [deal.II's Trilinos notes](https://www.dealii.org/current/external-libs/trilinos.html) |
| GSL | 2.7.1 | Bessel and Gamma functions of the kernel |
| Gmsh SDK | 4.12 (deal.II was configured with 4.8.4) | `libgmsh` and `gmsh.h` (C++ API); meshes are generated at run time |
| Eigen | ≥ 3.3 | dense linear algebra in the likelihood code |
| Google Test | 1.10 (system package) | the experiments run as test cases |
| BLAS/LAPACK | Intel MKL 2024.1 (H2OPUS), OpenBLAS 0.3.26 (deal.II) | H2OPUS's `make.inc` also supports OpenBLAS (not tested here) |
| H2OPUS | bundled in `h2opus/` | built with MPI support |
| Thrust | bundled in `thrust/` | header only |
| Python | 3.8 | `numpy`, `scipy`, `matplotlib`; `gmsh` (pip) for mesh plots; `jupyter`, `vtk` for the notebooks; `xarray`, `netCDF4`, `cdsapi` to download ERA5 |

We installed OpenMPI, Trilinos, p4est, GSL, Gmsh, muParser, Kokkos and OpenBLAS with
[Spack](https://spack.io) and built deal.II 9.6.2 from source against them.

### deal.II

deal.II must be configured with at least the features listed in the table. The configuration used for the
paper (paths shortened):

```bash
cmake -DCMAKE_INSTALL_PREFIX=$HOME/dealii-9.6.2-install \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDEAL_II_WITH_MPI=ON \
      -DDEAL_II_WITH_P4EST=ON    -DP4EST_DIR=<p4est prefix> \
      -DDEAL_II_WITH_TRILINOS=ON -DTRILINOS_DIR=<trilinos prefix> \
      -DDEAL_II_WITH_GSL=ON      -DGSL_DIR=<gsl prefix> \
      -DDEAL_II_WITH_GMSH=ON     -DGMSH_DIR=<gmsh prefix> \
      -DDEAL_II_WITH_LAPACK=ON   -DLAPACK_DIR=<openblas prefix> \
      ../dealii-9.6.2
make -j16 install
```

Our build also enabled PETSc, SLEPc, SUNDIALS, ADOL-C and other optional packages; the code does not use
them. Alternatively, Spack can build deal.II with the required variants:
`spack install dealii@9.6.2 +mpi +p4est +trilinos +gsl +gmsh`.

## 2. Building

### H2OPUS (bundled)

```bash
cd h2opus
cp make.inc.cpu make.inc
```

Edit `make.inc` as follows (this is the configuration used for the paper):

- `H2OPUS_USE_MPI = 1` and `CXX = mpicxx`;
- remove `-fopenmp` from `CXXFLAGS` and `LDFLAGS`;
- comment out `H2OPUS_USE_MKL = 1` (MKL is then used only for BLAS/LAPACK when `MKLROOT` is set);
  without MKL, set `OPENBLAS_DIR` or rely on the system `-llapack -lblas`;
- `THRUST_INCDIR = $(THRUST_DIR)`.

Then build, pointing `THRUST_DIR` at the bundled headers:

```bash
make -j16 THRUST_DIR=$PWD/../thrust      # produces lib/libh2opus.a and lib/libh2opus.so
```

### Solver

CMake finds H2OPUS and Thrust in `../h2opus` and `../thrust`. deal.II is located through `DEAL_II_DIR`.
The Gmsh SDK is found through `GMSH_DIR`, or through the environment variables `GMSH_LIBRARY` and
`GMSH_INCLUDE_DIR`, which name the directories containing `libgmsh.so` and `gmsh.h`. MKL headers are taken
from `$MKLROOT/include` if present.

```bash
cd solver && mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDEAL_II_DIR=$HOME/dealii-9.6.2-install \
      -DGMSH_DIR=<gmsh prefix> ..
make -j16 mpi-tests mpi_main_likelihood
```

Build these two targets explicitly. `make all` currently stops at `tests/quadrature_test.cc`, a serial unit
test that does not compile; none of the experiments need it.

- `build/tests/mpi-tests` runs the convergence studies and the sampling experiments.
- `build/source/mpi_main_likelihood` evaluates the log-likelihood for the inference experiments.

## 3. Running the experiments

### Common settings

The tests take their settings from environment variables (`MIN_LEVEL`, `LEVEL`, `N_SAMPLES`, …) and from
`.prm` files in `solver/resources/tests/`. Run them from a scratch directory, because outputs are written to
the current directory. The number of MPI ranks must be a power of two, since the H2OPUS KD-tree partitioner
requires it.

The paper's runs used one thread per rank and preloaded MKL:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# only if your H2OPUS/BLAS links MKL:
export LD_PRELOAD=$MKLROOT/lib/libmkl_core.so:$MKLROOT/lib/libmkl_gnu_thread.so:$MKLROOT/lib/libmkl_gf_lp64.so
BUILD=<repo>/solver/build
```

Resource figures below are from a 104-core node with 503 GB of memory.

### 3.1 FE-solution convergence on the square (Section 5.1.1, Figure 2(c))

Self-convergence of $e_\ell = \mathbb E[\|u_\ell-Pu_{\ell-1}\|^2_{M_\ell}]^{1/2}$ uses 250 samples and
multigrid-preconditioned CG (`USE_MG=1`). The square $(-2,2)^2$ is meshed quasi-uniformly, from level 1
(545 DoF) to level 5 (131 585 DoF). Level 1 has too few H-matrix leaves for 32 ranks, so levels 2–5 and
levels 1–3 are separate runs.

```bash
# piecewise-constant s (0.75 / 0.9)
SOL_PRM=square_pc_075_090.prm MIN_LEVEL=2 LEVEL=5 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/pc.dat \
  mpirun -np 32 $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergence
SOL_PRM=square_pc_075_090.prm MIN_LEVEL=1 LEVEL=3 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/pc_l13.dat \
  mpirun -np 8  $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergence

# Gaussian s (parameters in mpi_spde_square_bump_test.prm)
MIN_LEVEL=2 LEVEL=5 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/gauss.dat \
  mpirun -np 32 $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergenceBump
MIN_LEVEL=1 LEVEL=3 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/gauss_l13.dat \
  mpirun -np 8  $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergenceBump
```

Each `.dat` file ends with a block `# Consecutive-pair self-convergence` with columns `level ndofs
rms_self_left rms_self_right rms_self_global`. The rate of a level triple is
$\log(e_{\ell-1}/e_\ell)/\log(h_{\ell-1}/h_\ell)$ with $e$ the global column and $h_\ell=N_\ell^{-1/2}$.
The levels 1–3 run gives the triple (1,2,3); the levels 2–5 run gives (2,3,4) and (3,4,5).

- Levels 2–5 on 32 ranks: about 110 GB and 16–20 h.
- Levels 1–3 on 8 ranks: about 6 GB and 3–4 h.

### 3.2 Covariance convergence on the graded two-circle meshes (Section 5.1.2, Figure 2(d))

The discrete covariances $C_\ell = A_\ell^{-1}M_\ell A_\ell^{-\top}$ are formed exactly, with dense linear
algebra over the free DoFs. The meshes are graded towards $\partial\mathcal D$ with $\varsigma = 2.4$ and
refined by $\sqrt 2$ per level (`GRADED_DISK_LEVEL_SCALE=0.5`, bulk size $h_\ell = 0.5\cdot 2^{-\ell/2}$).

```bash
# case s = 0.8 / 0.9 (jump on x1 = 0); use twocircles_a_s24_l128.prm for s = 0.55 / 0.9 (jump on r = 0.5)
GRADED_DISK_LEVEL_SCALE=0.5 MIN_LEVEL=2 MAX_LEVEL=6 DENSE_THREADS=16 \
PRM_FILE=<repo>/solver/resources/tests/twocircles_b_s24_l128.prm DAT_FILE=$PWD/cov.dat \
  mpirun -np 32 $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.CovarianceSelfConvergenceFree > run.log
```

The errors $e_\ell$ are printed as `CovSelfConvFree pair (l-1,l): ... err_global=<e_l>` in `run.log`. The
rate of a level triple is $\log(e_{\ell-1}/e_\ell)/\log(h_{\ell-1}/h_\ell)$. Each case needs about
128 GB at level 6 and takes about 3 h on 32 ranks.

The one-dimensional covariance experiments of Section 5.1.2 were computed with a separate MATLAB
implementation, which is not part of this repository.

### 3.3 Sampling experiments (Section 5.2, Figures 3–9)

Run the notebooks [`experiment_b_square_sampling.ipynb`](notebooks/experiment_b_square_sampling.ipynb),
[`experiment_c_concentric_sampling.ipynb`](notebooks/experiment_c_concentric_sampling.ipynb) and
[`experiment_a_ma_sampling.ipynb`](notebooks/experiment_a_ma_sampling.ipynb). Each notebook writes its
`.prm` file (overwriting `mpi_spde_square_test.prm`, `mpi_concentric_test.prm` or `mpi_ma_test.prm`), runs
the corresponding `GenerateSamples` test (CG without preconditioner) and plots the ensemble mean and the
first sample.

| Experiment | Settings |
|---|---|
| Square | $s$ = 0.55 / 0.9, κ = 0.7, `LEVEL=1`, 4 ranks |
| Concentric disks | $s_{\rm in}$ / $s_{\rm out}$ = 0.55 / 0.9, κ = 0.7, `LEVEL=3`, 16 ranks (3,072 cells, 1,569 DoF) |
| Land–water domain | $s_{\rm land}$ / $s_{\rm water}$ = 0.55 / 0.9, κ = 0.7, `LEVEL=0`, 4 ranks, mesh `ma_domain_fine.vtk` (13,884 cells, 7,071 DoF) |

All three use 300 samples; the random fields depend on the number of ranks. The land–water mesh
`ma_domain_fine.vtk` (also used for the ERA5 fit) has about twice the DoF of `ma_domain.vtk`; it is generated by

```bash
cd solver/resources/gmsh && python3 generate_ma_mesh.py ma_domain_fine.msh 0.675   # mesh sizes x 0.675
```

The line-profile figures come from
[`scripts/export_line_profiles.py`](scripts/export_line_profiles.py) (`export_experiment_a/c(run_dir=..., out_path=...)`
read the output of a given run directory) and the land–water mesh figure from
[`scripts/export_mesh_materialid.py`](scripts/export_mesh_materialid.py); see
[`notebooks/README.md`](notebooks/README.md).

### 3.4 Synthetic validation of the estimation scheme (Supplementary Material, Section S2, Table S1)

[`inverse_problem/mle/nested_profile_mu.py`](inverse_problem/mle/nested_profile_mu.py) implements the nested
scheme. Nelder–Mead runs over the shape parameters $(s,\kappa)$ of the two regions. For each proposal, the
solver writes the observation covariance once, and the two marginal scales $\mu$ are maximized with it. The
driver calls `mpi_main_likelihood` with the settings in `solver/resources/tests/mle_base_nested.prm`.

```bash
cd inverse_problem/mle
python3 nested_profile_mu.py generate                  # data at the true parameters, reference covariance
python3 nested_profile_mu.py replicates 480 20261020   # the n_r = 480 replicates of Table S1
python3 nested_profile_mu.py check work_nested/gen/obs_replicates_nr480.txt   # optional consistency check
python3 nested_profile_mu.py fit   work_nested/gen/obs_replicates_nr480.txt   # 6-10 h with 8 ranks
```

The estimates are written to `work_nested/fit_obs_replicates_nr480/result.json`. Set `NESTED_WORK` to change
the work directory and `MLE_NP` to change the number of MPI ranks (default 8).

### 3.5 ERA5 application (Section 5.3, Table 1, Figure 10)

The observations are July monthly means of ERA5 skin temperature for 1979–2024 ($n_r=46$) at the 195 grid
points of the eastern-Massachusetts box; 72 of them lie inside the domain. They are already in
`inverse_problem/mle/data/` (`obs_coords.txt`, `obs_replicates.txt`, `obs_meta.txt`). To download and
rebuild them (this needs a Copernicus CDS account and `~/.cdsapirc`):

```bash
cd inverse_problem/mle
python3 download_era5_jja.py --variable skin_temperature --months 7 --years $(seq 1979 2024) \
                             --out era5_ma_july_skt_monthly.nc
python3 preprocess_era5_jja.py --era5 era5_ma_july_skt_monthly.nc --var skt --months 7 --outdir data
```

The fit estimates all seven parameters $(s,\kappa,\mu)$ per region plus the nugget $\eta$ jointly by
Nelder–Mead with three restarts. The paper uses the mesh `ma_domain_fine.vtk` (13,884 cells, 7,071 DoF; see
Section 3.3) with the settings in `solver/resources/tests/mle_base_era5_fine.prm`; the three restarts run as
separate jobs, about 49 h each with 16 ranks:

```bash
for r in 0 1 2; do
  MLE_RESTARTS=$r MLE_WORK_DIR=$PWD/work_fine/r$r MLE_RUN_DIR=$PWD/work_fine/r$r/solver MLE_NP=16 \
    nohup python3 mle_synthetic.py fit era5_fine > work_fine_r$r.log 2>&1 &
done    # results in work_fine/r*/mle_result.txt; the estimate is the restart with the largest log-likelihood
```

`python3 mle_synthetic.py fit era5` runs the same fit on the coarser mesh `ma_domain.vtk` (6,872 cells, 3,524 DoF;
settings in `mle_base_era5.prm`, results in `work/`).

[`make_era5_data_figure.py`](inverse_problem/mle/make_era5_data_figure.py) draws Figure 10, and
[`make_nested_domain_figure.py`](inverse_problem/mle/make_nested_domain_figure.py) draws the synthetic domain
figure (Figure S1).

`mle_synthetic.py` and `nested_profile_mu.py` locate the solver through these environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `MLE_SOLVER_DIR` | solver directory | `solver/` of this repository |
| `MLE_BUILD_DIR` | build directory | `$MLE_SOLVER_DIR/build` |
| `MPIRUN` | `mpirun` executable | `mpirun` |
| `MKL_LIB_DIR` | MKL libraries to preload | `/opt/intel/oneapi/mkl/2024.1/lib`, skipped if absent |

## 4. Further documentation

- [`solver/tests/README.md`](solver/tests/README.md) catalogues all tests and their environment variables.
- [`notebooks/README.md`](notebooks/README.md) covers the sampling notebooks and the VTU output.
- [`h2opus/INSTALL`](h2opus/INSTALL) gives the H2OPUS build options.
