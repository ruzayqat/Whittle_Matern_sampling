# Whittle–Matérn fields with spatially varying smoothness: solver, sampling and inference

This repository holds the code behind the paper *Simulation and Inference of Gaussian Whittle–Matérn Fields
with Spatially Varying Smoothness* and its Supplementary Material. The code does three things:

1. **Discretization.** It solves the variable-order fractional SPDE

   $$(\kappa(x)^2-\Delta)^{s(x)} u = (1/\mu(x)) \mathcal{W}\quad\text{in } \mathcal{D},\qquad u=0 \text{ outside } \mathcal{D},$$

   in its integral (hypersingular) form, with $P_1$ finite elements on unstructured 2D triangulations of a
   computational domain $\mathcal{G}\supset\mathcal{D}$. The smoothness $s$, the inverse range $\kappa$ and the
   scale $\mu$ can differ between the regions of a mesh (cell `user_index` / VTK `MaterialID`). In 2D the
   Matérn smoothness is $\nu = 2s-1$, so $s\in(1/2,1)$. The near field is assembled with Duffy-type
   quadrature. The far field is either compressed as an $\mathcal{H}^2$ matrix with H2OPUS, at linear storage
   and matrix–vector cost, or assembled directly with the kernel of each pair of regions.
2. **Sampling.** It draws samples $\mathbf u = \underline A^{-1}\underline M^{1/2}\xi$, either by
   multigrid/CG solves (the convergence studies and the square-domain sampling) or by a dense Cholesky
   factorization of $\underline A$ (the region-aware sampling of Sections 5.2.2–5.3).
3. **Likelihood-based inference.** It evaluates the Gaussian log-likelihood of noisy observations
   $y = D H_o\mathbf u + \mathbf e$ with tile low-rank (TLR) Cholesky factorizations of $\underline A$ and of
   the posterior precision ($\underline Q=\underline A\underline M^{-1}\underline A$ built by Algorithm 1 of
   the paper). A nested maximum-likelihood search runs over the shape parameters $(s_r,\kappa_r)$ outside and
   the scales and nugget inside.

Every figure and table of the paper is mapped to its script, inputs and cluster job in
[Section 7](#7-reproducing-the-paper). Notebooks that redraw them are in [`reproduce/`](reproduce/).

**Contents**

1. [Repository layout](#1-repository-layout)
2. [Dependencies](#2-dependencies)
3. [Building](#3-building) — [laptop or workstation](#31-laptop-or-workstation), [Slurm cluster](#32-slurm-cluster), [Python](#33-python-environments)
4. [Running](#4-running) — [tests and convergence runner](#41-tests-and-the-convergence-runner), [executables](#42-executables), [TLR likelihood server and driver](#43-tlr-likelihood-server-and-mle-driver), [legacy likelihood route](#44-legacy-likelihood-route)
5. [Data](#5-data)
6. [Far-field assembly routes](#6-far-field-assembly-routes-of-the-tlr-server)
7. [Reproducing the paper](#7-reproducing-the-paper)
8. [Known gaps](#8-known-gaps)
9. [Further documentation](#9-further-documentation)

---

## 1. Repository layout

| Path | Contents |
|---|---|
| [`solver/`](solver/) | C++17 library and executables built on deal.II and H2OPUS (namespace `FDAssembler`). |
| `solver/include/FractionalVO/`, `solver/source/` | Headers and sources. `mpi_variable_order.*` is the MPI solver class; `local_assembler.cc` and `be_integration.cc` hold the near field (Duffy quadrature); `h2opus_wrappers.*` the $\mathcal{H}^2$ far field; `variable_kernel.*` the Matérn-type kernel (Bessel $K_\nu$, GSL); `spde_utilities.cc` the random samples; `tlr_likelihood.*`, `tlr_cholesky.*` and `tlr_kernels.*` the TLR likelihood; `mpi_main_*.cc` the executables. |
| `solver/tests/` | Google Test cases. Most experiments run as MPI test cases, see [`solver/tests/README.md`](solver/tests/README.md). |
| `solver/resources/tests/` | Parameter (`.prm`) files read by the tests, the executables and the drivers. |
| `solver/resources/gmsh/` | Mesh generators and meshes: `generate_ma_mesh.py` builds the land–water meshes `ma_domain.vtk` and `ma_domain_fine.vtk`. |
| `solver/resources/latex/`, `solver/resources/python/` | Older convergence scripts (bash, LaTeX, ParaView). They are superseded by `scripts/run_convergence.py`. |
| [`h2opus/`](h2opus/) | Bundled H2OPUS (hierarchical matrices, MPI). Build it first. |
| [`thrust/`](thrust/) | Bundled Thrust headers, needed by H2OPUS on CPUs. |
| [`inverse_problem/era5_large/`](inverse_problem/era5_large/) | TLR maximum-likelihood driver `tlr_mle_driver.py`, and the pipeline of the continental ERA5 experiment (Section 5.3.2): download, domain and mesh, data-driven regions, Helmert contrasts, figures. |
| [`inverse_problem/rerun_old/`](inverse_problem/rerun_old/) | Inputs and figures of the region-aware re-runs of Sections 5.2.2, 5.2.3, 5.3.1 and Supplement S2. |
| [`inverse_problem/mle/`](inverse_problem/mle/) | Coastal ERA5 data (`data/`, two NetCDF files), their download and preprocessing scripts, the figure scripts of Fig. S1 and Fig. S6, and the legacy likelihood drivers `mle_synthetic.py` and `nested_profile_mu.py`. |
| `inverse_problem/*.py` | Earliest prototype of the inverse problem (`mle_inverse.py`, `generate_synthetic.py`, …). Not used for the paper. |
| [`blanca/`](blanca/) | Slurm job scripts: environment (`env.sh`), builds, fits, sampling, figures ([`blanca/README.md`](blanca/README.md)). They were written on CU Boulder CURC, hence the folder name and the `_alpine` suffixes, but name no account, partition or user path. |
| [`scripts/`](scripts/) | Convergence runner (`run_convergence.py`, suites in `convergence_suites.yaml`) and the figure exporters of the sampling experiments (`export_mean_sample.py`, `export_line_profiles.py`, `export_mesh_materialid.py`). |
| [`notebooks/`](notebooks/) | Original sampling and convergence notebooks; they run the solver ([`notebooks/README.md`](notebooks/README.md)). |
| [`reproduce/`](reproduce/) | JupyterLab notebooks that redraw the paper's figures and tables from saved results, one per paper section, with an environment file ([`reproduce/README.md`](reproduce/README.md)). |
| `*.msh`, `grid_*.vtk` (top level) | Small test meshes. |

## 2. Dependencies

The versions below were used for the paper. Newer versions probably work but have not been tested.

| Package | Paper workstation (Linux, x86-64) | CURC Alpine (`blanca/env.sh`) | Notes |
|---|---|---|---|
| C++ compiler | GCC 9.4.0 | `gcc/11.2.0` | C++17 |
| MPI | OpenMPI 5.0.3 | `openmpi/4.1.1` | the solver and H2OPUS are compiled with `mpicxx`/`mpicc` |
| CMake | ≥ 3.15 | `cmake/3.27.7` | |
| deal.II | **9.6.2** | 9.6.2, built by `blanca/build_deps.sh` | needs MPI, p4est, Trilinos, GSL, Gmsh, muParser, LAPACK |
| p4est | 2.8 | 2.8.6 | for deal.II |
| Trilinos | 13.4.1 | 13.4.1 (Epetra stack only) | for deal.II |
| GSL | 2.7.1 | `gsl/2.7` | Bessel and Gamma functions of the kernel |
| Gmsh SDK | 4.12 | 4.12.2 (binary SDK) | `libgmsh` and `gmsh.h`; meshes are generated at run time |
| Eigen | ≥ 3.3 | `eigen/3.4.0` | dense linear algebra of the likelihood code |
| Google Test | 1.10 | 1.14.0 | the experiments run as test cases |
| BLAS/LAPACK | MKL 2024.1 (H2OPUS), OpenBLAS 0.3.26 (deal.II) | `mkl/2022.0.2` everywhere | the TLR likelihood server has only been run with MKL |
| H2OPUS, Thrust | bundled | bundled | H2OPUS built with MPI |
| Python | 3.8 | 3.10.2 (`$WM_SW/pyenv`) | see [Section 3.3](#33-python-environments) |

On the workstation, OpenMPI, Trilinos, p4est, GSL, Gmsh, muParser, Kokkos and OpenBLAS came from
[Spack](https://spack.io), and deal.II 9.6.2 was built from source against them. A minimal deal.II
configuration (paths shortened):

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

Spack can also build it: `spack install dealii@9.6.2 +mpi +p4est +trilinos +gsl +gmsh`. The full
configuration used on CURC, with every optional package switched off, is in
[`blanca/build_deps.sh`](blanca/build_deps.sh).

## 3. Building

### 3.1 Laptop or workstation

**H2OPUS.** Copy the CPU template and edit it:

```bash
cd h2opus
cp make.inc.cpu make.inc
```

- set `H2OPUS_USE_MPI = 1` and `CXX = mpicxx`;
- with MKL, keep `H2OPUS_USE_MKL = 1` (as in `make.inc.blanca`); without it, set `OPENBLAS_DIR` or rely on
  `-llapack -lblas`;
- set `THRUST_INCDIR = $(THRUST_DIR)`.

[`h2opus/make.inc.blanca`](h2opus/make.inc.blanca) is the configuration used on CURC (MPI, OpenMP, MKL,
`-march=x86-64-v3`). Build with

```bash
make -j16 THRUST_DIR=$PWD/../thrust      # -> lib/libh2opus.a, lib/libh2opus.so
```

**Solver.** CMake looks for H2OPUS and Thrust in `../h2opus` and `../thrust` and for deal.II through
`DEAL_II_DIR`. It finds the Gmsh SDK through `GMSH_DIR`, or through `GMSH_LIBRARY` and `GMSH_INCLUDE_DIR` (the
directories with `libgmsh.so` and `gmsh.h`). MKL headers are taken from `$MKLROOT/include` if present;
otherwise [`mkl_stub.h`](solver/include/mkl_stub.h) and [`omp_stub.h`](solver/include/omp_stub.h) stand in.

```bash
cd solver && mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDEAL_II_DIR=$HOME/dealii-9.6.2-install -DGMSH_DIR=<gmsh prefix> \
      -DCMAKE_CXX_FLAGS="-fopenmp" ..
make -j16 mpi-tests mpi_main_likelihood mpi_main_tlr_mle
```

Build the targets explicitly: `make all` stops at `tests/quadrature_test.cc`, a serial unit test that does not
compile and that no experiment needs. On macOS the collaborators used Spack's `openmpi@5.0.9` (see the first
cells of the notebooks in `notebooks/`).

### 3.2 Slurm cluster

The job scripts in [`blanca/`](blanca/) were written on CU Boulder Research Computing (CURC) but name no
account, partition, node or user path ([`blanca/README.md`](blanca/README.md)). Each one sources
[`blanca/env.sh`](blanca/env.sh), which loads the environment modules in `WM_MODULES` (default: the CURC names
`gcc/11.2.0 openmpi/4.1.1 mkl/2022.0.2 gsl/2.7 cmake/3.27.7 eigen/3.4.0`; empty = none) and defines the folders.
Set any of them before submitting to change it:

| Variable | Default | Meaning |
|---|---|---|
| `WM_REPO` | the submission directory | this repository: submit from its root (`sbatch blanca/<script>.sh …`) or export it |
| `WM_ROOT` | the repository's parent | project folder |
| `WM_SW` | `$WM_ROOT/sw` | dependencies, Python environment, build logs |
| `WM_DATA` | `$WM_ROOT/data` | ERA5 files, meshes, region labels |
| `WM_RUNS` | `$WM_ROOT/runs` | fits and sampling runs |
| `WM_SCRATCH` | `$SCRATCH/whittle_matern_runs`, else `/scratch/alpine/$USER/whittle_matern_runs`, else `$WM_ROOT/scratch` | benchmarks and validation runs |
| `PYENV` | `$WM_SW/pyenv` | Python environment of the drivers |

The `#SBATCH` headers request only resources (nodes, tasks, CPUs per task, memory, time; `--exclusive
--mem=0` asks for one whole node). The log goes to `<job name>_<job id>.log` in the submission directory.
Pass account, partition and QoS on the command line, or set `SBATCH_ACCOUNT`, `SBATCH_PARTITION` and
`SBATCH_QOS`. On CURC Alpine, for example:

| Job class | Scripts | Flags on CURC Alpine |
|---|---|---|
| heavy: one exclusive 64-core node | the `*_alpine.sh` fits, evaluations, sampling runs and checks | `-A <account> -p amem --qos=mem-normal` (`--qos=mem-long` up to 7 days) |
| light | `prep_c8.sh`, `regions_*`, `month_contrast.sh`, `figure_*`, `inverse_problem/era5_large/download_era5_rda.sh` | `-A <account> -p acompile --qos=compile` |
| builds | `build_deps.sh`, `build_solver.sh`, `build_solver_alpine.sh` | `-A <account> -p acpu --qos=cpu-normal` |

[`blanca/README.md`](blanca/README.md) lists every script with its resources. The heavy scripts run 32 MPI ranks ×
2 threads; on nodes with another core count, change `--ntasks`, `--cpus-per-task` and the scripts' `NP` and
`--threads` values. The older 96-thread variants (`run_mle_c8.sh`, `run_mle_g9_u16.sh`, `final_eval_u16.sh`, …)
need nodes with at least 96 cores. Modules are often unavailable on login nodes,
so do every build inside a job. Setup, once:

1. **Dependencies.** Put the source tarballs (`googletest-1.14.0.tar.gz`, `gmsh-4.12.2-Linux64-sdk.tgz`,
   `muparser-2.3.4.tar.gz`, `p4est-2.8.6.tar.gz`, `trilinos-13.4.1.tar.gz`, `dealii-9.6.2.tar.gz`) in
   `$WM_SW/src`, then run [`blanca/build_deps.sh`](blanca/build_deps.sh): `sbatch -A <account> -p <partition>
   blanca/build_deps.sh`. It builds into `$WM_SW` and skips finished steps.
2. **Python environment**: `bash blanca/setup_pyenv.sh` creates `$PYENV` with numpy, scipy, matplotlib,
   xarray, netCDF4, h5netcdf, gmsh, Py-BOBYQA and pyyaml.
3. **H2OPUS**: inside a job, `cd h2opus && cp make.inc.blanca make.inc && make -j32 THRUST_DIR=$WM_REPO/thrust`.
   [`blanca/build_solver.sh`](blanca/build_solver.sh) does this and then builds `mpi-tests` and
   `mpi_main_likelihood` into `solver/build`.
4. **TLR likelihood server**:

   ```bash
   sbatch blanca/build_solver_alpine.sh                                   # -> solver/build_alpine/source/mpi_main_tlr_mle
   BUILD_DIR=build_mine MAKE_NP=32 sbatch blanca/build_solver_alpine.sh   # another build directory
   ```

   The script configures a new build directory once (CMake cache) and builds only `mpi_main_tlr_mle`. Do not
   rebuild a build directory that running jobs use; `blanca/sample_alpine.sh` updates `solver/build_alpine`
   itself, under a lock directory.
5. **AMD nodes.** On AMD EPYC, MKL takes a slow generic code path. The heavy scripts preload a one-line shim
   before MKL, `TLR_PRELOAD_FIRST` (default `$WM_SW/fakeintel/libfakeintel.so`; set it empty on Intel nodes):

   ```c
   int mkl_serv_intel_cpu_true(void) { return 1; }   /* gcc -shared -fPIC -o libfakeintel.so fakeintel.c */
   ```

The paper's production jobs ran on exclusive 64-core AMD EPYC nodes with 1 TB of memory (CURC Alpine `amem`).

### 3.3 Python environments

- **Drivers on CURC**: `$WM_SW/pyenv` from [`blanca/setup_pyenv.sh`](blanca/setup_pyenv.sh). It has numpy
  2.2, scipy 1.15, matplotlib 3.10, xarray, netCDF4 and Py-BOBYQA, but no Jupyter.
- **Reproduction notebooks**: [`reproduce/environment.yml`](reproduce/environment.yml) (conda/mamba) or
  [`reproduce/requirements.txt`](reproduce/requirements.txt) (pip), see [`reproduce/README.md`](reproduce/README.md).
- **ERA5 downloads from the Copernicus CDS** (coastal data only): `cdsapi` and a `~/.cdsapirc`.

## 4. Running

### 4.1 Tests and the convergence runner

```bash
cd solver/build
ctest --output-on-failure                              # serial unit tests
mpirun -np 4 ./tests/mpi-tests                         # all MPI tests
./tests/mpi-tests --gtest_filter="MPISquareTest.*"     # select by name
```

MPI tests take their settings from **environment variables** (`MIN_LEVEL`, `LEVEL`, `MAX_LEVEL`,
`N_SAMPLES`, `S_VALUE`, `DAT_FILE`, `USE_MG`, `SOL_PRM`, `PRM_FILE`, …) and from `.prm` files in
`solver/resources/tests/`. Run them from a scratch directory, because outputs go to the current directory.
The number of MPI ranks must be a power of two (H2OPUS KD-tree partitioner). The paper's runs used one thread
per rank (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`), with MKL preloaded when H2OPUS links it.

The convergence runner wraps the suites of [`scripts/convergence_suites.yaml`](scripts/convergence_suites.yaml)
(`exponential`, `kappa_zero`, `weak`, `square_solution`, `ma_solution`, `ma_covariance`, `square_samples`,
`ma_samples`, `square_covariance_graded`):

```bash
python3 scripts/run_convergence.py --list
python3 scripts/run_convergence.py --dry-run square_solution     # print the commands only
python3 scripts/run_convergence.py --build-dir solver/build exponential
python3 scripts/run_convergence.py --category convergence
```

The runs behind Fig. 2 used the `mpi-tests` commands in [Section 7.2](#72-section-51-convergence-figure-2)
directly. [`solver/tests/README.md`](solver/tests/README.md) catalogues all test cases and their variables.

### 4.2 Executables

| Executable | Purpose | Input |
|---|---|---|
| `tests/mpi-tests` | convergence studies and sampling experiments (Google Test) | env variables + `.prm` |
| `source/mpi_main_tlr_mle` | persistent TLR likelihood server of Sections 4 and 5.3 ([Section 4.3](#43-tlr-likelihood-server-and-mle-driver)) | `.prm` + work directory + `--key=value` options |
| `source/mpi_main_likelihood` | legacy log-likelihood evaluation, one call per parameter value ([Section 4.4](#44-legacy-likelihood-route)) | `.prm` |
| `source/mpi_main_covariance` | covariance of the observations $P\underline A^{-1}\underline M\underline A^{-1}P^\top$ | `.prm` |
| `source/mpi_main_square`, `mpi_main_ellipse`, `mpi_main_triangulation`, `mpi_main_assembling` | general solve, elliptic inclusion, mesh generation only, assembly only | fixed `.prm` (`mpi_main_cube.prm`, `mpi_main_elliptic.prm`) |

### 4.3 TLR likelihood server and MLE driver

The likelihood of Sections 4 and 5.3 is evaluated by a C++ MPI **server**, `mpi_main_tlr_mle`
([`solver/source/mpi_main_tlr_mle.cc`](solver/source/mpi_main_tlr_mle.cc)), driven by the Python **client**
[`inverse_problem/era5_large/tlr_mle_driver.py`](inverse_problem/era5_large/tlr_mle_driver.py). The server
keeps the mesh, the observation operator and the data in memory. The driver writes requests `cmd_<id>.txt`
into the work directory and reads the answers `res_<id>.txt`. Two request types:

- **outer**$(\theta_s)$, $\theta_s=(s_r,\kappa_r)_r$: assemble $\underline A$, compress and factorize it
  (TLR Cholesky, $\log\det\underline A$), and build TLR($\underline Q$) by Algorithm 1. This is the expensive
  step, done once per $\theta_s$.
- **inner**$(\rho,\eta)$, $\rho_r=\mu_r/\mu_{\rm ref}$: update TLR($\underline Q_{\rm post}$), factorize it
  and solve for the replicates. This is the cheap step; the overall scale is profiled out in closed form.

The driver runs BOBYQA (Py-BOBYQA) over $(s_r,\log\kappa_r)$ outside and over $(\log\rho_r, \log\eta)$
inside, warm-started at the best inner optimum. Subcommands:

```bash
# fit: nested search; writes history.jsonl (every outer/inner record) and mle_result.json (best point)
python tlr_mle_driver.py fit   --prm P.prm --work W --np 32 --regions land:1,3 water:2,4 --ref water \
       --server_args "<server options>" [--start_s ... --start_kappa ... --start_rho ... --start_eta ...] \
       [--init_from W0/history.jsonl] [--s_lo 0.51 --s_hi 0.99] [--maxfun 400 --rhobeg 0.08 --rhoend 1e-3] \
       [--inner_maxfun 90 --inner_rhoend 2e-4] [--polish_maxfun 150]
# point: one outer step and an inner search at a given theta, or at the best point of a history; writes final_point.json
python tlr_mle_driver.py point --prm P.prm --work W --from_best W0/history.jsonl --inner_maxfun 150 ...
# sample: samples of the fitted model at the observation points (dense Cholesky of A); writes samples.npz
python tlr_mle_driver.py sample --prm P.prm --work W --final final_point.json --n 450 [--seed S] [--validate]
# route: time the far-field assembly routes on this machine and recommend one (Section 6); writes route.json
python tlr_mle_driver.py route  --prm P.prm --work W --np 64 --regions ... --server_args "..." [--write FILE]
```

`--regions name:ids …` groups the mesh `user_index` values into regions, and `--ref` names the reference
region of the scale ratios. `fit --fix_sigma_o SIGMA` holds a known noise standard deviation fixed; the overall
scale is then no longer profiled in closed form, and the inner search runs over the scale ratios and the
overall scale (used for Supplement S2). Server options used for the paper (`--server_args`):

| Option | Paper value | Meaning |
|---|---|---|
| `--tile`, `--eps_A`, `--eps_Q`, `--eps_potrf` | 512, 1e-10 | TLR tile size and tolerances |
| `--engine=own\|h2opus` | `own` | TLR Cholesky: own left-looking code (≈5 s at $N\approx5\cdot10^4$) or H2OPUS (≈10× slower) |
| `--assembly=direct\|h2\|h2dense` | `direct` | far field: dense $\underline A$ with region-pair kernels; TLR($\underline A$) tile by tile without a dense $\underline A$; or dense $\underline A$ from $\mathcal H^2$ products (validation) ([Section 6](#6-far-field-assembly-routes-of-the-tlr-server)) |
| `--eps_tiles`, `--tile_cheb`, `--tile_eta` | — | `h2` only: compression tolerance of the tiles (default 1e-12), Chebyshev points and admissibility parameter (0 = `.prm`) |
| `--near=table\|exact`, `--local_duffy=1`, `--near_xi`, `--near_eta` | `table`, 1, 4/9 (3/7 in the last fit leg) | near-field kernel tables, Duffy rules built for the local order, Gauss orders |
| `--max_order` | 0.99 | largest admissible $s$ (must cover `--s_hi`) |
| `--obs_coords`, `--obs_replicates` | files | observation locations (projected coordinates) and replicates ($n_o\times n_r$) |
| `--threads` | 64 | threads of rank 0 in the TLR phases |
| `--dense_check`, `--exact_q`, `--normalize`, `--dump_A` | 0 | validation against dense factorizations, exact $\underline Q$, normalized field, dump of $\underline A$ |

Environment: `TLR_BINARY` (server binary; default `solver/build/source/mpi_main_tlr_mle`), `MKLROOT` (the
driver preloads MKL, because GSL's `libgslcblas` linked by deal.II would otherwise shadow it and GEMMs run
≈100× slower), `TLR_PRELOAD_FIRST` (libraries preloaded before MKL, e.g. `libfakeintel.so`),
`SLURM_CPUS_PER_TASK`. The number of ranks must be a power of two.
[`blanca/run_mle_c8_alpine.sh`](blanca/run_mle_c8_alpine.sh), [`blanca/final_eval_alpine.sh`](blanca/final_eval_alpine.sh),
[`blanca/sample_alpine.sh`](blanca/sample_alpine.sh) and [`blanca/rerun_old_alpine.sh`](blanca/rerun_old_alpine.sh)
are complete examples.

Cost of one evaluation on a 64-core AMD EPYC node for the continental domain ($N=53{,}753$, $n_o=38{,}901$,
$n_r=45$): outer ≈170 s (assembly 46 s with Gauss orders 3/7, 89 s with 4/9; tile extraction 16 s; TLR
Cholesky of $\underline A$ 5 s; Algorithm 1 104 s), inner ≈7 s (TLR Cholesky of $\underline Q_{\rm post}$
5.3 s, refined solves 1.5 s). With `--assembly=h2` the outer step takes about 42 s (64 ranks × 1 thread;
[Section 6](#6-far-field-assembly-routes-of-the-tlr-server)).

### 4.4 Legacy likelihood route

The first version of the paper estimated the parameters with `mpi_main_likelihood`, called once per
parameter value by [`inverse_problem/mle/mle_synthetic.py`](inverse_problem/mle/mle_synthetic.py) (joint
Nelder–Mead) and [`inverse_problem/mle/nested_profile_mu.py`](inverse_problem/mle/nested_profile_mu.py)
(nested scheme, synthetic data). That route uses the global $(s,\kappa)$ in the $\mathcal{H}^2$ far field (see
[Section 6](#6-far-field-assembly-routes-of-the-tlr-server)) and is no longer used for the paper's numbers.
These drivers locate the solver through `MLE_SOLVER_DIR` (default `solver/`), `MLE_BUILD_DIR` (default
`$MLE_SOLVER_DIR/build`), `MPIRUN` and `MKL_LIB_DIR`, and use `MLE_NP` ranks (default 8). Example:

```bash
cd inverse_problem/mle
python3 nested_profile_mu.py generate && python3 nested_profile_mu.py replicates 480 20261020
python3 nested_profile_mu.py fit work_nested/gen/obs_replicates_nr480.txt
MLE_RESTARTS=0 MLE_WORK_DIR=$PWD/work_fine/r0 MLE_NP=16 python3 mle_synthetic.py fit era5_fine
```

## 5. Data

**Coastal domain (Section 5.3.1).** July monthly means of ERA5 skin temperature (`skt`), 1979–2024
($n_r=46$), at the 195 points of the $0.25^\circ$ grid in the eastern-Massachusetts box, 72 of them inside
the land–water domain. The files are in the repository: `inverse_problem/mle/data/{obs_coords,obs_replicates,obs_meta}.txt`,
plus `era5_ma_july_skt_monthly.nc` (the monthly means) and `era5_ma_skt_20230715_18utc.nc` (the hourly
snapshot of Fig. S6). To rebuild them from the Copernicus CDS product
`reanalysis-era5-single-levels-monthly-means` (needs a CDS account and `~/.cdsapirc`):

```bash
cd inverse_problem/mle
python3 download_era5_jja.py --variable skin_temperature --months 7 --years $(seq 1979 2024) --out era5_ma_july_skt_monthly.nc
python3 preprocess_era5_jja.py --era5 era5_ma_july_skt_monthly.nc --var skt --months 7 --outdir data
```

The land–water mesh `ma_domain_fine.vtk` (13,884 cells, 7,071 DoF) is generated by
`cd solver/resources/gmsh && python3 generate_ma_mesh.py ma_domain_fine.msh 0.675`.

**Continental domain (Section 5.3.2).** ERA5 `skt` from the NCAR RDA mirror of ERA5, served openly through
OSDF (no account): ds633.1 monthly means 1979–2022, ds633.0 hourly analyses of July 2023 and July 2024
(averaged into July means), and the invariant land–sea mask and orography. The raw files (3.7 GB) go to
`$WM_DATA/era5_raw` and the derived files to `$WM_DATA/era5_B`. Pipeline (all scripts in
`inverse_problem/era5_large/`; their default paths read `$WM_DATA`, else `data/` next to the repository):

| Step | Script | Output |
|---|---|---|
| download | `download_era5_rda.sh` | `era5_raw/*.nc` (monthly and hourly `skt`, land–sea mask, orography) |
| climatology | `smoothness_map.py` | `era5_large/smoothness_map.npz` |
| observations | `era5_domain.py data --proj -82 34 --rect -22.4 33.6 -15.75 19.25 --outdir $WM_DATA/era5_B` | `obs_coords.txt` (projected coordinates, 1 unit = 1° of arc), `obs_lonlat.txt`, `obs_replicates.txt` ($38{,}901\times46$), `obs_meta.json` |
| mesh | `era5_domain.py mesh --rect ... --pad 4 --h 0.205 --h_ext 1.0 --scheme b7 --out era5_B_mesh_b7.vtk` (parameters from `era5_B_mesh_b7_info.json`) | 118,136 triangles, $N=53{,}753$ free DoF |
| regions | `regions_cluster.py` (`blanca/regions_cluster.sh`) | `regions/regions_cluster.npz` (key `reg_4x4`: 4 land + 4 water k-means regions) |
| relabel, contrasts | `relabel_mesh.py`, `make_anomaly_data.py` (`blanca/prep_c8.sh`) | `era5_B_mesh_c8.vtk`, `obs_replicates_helmert.txt` (45 Helmert contrasts), `obs_helmert_meta.json` |
| geography model | `regions_geo.py` (needs the ETOPO1 extract `data/geo/etopo1_box_5min.nc`), `relabel_mesh.py`, `make_anomaly_data.py` (`blanca/prep_g9.sh`) | `era5_B_mesh_g9.vtk`, `obs_helmert_meta_g9.json` |
| diagnostics | `regions_by_month.py`, `month_contrast.py` | `regions/regions_by_month.json`, `months/` |

The `.prm` files `solver/resources/tests/mle_base_era5_{B7,C8,G9,large}.prm` name these meshes as `@WM_DATA@/…`. The
job scripts copy them with `wm_prm` (defined in `blanca/env.sh`), which fills in `$WM_DATA`.

**Synthetic data (Supplement S2)** are generated by the solver: `inverse_problem/rerun_old/rerun_setup.py nested`
writes the 249 observation locations and the true parameters, and `tlr_mle_driver.py sample` draws the 480
replicates (job `blanca/rerun_old_alpine.sh sampling`).

## 6. Far-field assembly routes of the TLR server

`mpi_main_tlr_mle --assembly=...` selects how the far field of $\underline A$ is assembled:

| Route | What it does | Use |
|---|---|---|
| `direct` (default) | region-aware far-field coupling and density by quadrature over all pairs of cells; dense $\underline A$ on rank 0 ($O(N^2)$ memory and time) | the first fit legs and the sampling experiments of the paper |
| `h2` | builds TLR($\underline A$) tile by tile and never forms $\underline A$ (below) | the final fit legs and evaluations of the paper; larger meshes; about 3× faster outer step on the c8 mesh |
| `h2dense` | applies the distributed region-aware $\mathcal H^2$ coupling to the identity: dense $\underline A$ | validation only |

**Choosing the route.** Both routes give the same log-likelihood (to $10^{-3}$ with tolerances $10^{-12}$) and
the same inner evaluation; they differ in the outer step and in memory. `direct` keeps a dense $\underline A$
on rank 0 ($8N^2$ bytes: 23 GB at $N=5.4\cdot10^4$, 370 GB at $2.4\cdot10^5$) and its Algorithm 1 uses dense
products; `h2` keeps a distributed $\mathcal H^2$ matrix for the density (about 130 GB on the c8 mesh with the
`.prm` settings, spread over the ranks) and TLR($\underline A$). Which one is faster depends on the mesh, the
number of ranks and the node, so the driver has a test:

```bash
sbatch [site flags] blanca/choose_route_alpine.sh c8        # one node; or, by hand:
python inverse_problem/era5_large/tlr_mle_driver.py route --prm s.prm --work W --np 64 \
       --regions ... --ref ... --server_args "<server options without --assembly>" [--routes direct h2] \
       [--inner_per_outer 60] [--mem_gb 1000] [--write $WM_RUNS/assembly.txt]
```

It runs one outer step and one inner evaluation with each route, measures the wall time of each phase and
the peak resident memory of all ranks, and recommends the route with the smaller time per outer step of a
fit (outer + `--inner_per_outer` × inner) among those whose peak stays below 85% of the available memory
(the Slurm allocation, the cgroup limit or the machine; `--mem_gb` overrides). The recommendation goes to
`route.json` in the work directory and, with `--write`, to a file. The job scripts
(`run_mle_*_alpine.sh`, `final_eval*_alpine.sh`, `sample_alpine.sh`, `profile_kappa_alpine.sh`) take the
route from the variable `ASSEMBLY`, else from `$WM_RUNS/assembly.txt`, else use their default. On a
64-core AMD EPYC node with 1 TB (c8 mesh, 64 ranks): `direct` 190 s per outer step, `h2` 55 s, inner
evaluation 9 s in both, so the time per outer step of a fit with 60 inner evaluations is 730 s against 595 s.

**Why the first fit legs used `direct`.** The original $\mathcal H^2$ far field took $s$ and $\kappa$ from the global
"Fractional Power Function" of the `.prm` file, even where the regions have their own values, and its Duffy
rules were built for the global maximal order. For region-wise parameters this is inaccurate. All region-wise
results of the revised paper (Sections 5.2.2–5.3 and Supplement S2) therefore use `direct`; Sections 5.2.2,
5.2.3, 5.3.1 and S2 were re-run that way (`inverse_problem/rerun_old/`). The convergence studies and the
square (Section 5.1, Fig. 3) use the $\mathcal{H}^2$ solver of `mpi-tests`, with $s$ given as a function.

**How `h2` works.**
- **Tiles**: the KD-tree tiles of the free DoFs ($b=512$, the same ordering as `direct`).
- **Well-separated tile pairs** (quadrature-point boxes with maximal diameter ≤ η × distance): a tensor
  Chebyshev interpolation of the Matérn kernel of each pair of regions, 10 × 10 points per box, which is the
  low-rank form of the admissible blocks of an $\mathcal H^2$ matrix. η and the number of points come from the
  H-matrix settings of the `.prm` file. These tiles are compressed to `--eps_tiles` (default 1e-12, relative to
  the unit diagonal).
- **Other tile pairs**: the quadrature of `direct`, compressed by a randomized range finder.
- **Density**: a region-aware distributed $\mathcal H^2$ matrix (H2OPUS).
- **Products**: all later products with $\underline A$ use TLR($\underline A$). Algorithm 1 computes its few
  high-rank tiles of $\underline Q$ exactly from TLR($\underline A$) instead of from wide sketches.
- **Dense $\underline A$** is formed only for validation (`--dump_A`, `--dense_check`, `--exact_q`) and for
  `sample` requests.
- **Options**: `--eps_tiles` (keep 1e-12; 1e-10 moves the log-likelihood by 5e-5), `--tile_cheb`, `--tile_eta`
  (0 = the `.prm` values). `h2` needs `--engine=own`. On a 64-core node, 64 MPI ranks × 1 thread is the
  better split.

**Accuracy** (same θ, dense checks; errors over the free DoFs):

| Test | $N$ (free) | $\max\lvert\Delta A\rvert/\max\lvert A\rvert$ | $\Delta\log\det\underline A$ | $\Delta$ log-likelihood |
|---|---|---|---|---|
| concentric disks, 3 refinements | 1,569 (725) | 3.3e-10 | −6.0e-9 | −2.0e-8 |
| land–water fine mesh | 7,071 (4,284) | 5.3e-11 | −3.9e-9 | +2.4e-8 |
| continental c8 | 59,176 (53,753) | 2.0e-11 | −9.1e-8 | +4.9e-6 (of 290,653) |

The remaining difference comes from the $\mathcal H^2$ density; with the final binary the c8 log-likelihood
agrees to 6e-6 (relative 2e-11). The old global-kernel $\mathcal H^2$ (`H2_REGION_TREE=0`) was off by 1.7e-4
to 2.2e-3 in $\underline A$, and at the fitted c8 θ its $\underline A$ was not positive definite.

**Cost on the c8 mesh** (one outer step at the fitted θ; exclusive 64-core AMD EPYC node, 64 ranks × 1 thread;
seconds):

| Phase | `direct` | `h2` |
|---|---|---|
| density | 16.4 | 10.1 |
| near field (Duffy) | 15.1 | 15.2 |
| far field: dense $K$ / TLR($\underline A$) tiles | 17.8 | 4.9 |
| TLR Cholesky of $\underline A$ | 6.6 | 6.9 |
| Algorithm 1 | 103.8 | 4.4 |
| outer step | 166.5 | 41.7 |
| inner evaluation | 9.4 | 9.0 |

`h2dense` needs 593 s for the same outer step.

**Scaling.** The c8 mesh refined once ($N=236{,}487$, 215,899 free DoFs, 422 tiles) runs with `h2` on one
exclusive 64-core node: outer step 267 s, inner evaluation 65 s, server setup 599 s (once), peak memory about
600 GB. A dense $\underline A$ alone would need 373 GB. From c8 to 4× $N$ the outer step grows 6.4×; the TLR
Cholesky and the TLR products of Algorithm 1 grow fastest.

**Region-aware $\mathcal H^2$** (the density of `h2`, and `h2dense`):

- **Cluster trees** (`h2opus_wrappers.cc: build_region_cluster_tree`). The top levels follow the median-split
  tree of the MPI branches, so every rank keeps its rows. Below them, each branch has contiguous leaf slots per
  region, and every leaf holds a single region (`kdtree.h: buildKDtreeFromLeafPartition`, header only; the
  prebuilt `libh2opus` stays valid).
- **Admissibility** (`RegionBoxEdgeAdmissibility`). A block is low rank only between single-region clusters
  with $\max(\mathrm{diam}_u,\mathrm{diam}_v)\le\eta\,\mathrm{dist}$ and $|u||v|>\mathrm{rank}^2$. Smaller
  blocks are stored exactly as dense blocks.
- **Coupling.** Points are pieces (vertex, region of its interior cells), and $K_{vw}$ sums over the pieces.
  Coupling matrices use the kernel of the region pair.
- **Fallback.** Region-aware trees are the default of every executable that calls
  `MPIVariableOrder::assemble_system()`. `H2_REGION_TREE=0` restores the earlier median-split trees with one
  global $(s,\kappa)$ in the admissible blocks.
- **MKL threads.** H2OPUS's batch-BLAS macros reset MKL's BLAS-domain thread count to 1. After any
  distributed $\mathcal{H}^2$ product, rank 0's BLAS then ran on one core in the TLR phases.
  `set_threads_{mpi,tlr}_phase` now set the BLAS domain as well.

**Scripts** (they follow [`blanca/README.md`](blanca/README.md)):
- [`blanca/h2r_validate.sh`](blanca/h2r_validate.sh) builds `solver/build_h2r` and compares `h2` and
  `h2dense` with `direct`: dense $\underline A$, $\log\det\underline A$ and $\underline Q$, log-likelihood.
- [`blanca/h2t_timing.sh`](blanca/h2t_timing.sh) times the routes for several ranks × threads splits.
- [`blanca/h2t_scale.sh`](blanca/h2t_scale.sh) runs `h2` on the refined c8 mesh.
- [`blanca/h2r_threshold.sh`](blanca/h2r_threshold.sh) tests the coupling threshold of `h2dense`.
- All four use [`blanca/h2r_check.py`](blanca/h2r_check.py).

## 7. Reproducing the paper

Figure and table numbers refer to `paper_BJ_style_final_revised.tex` and
`paper_BJ_style_final_supplement_revised.tex` (November 2026). Paths of saved results are relative to
`$WM_ROOT`, the folder above the repository (see `blanca/env.sh`); `runs/<name>_<jobid>` names the Slurm job
that wrote them. The commands below omit account, partition and QoS ([Section 3.2](#32-slurm-cluster)). Figure scripts take these paths as arguments. The notebooks in [`reproduce/`](reproduce/) redraw every
item whose inputs exist, from CURC or from a local copy made by `reproduce/fetch_results.sh`. In a check on
2026-11-24, the regenerated PNGs of Figs. 4–9, S3 and S4 were byte-identical to the paper's, and every entry of
Tables 1, 2 and S1 agreed.

### 7.1 Overview

| Item | Content | Figure / table script | Saved inputs | Job that produced the inputs | Notebook |
|---|---|---|---|---|---|
| Fig. 1 | H² and TLR block structure (schematic) | none in the repository | — | — | `01` |
| Fig. 2 | meshes, $\hat r_u$, $\hat r_C$ | none in the repository | not archived | `mpi-tests`, [Section 7.2](#72-section-51-convergence-figure-2) (paper workstation) | `01` |
| Fig. 3 | square: mean and first sample | `scripts/export_mean_sample.py` | not archived (VTU output) | `notebooks/experiment_b_square_sampling.ipynb` (4 ranks) | `02` |
| Fig. 4 | concentric disks: mean and first sample | `inverse_problem/rerun_old/make_rerun_figures.py concentric` | `runs/rerun_old_36275497/concentric/` | `blanca/rerun_old_alpine.sh sampling` (36275497) | `02` |
| Fig. 5 | land–water domain: mean and first sample | `make_rerun_figures.py ma` | `runs/rerun_old_36275497/ma/`, `ma_domain_fine.vtk` | same job | `02` |
| Table 1 | coastal ERA5 estimates | `reproduce/wmrepro.py` (from JSON) | `runs/rerun_old_36275675/mafit/fit{0,1,2}/mle_result.json` | `blanca/rerun_old_alpine.sh mafit` (36275675) | `03` |
| Fig. 6 | continental ERA5: snapshot, July 2023 mean, 8 regions | `inverse_problem/era5_large/make_era5_large_figure.py --scheme c8 --paper` | `data/era5_raw/` (July 2023 hourly, mask, orography), `data/era5_large/smoothness_map.npz`, `data/era5_B/regions/regions_cluster.npz` | `blanca/figure_c8_paper.sh` (36273203) | `04` |
| Table 2 | eight-region estimates | `reproduce/wmrepro.py` (from JSON) | `runs/final_c8_36271015/final_point.json` | fit legs `mle_c8_r1`–`r3`, then `blanca/final_eval_alpine.sh c8 runs/mle_c8_r3/history.jsonl` (36271015) | `04` |
| Figs. 7–9 | samples vs. July anomalies: maps, semivariograms, SD | `inverse_problem/era5_large/make_era5_samples_figure.py --final ... --paper` | `runs/sample_c8_36271206/samples.npz`, `final_point.json`, `data/era5_B/obs_*` | `blanca/sample_alpine.sh c8 runs/mle_c8_r3/history.jsonl` (36271206); `blanca/figure_samples.sh` (36272786) | `04` |
| Fig. S1 | nested-disk domain, 249 observation points | `inverse_problem/mle/make_nested_domain_figure.py` | `runs/rerun_old_36275497/nested/obs_coords.txt` (or `rerun_setup.py nested`) | — | `05` |
| Table S1 | synthetic estimates | `reproduce/wmrepro.py` (from JSON) | `runs/rerun_old_36275497/nested/fit{0,1,2}/mle_result.json` | `blanca/rerun_old_alpine.sh sampling` (36275497) | `05` |
| Fig. S2 | square: profiles | `scripts/export_line_profiles.py` (`export_experiment_b`) | not archived (VTU output) | as Fig. 3 | `02` |
| Fig. S3 | concentric disks: profiles | `make_rerun_figures.py concentric` | as Fig. 4 | as Fig. 4 | `02` |
| Fig. S4 | land–water domain: profiles | `make_rerun_figures.py ma` | as Fig. 5 | as Fig. 5 | `02` |
| Fig. S5 | land–water mesh and regions | `scripts/export_mesh_materialid.py` (`main(mesh=.../ma_domain_fine.vtk)`) | `solver/resources/gmsh/ma_domain_fine.vtk` (repository) | — | `02` |
| Fig. S6 | coastal ERA5 data | `inverse_problem/mle/make_era5_data_figure.py` | `inverse_problem/mle/*.nc` (repository) | — | `03` |

The paper's PDF of each figure is the script's output, renamed: e.g. `experiment_c_mean_sample.pdf` →
`experiment_c_mean_sample_regionaware.pdf`, `paper_era5_B_samples_c8_maps.pdf` → `era5_B_samples_c8_maps.pdf`,
`era5_B_skt_regions8_paper.pdf` → `era5_B_skt_regions8.pdf`.

### 7.2 Section 5.1: convergence (Figure 2)

Self-convergence of the FE solution on the square $(-2,2)^2$, 250 samples, multigrid-preconditioned CG,
levels 1–5 (545 to 131,585 DoF). Level 1 has too few H-matrix leaves for 32 ranks, so levels 2–5 and 1–3
are separate runs:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; BUILD=<repo>/solver/build
# piecewise-constant s (0.75 / 0.9)
SOL_PRM=square_pc_075_090.prm MIN_LEVEL=2 LEVEL=5 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/pc.dat \
  mpirun -np 32 $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergence
SOL_PRM=square_pc_075_090.prm MIN_LEVEL=1 LEVEL=3 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/pc_l13.dat \
  mpirun -np 8  $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergence
# Gaussian s (mpi_spde_square_bump_test.prm)
MIN_LEVEL=2 LEVEL=5 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/gauss.dat \
  mpirun -np 32 $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergenceBump
MIN_LEVEL=1 LEVEL=3 N_SAMPLES=250 USE_MG=1 DAT_FILE=$PWD/gauss_l13.dat \
  mpirun -np 8  $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.SolutionSelfConvergenceBump
```

Each `.dat` file ends with a block `# Consecutive-pair self-convergence` (`level ndofs rms_self_left
rms_self_right rms_self_global`). The rate of a level triple is $\log(e_{\ell-1}/e_\ell)/\log(h_{\ell-1}/h_\ell)$
with $e$ the global column and $h_\ell=N_\ell^{-1/2}$. Levels 2–5 on 32 ranks take ≈110 GB and 16–20 h;
levels 1–3 on 8 ranks ≈6 GB and 3–4 h (on a 104-core, 503 GB workstation).

Covariance self-convergence on the graded two-circle meshes ($\varsigma=2.4$, refined by $\sqrt2$ per level),
dense linear algebra over the free DoFs:

```bash
# s = 0.8 / 0.9 (jump on x1 = 0); twocircles_a_s24_l128.prm for s = 0.55 / 0.9 (jump on r = 0.5)
GRADED_DISK_LEVEL_SCALE=0.5 MIN_LEVEL=2 MAX_LEVEL=6 DENSE_THREADS=16 \
PRM_FILE=<repo>/solver/resources/tests/twocircles_b_s24_l128.prm DAT_FILE=$PWD/cov.dat \
  mpirun -np 32 $BUILD/tests/mpi-tests --gtest_filter=MPISquareTest.CovarianceSelfConvergenceFree > run.log
```

The errors are printed as `CovSelfConvFree pair (l-1,l): ... err_global=<e_l>` in `run.log` (≈128 GB at level
6, ≈3 h on 32 ranks). The one-dimensional rates of Section 5.1.2 come from MATLAB code that is not part
of this repository.

### 7.3 Section 5.2: sampling (Figures 3–5, S2–S5)

- **Square (Fig. 3, S2)**: `notebooks/experiment_b_square_sampling.ipynb` writes `mpi_spde_square_test.prm`
  ($s$ = 0.55/0.9, $\kappa$ = 0.7), runs `LEVEL=1 N_SAMPLES=300 mpirun -np 4 mpi-tests --gtest_filter=MPISquareTest.GenerateSamples`
  (unpreconditioned CG, 4,096 cells, 2,113 DoF) and plots the VTU output
  (`<run>/tests/output_results/square_{mean,sample}_l1_*.vtu`). Redraw with
  `scripts/export_mean_sample.py` and `export_line_profiles.export_experiment_b(run_dir=<run>, out_path=...)`.
- **Concentric disks and land–water domain (Figs. 4, 5, S3, S4)**, region-aware, 300 samples each by dense
  Cholesky of $\underline A$ (Gauss orders 4/9):

  ```bash
  sbatch blanca/rerun_old_alpine.sh sampling   # one exclusive node, 24 min; also Supplement S2
  # figures only, from the saved samples (seconds):
  python inverse_problem/rerun_old/make_rerun_figures.py concentric --dir runs/rerun_old_<id>/concentric --out out/experiment_c
  python inverse_problem/rerun_old/make_rerun_figures.py ma         --dir runs/rerun_old_<id>/ma         --out out/experiment_a
  ```

- **Mesh figure (Fig. S5)**: `python -c "import sys; sys.path.insert(0,'scripts'); import export_mesh_materialid as m; m.main(mesh='solver/resources/gmsh/ma_domain_fine.vtk', outputs=['ma_mesh_materialid.pdf'])"`.

### 7.4 Section 5.3.1: coastal ERA5 fit (Table 1, Fig. S6)

```bash
sbatch blanca/rerun_old_alpine.sh mafit      # three starts on one exclusive node, 1 h; fit{0,1,2}/mle_result.json
python inverse_problem/mle/make_era5_data_figure.py --out era5_skt_realization.pdf     # Fig. S6, from the repository's NetCDF files
```

All three starts reach the same optimum (log-likelihood −6021.87; 30 s per outer and 0.4 s per inner
evaluation, 8 ranks).

### 7.5 Section 5.3.2: continental ERA5 fit (Fig. 6, Table 2, Figs. 7–9)

```bash
source blanca/env.sh                                 # defines WM_RUNS and WM_DATA
# data (once): download, domain, mesh, regions, contrasts -- Section 5
sbatch blanca/prep_c8.sh
# fit: three legs, 24 + 82 + 150 = 256 outer and 2,041 + 6,603 + 5,388 inner evaluations, ~40 node-hours
#   leg 1 (mle_c8_r1, Gauss orders 4/9) ran with blanca/run_mle_c8.sh (96 threads); on a 64-core node:
#   sbatch blanca/run_mle_c8_alpine.sh r1  (with INIT pointing at a start, or edit --init_from)
INIT=$WM_RUNS/mle_c8_r1/history.jsonl sbatch blanca/run_mle_c8_alpine.sh r2                       # orders 4/9
INIT=$WM_RUNS/mle_c8_r2/history.jsonl NEAR_XI=3 NEAR_ETA=7 sbatch blanca/run_mle_c8_alpine.sh r3  # orders 3/7
# high-accuracy re-evaluation of the best point (orders 4/9, inner budget 150): Table 2
sbatch blanca/final_eval_alpine.sh c8 $WM_RUNS/mle_c8_r3/history.jsonl
# 450 samples at the estimate (dense Cholesky of A, 17 min), then the paper figures rescaled with final_point.json
sbatch blanca/sample_alpine.sh c8 $WM_RUNS/mle_c8_r3/history.jsonl
sbatch blanca/figure_samples.sh $WM_RUNS/sample_c8_<id> $WM_RUNS/final_c8_<id>/final_point.json $WM_RUNS/sample_c8_<id>/paper_era5_B_samples_c8 --paper
sbatch blanca/figure_c8_paper.sh                                          # Fig. 6
# geography model (9 regions, log-likelihood 541,377.6): legs mle_g9_r0 (Alpine) and mle_g9_r2
# (blanca/run_mle_g9_u16.sh, 96 threads, orders 3/7, resumed from r0), final evaluation of r2
sbatch blanca/prep_g9.sh && sbatch blanca/run_mle_g9_alpine.sh r0
INIT=$WM_RUNS/mle_g9_r0/history.jsonl NEAR_XI=3 NEAR_ETA=7 sbatch blanca/run_mle_g9_alpine.sh r2
sbatch blanca/final_eval_alpine.sh g9 $WM_RUNS/mle_g9_r2/history.jsonl
```

`mle_c8_r0` is an earlier start that is not part of the reported search. The exact environment of each leg
(`MAXFUN`, `POLISH`, …) is recorded only in the Slurm logs of those jobs.
The model check with samples used as data is
`blanca/selfcheck_alpine.sh c8 $WM_RUNS/sample_c8_<id> $WM_RUNS/final_c8_<id>/final_point.json`.

### 7.6 Supplement S2: synthetic validation (Fig. S1, Table S1)

`blanca/rerun_old_alpine.sh sampling` also writes the 249 locations (`rerun_setup.py nested`), draws 480
replicates at the true parameters (dense Cholesky, seed 20261020), and runs three fits from different starts
(`nested/fit{0,1,2}`). All reach log-likelihood 51625.99. The log-likelihood at the true parameters
(51618.96, inner search at fixed $\theta$) came from a separate one-point job (`nested/truth`, job 36276731).
Fig. S1: `python inverse_problem/mle/make_nested_domain_figure.py --coords runs/rerun_old_<id>/nested/obs_coords.txt --out nested_domain.pdf`.

Table S1 uses fits in which the noise level is known (`fit --fix_sigma_o 0.1`, six estimated parameters):

```bash
sbatch [site flags] blanca/rerun_nested_fixed_alpine.sh $WM_RUNS/rerun_old_<id>/nested 19   # 48 CPUs, about 25 min
```

The job fits the data set above from the same three starts, draws 19 further data sets of 480 replicates
(seeds 20261101–20261119) and fits each from one start, and evaluates the log-likelihood at the true parameters
for every data set. `$WM_RUNS/nested_fixed_<id>/summary.json` holds the estimates, the likelihood-ratio
statistics and the mean, standard deviation and root-mean-square error over the data sets.

## 8. Known gaps

In short:

- **No source**: Fig. 1 (schematic) and the plotting script of Fig. 2.
- **Not archived**: the convergence data of Fig. 2, from the paper workstation, and the VTU output of the
  square sampling run behind Fig. 3 and Fig. S2, from a collaborator's laptop. Both must be recomputed.
- **Not in this repository**: the MATLAB code of the one-dimensional covariance rates (Section 5.1.2).
- **Machine-specific paths left**: the older `.prm` files `mle_base_era5.prm`, `mle_base_era5_fine.prm`,
  `mpi_ma_test.prm` and others (mesh paths on the authors' machines; the job scripts substitute them with
  `sed`); `notebooks/*.ipynb` and `solver/run_*.sh`; `points_meta.json` of the saved re-runs (absolute mesh
  path).
- **Not scripted**: the download of the ETOPO1 extract; the exact command lines of `era5_domain.py` (only
  their parameters survive, in `*_info.json`); the build of `libfakeintel.so` (one line, Section 3.2).

## 9. Further documentation

- [`reproduce/README.md`](reproduce/README.md): reproduction notebooks, environment, launch, data.
- [`solver/tests/README.md`](solver/tests/README.md): test catalogue and environment variables.
- [`notebooks/README.md`](notebooks/README.md): the original sampling notebooks and their VTU output.
- [`solver/resources/latex/README.md`](solver/resources/latex/README.md): legacy bash/LaTeX convergence scripts.
- [`h2opus/README.md`](h2opus/README.md), [`h2opus/INSTALL`](h2opus/INSTALL): H2OPUS build options.
- [`CLAUDE.md`](CLAUDE.md), [`AGENTS.md`](AGENTS.md): architecture notes and pitfalls (deal.II `user_index`
  transfer, kernel stability near $s\to1$, parameter initialization).

License: see [`LICENSE`](LICENSE).
