# Whittle–Matérn fields with spatially varying smoothness: simulation and inference

Code of the paper *Simulation and Inference of Gaussian Whittle–Matérn Fields with Spatially Varying
Smoothness* (H. Ruzayqat, W. Lei, D. Bolin, G. Turkiyyah and O. Knio) and its Supplementary Material.

The code

1. **discretizes** the variable-order fractional SPDE

   $$(\kappa(x)^2-\Delta)^{s(x)} u = \mu(x)^{-1}\,\mathcal{W}\quad\text{in } \mathcal{D},\qquad u=0 \text{ outside } \mathcal{D},$$

   in its integral form with $P_1$ finite elements on unstructured two-dimensional triangulations. The
   smoothness $s$, the inverse range $\kappa$ and the scale $\mu$ may differ between the regions of a mesh. The
   near field is assembled with Duffy-type quadrature and the far field as an $\mathcal H^2$ matrix (H2OPUS), so
   that the operator is built, stored and applied at a cost linear in the number of degrees of freedom;
2. **samples** the field, by multigrid-preconditioned conjugate gradients or by a Cholesky factorization of the
   discretized operator;
3. **estimates** the parameters by maximum likelihood from noisy observations of the field: the
   log-likelihood is evaluated with tile low-rank (TLR) Cholesky factorizations (Section 4 of the paper) and
   maximized by a nested derivative-free search.

**Contents:** [layout](#1-layout) · [requirements](#2-requirements) · [building](#3-building) ·
[reproducing the paper](#4-reproducing-the-paper) · [the likelihood server and driver](#5-likelihood-server-and-driver)

## 1. Layout

| Path | Contents |
|---|---|
| [`solver/`](solver/) | C++17 library on deal.II and H2OPUS: finite element assembly of the variable-order operator, $\mathcal H^2$ far field, samplers, and the TLR likelihood server `mpi_main_tlr_mle`. The convergence and sampling experiments of Sections 5.1 and 5.2.1 are test cases of `solver/tests/` (program `mpi-tests`); their parameter files are in `solver/resources/tests/`. |
| [`h2opus/`](h2opus/), [`thrust/`](thrust/) | Bundled H2OPUS (hierarchical matrices) and Thrust headers. |
| [`inverse_problem/era5_large/`](inverse_problem/era5_large/) | Likelihood driver `tlr_mle_driver.py`, the ERA5 data pipeline of Section 5.3 (download, domain and observations, mesh, regions, contrasts) and its figures. |
| [`inverse_problem/rerun_old/`](inverse_problem/rerun_old/) | Set-up and figures of the sampling experiments of Section 5.2 and of the synthetic data of Supplement S2. |
| [`solver/resources/gmsh/`](solver/resources/gmsh/) | The land–water mesh of Section 5.2.3 and its generator `generate_ma_mesh.py`. |
| [`scripts/export_mesh_materialid.py`](scripts/export_mesh_materialid.py), [`inverse_problem/mle/make_nested_domain_figure.py`](inverse_problem/mle/make_nested_domain_figure.py) | Figures 5 and S1. |
| [`cluster_jobs/`](cluster_jobs/) | Job scripts that run every computation of the paper, with the environment file `env.sh` and the build scripts ([`cluster_jobs/README.md`](cluster_jobs/README.md)). |
| [`reproduce/`](reproduce/) | Jupyter notebooks that reproduce every figure and table of the paper, step by step. |

## 2. Requirements

Versions used for the paper; newer ones probably work.

| Package | Version | Notes |
|---|---|---|
| C++ compiler, MPI | GCC 11.2, OpenMPI 4.1 | C++17; the solver and H2OPUS are compiled with `mpicxx` |
| CMake | ≥ 3.15 | |
| deal.II | 9.6.2 | with MPI, p4est, Trilinos (Epetra), GSL, Gmsh, muParser, LAPACK |
| GSL | 2.7 | Bessel and Gamma functions of the kernel |
| Gmsh SDK | 4.12 | meshes are generated at run time |
| Eigen | 3.4 | |
| Google Test | 1.14 | the experiments of Sections 5.1 and 5.2.1 are test cases |
| BLAS/LAPACK | Intel MKL 2022 | the likelihood server was run with MKL only |
| Python | 3.10 | numpy, scipy, matplotlib, xarray, netCDF4, gmsh, Py-BOBYQA |

deal.II with these options, for example:

```bash
cmake -DCMAKE_INSTALL_PREFIX=<prefix> -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDEAL_II_WITH_MPI=ON -DDEAL_II_WITH_P4EST=ON -DDEAL_II_WITH_TRILINOS=ON -DDEAL_II_WITH_GSL=ON \
      -DDEAL_II_WITH_GMSH=ON -DDEAL_II_WITH_LAPACK=ON ../dealii-9.6.2 && make -j16 install
```

or `spack install dealii@9.6.2 +mpi +p4est +trilinos +gsl +gmsh`. [`cluster_jobs/build_deps.sh`](cluster_jobs/build_deps.sh)
builds all dependencies from source tarballs.

## 3. Building

**H2OPUS.**

```bash
cd h2opus && cp make.inc.cpu make.inc     # set H2OPUS_USE_MPI = 1, CXX = mpicxx, and MKL or OpenBLAS
make -j16 THRUST_DIR=$PWD/../thrust
```

**Solver.** CMake finds H2OPUS and Thrust in `../h2opus` and `../thrust`, deal.II through `DEAL_II_DIR` and the
Gmsh SDK through `GMSH_DIR`.

```bash
cd solver && mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDEAL_II_DIR=<deal.II prefix> -DGMSH_DIR=<gmsh prefix> -DCMAKE_CXX_FLAGS="-fopenmp" ..
make -j16 mpi-tests mpi_main_tlr_mle
```

**On a cluster.** The scripts in [`cluster_jobs/`](cluster_jobs/) source [`cluster_jobs/env.sh`](cluster_jobs/env.sh),
which loads the environment modules named in `WM_MODULES` (adapt them to your machine) and defines the folders
`WM_SW` (dependencies and the Python environment), `WM_DATA` (data) and `WM_RUNS` (results), by default next to
the repository. Then

```bash
sbatch cluster_jobs/build_deps.sh              # dependencies into $WM_SW (once)
bash   cluster_jobs/setup_pyenv.sh             # Python environment of the job scripts
sbatch cluster_jobs/build_solver.sh            # H2OPUS and mpi-tests
sbatch cluster_jobs/build_solver_alpine.sh     # the likelihood server mpi_main_tlr_mle
```

Add your account and partition to `sbatch`. The `#SBATCH` lines of each script give the cores, memory and time
it needs. On AMD processors MKL is much faster when a one-line library that reports an Intel CPU is preloaded:
compile `int mkl_serv_intel_cpu_true(void) { return 1; }` with `gcc -shared -fPIC -o libfakeintel.so` and set
`TLR_PRELOAD_FIRST` to it.

## 4. Reproducing the paper

The notebooks in [`reproduce/`](reproduce/) reproduce every figure and table. For each one they list the
computations to run, one step at a time, with the cores, memory and time each step needs, and then draw the
figure from the files those steps write. The first cell of every notebook sets the random seeds used in the
paper. See [`reproduce/README.md`](reproduce/README.md).

| Notebook | Paper items | Largest computation |
|---|---|---|
| [`00_setup.ipynb`](reproduce/00_setup.ipynb) | build, environment, seeds | — |
| [`01_sec5_1_convergence.ipynb`](reproduce/01_sec5_1_convergence.ipynb) | Fig. 2 | 32 MPI ranks, 128 GB, about 20 h |
| [`02_sec5_2_sampling.ipynb`](reproduce/02_sec5_2_sampling.ipynb) | Figs. 3–7, S2, S3 | one 64-core node, about 15 min |
| [`03_sec5_3_era5.ipynb`](reproduce/03_sec5_3_era5.ipynb) | Fig. 8, Table 1, Fig. 9, Fig. S4 | one 64-core node with 450 GB, about 20 h |
| [`04_supplement_S2_synthetic.ipynb`](reproduce/04_supplement_S2_synthetic.ipynb) | Fig. S1, Table S1 | 48 cores, about 1 h |

Figure 1 is a schematic.

## 5. Likelihood server and driver

The likelihood of Sections 4 and 5.3 is evaluated by an MPI server, `mpi_main_tlr_mle`, which keeps the mesh,
the observation operator and the data in memory, and is driven by
[`inverse_problem/era5_large/tlr_mle_driver.py`](inverse_problem/era5_large/tlr_mle_driver.py):

```bash
# maximum likelihood estimation (nested BOBYQA); writes history.jsonl and mle_result.json
python tlr_mle_driver.py fit    --prm P.prm --work W --np 32 --regions land:1,3 water:2,4 --ref water \
       --server_args "<server options>" [--init_from history.jsonl] [--s_lo 0.51 --s_hi 0.99]
# evaluation at the best point of a search; writes final_point.json
python tlr_mle_driver.py point  --prm P.prm --work W --from_best history.jsonl ...
# samples of the fitted model at the observation points; writes samples.npz
python tlr_mle_driver.py sample --prm P.prm --work W --final final_point.json --n 20000 --seed 20261124
```

`--regions name:ids …` groups the mesh region labels, and `--ref` names the reference region of the scale
ratios. The outer search runs over $(s_r,\log\kappa_r)$; for each of these the server assembles and factorizes
the operator and builds the TLR posterior precision by Algorithm 1, and the inner search runs over the scale
ratios and relative nuggets. The server options of the paper are `--tile=512 --eps_A=1e-10 --eps_Q=1e-10
--eps_potrf=1e-10 --engine=own --assembly=h2 --near=table --local_duffy=1 --max_order=0.99`, with Gauss
orders `--near_xi=3 --near_eta=7` during the search and `4/9` in the final evaluation; the job scripts in
[`cluster_jobs/`](cluster_jobs/) give complete examples. The number of MPI ranks must be a power of two.
