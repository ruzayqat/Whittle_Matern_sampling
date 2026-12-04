# Job scripts

The scripts that run the computations of the paper. The notebooks in [`../reproduce/`](../reproduce/) call them
step by step; they can also be submitted directly.

## Conventions

- **Running a script.** From the repository root, `sbatch [account and partition flags] cluster_jobs/<script>.sh
  [arguments]` on a Slurm cluster, or `bash cluster_jobs/<script>.sh [arguments]` on a machine with the cores and
  memory given in the script's `#SBATCH` lines.
- **Environment.** Every script sources [`env.sh`](env.sh), which loads the environment modules in `WM_MODULES`
  (adapt the names to your machine) and defines the folders `WM_SW` (dependencies, Python environment `PYENV`),
  `WM_DATA` (data, meshes, regions) and `WM_RUNS` (results), by default next to the repository. Set any of them
  before running a script to change it.
- **Likelihood server.** `TLR_BINARY` names the server binary (built by `build_solver_alpine.sh`).
  `TLR_PRELOAD_FIRST` names a library preloaded before MKL (see Section 3 of the main [README](../README.md)).
- **Output folder.** `OUT_DIR` sets the output folder of the sampling, evaluation and synthetic scripts.
- **Seeds.** `SEED_CONCENTRIC`, `SEED_MA`, `SEED_NESTED`, `SEED_BASE` and `SEED` set the seeds; their defaults
  are the values of the paper.

## Scripts

| Script | Computes | Paper items | Resources |
|---|---|---|---|
| `build_deps.sh` | deal.II and its dependencies, from source tarballs in `$WM_SW/src` | — | 64 cores, a few hours |
| `setup_pyenv.sh` | Python environment of the scripts (run with `bash`) | — | — |
| `build_solver.sh` | H2OPUS and the test program `mpi-tests` | — | 32 cores |
| `build_solver_alpine.sh` | the likelihood server `mpi_main_tlr_mle` | — | 32 cores |
| `rerun_square_alpine.sh` | 300 samples on the square (`mpi-tests`, 4 MPI ranks) | Figs. 3, S2 | 4 cores, minutes |
| `rerun_old_alpine.sh concentric\|ma\|nested` | 300 samples on the concentric disks or the land–water domain; the synthetic data set with three fits | Figs. 4, 6, 7, S3; Table S1 | one 64-core node, up to 40 min |
| `rerun_nested_fixed_alpine.sh NESTED_DIR [NSETS]` | fits with the noise level known on the first and `NSETS` further synthetic data sets | Table S1 | 48 cores, about 30 min |
| `regions_cluster.sh` | the eight regions of the ERA5 domain (k-means) | Section 5.3 | 4 cores, minutes |
| `prep_c8.sh` | mesh relabelled with the regions, contrasts of the July fields | Section 5.3 | 2 cores, minutes |
| `prep_detrend.sh` | the 44 contrasts that remove a per-location mean and linear trend | Section 5.3 | 2 cores, minutes |
| `figure_c8_paper.sh` | ERA5 snapshot, July 2023 mean and regions | Fig. 8 | 4 cores, 30 GB, minutes |
| `run_mle_c8_buffer_alpine.sh TAG` | the maximum likelihood search (`INIT`: start point or history) | Table 1 | one 64-core node, 450 GB, about 20 h |
| `final_eval_c8_buffer_alpine.sh HISTORY TAG N` | final evaluation of the best point, `N` samples, model-check figures | Table 1, Fig. 9, Fig. S4 | 48 cores, 700 GB, about 1 h |
| `figure_samples_alpine.sh RUN` | redraws Fig. 9 and Fig. S4 from the saved samples (`FIG_ARGS`) | Fig. 9, Fig. S4 | 4 cores, 25 GB with 20,000 samples |

The ERA5 download script is [`../inverse_problem/era5_large/download_era5_rda.sh`](../inverse_problem/era5_large/download_era5_rda.sh).
