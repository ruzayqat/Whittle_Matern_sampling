# Slurm job scripts

Job scripts for the experiments of the paper. They were written on CU Boulder Research Computing (CURC); the
folder is named after its Blanca cluster, the `_alpine` scripts target 64-core nodes, and the `_u16` scripts are
96-thread variants. They name no account, partition, node or user path and run on any Slurm cluster with the
dependencies of the main [README](../README.md) (Section 2).

## Conventions

- **Submit from the repository root**: `sbatch [site flags] blanca/<script>.sh [arguments]`. Each script finds
  the repository as `$WM_REPO`, default the submission directory, and sources [`env.sh`](env.sh).
- **Site flags**: the `#SBATCH` headers request only resources (tasks, CPUs per task, memory, time;
  `--exclusive --mem=0` = one whole node). Give account, partition and QoS with `-A`, `-p`, `--qos`, or set
  `SBATCH_ACCOUNT`, `SBATCH_PARTITION`, `SBATCH_QOS` in your shell. Command-line flags override the header.
- **Folders** (from `env.sh`; set any of them before submitting): `WM_ROOT` (default: the repository's
  parent), `WM_SW` (dependencies, Python environment), `WM_DATA` (ERA5 data, meshes, region labels), `WM_RUNS`
  (fits and sampling runs, `$WM_RUNS/<name>_<job id or tag>`), `WM_SCRATCH` (benchmarks and validations),
  `PYENV` (Python environment), `WM_MODULES` (environment modules; the default names are CURC's).
- **Logs**: `<job name>_<job id>.log` in the submission directory (`-o` changes it).
- **Parameter files**: `wm_prm IN OUT` (defined in `env.sh`) copies a `.prm` file, filling in the placeholders
  `@WM_DATA@` and `@WM_REPO@` of its mesh path.
- **AMD nodes**: MKL takes a slow generic path on AMD EPYC. The heavy scripts preload
  `TLR_PRELOAD_FIRST` (default `$WM_SW/fakeintel/libfakeintel.so`, built from
  `int mkl_serv_intel_cpu_true(void) { return 1; }`); set it empty on Intel nodes.
- **TLR server binary**: `TLR_BINARY` (default `solver/build_alpine/source/mpi_main_tlr_mle` in most scripts).

## Scripts

| Script | Purpose | Resources | Flags on CURC Alpine (example) |
|---|---|---|---|
| `env.sh` | environment, sourced by every script | — | — |
| `setup_pyenv.sh` | Python environment `$PYENV` (run with `bash`) | — | — |
| `build_deps.sh` | deal.II and its dependencies from tarballs in `$WM_SW/src` | 64 CPUs, 180 GB | `-p acpu --qos=cpu-normal` |
| `build_solver.sh [h2opus]` | H2OPUS, then `mpi-tests` and `mpi_main_likelihood` in `solver/build` | 32 CPUs | `-p acpu --qos=cpu-normal` |
| `build_solver_alpine.sh` | `mpi_main_tlr_mle` in `solver/build_alpine` (`BUILD_DIR`, `MAKE_NP`) | 32 CPUs | `-p acpu --qos=cpu-normal` |
| `prep_c8.sh`, `prep_detrend.sh` | continental data: relabelled mesh, Helmert or detrended contrasts | 2 CPUs | `-p acompile --qos=compile` |
| `prep_g9.sh` | geography regions, relabelled mesh, starting values, figure | 2 CPUs, 250 GB | `-p amem --qos=mem-normal` |
| `regions_cluster.sh`, `regions_by_month.sh`, `month_contrast.sh` | data-driven regions and their diagnostics | 4 CPUs | `-p acompile --qos=compile` |
| `figure_c8.sh`, `figure_c8_paper.sh` | Fig. 8 (and its screen version) | 1–4 CPUs | `-p acompile --qos=compile` |
| `figure_samples.sh RUN FINAL OUT [--paper]` | model-check figures of the earlier fits from a sampling run | 4 CPUs | `-p acompile --qos=compile` |
| `run_mle_c8_buffer_alpine.sh TAG` | the eight-region fit of the paper (Table 1): observations at distance ≥ 4 from the boundary, region-dependent nuggets, detrended contrasts (`INIT`, `MESH_FILE`, `RHOBEG`, …) | one exclusive 64-core node, about 20 h | `-p amem --qos=mem-long` |
| `final_eval_c8_buffer_alpine.sh "HISTORIES" TAG [N]` | re-evaluation of the best point (Table 1), validation, `N` samples and the model-check figures (Fig. 9, Fig. S4); `POINT_JSON`, `MESH_FILE`, `FIG_ARGS` | 48 cores, 700 GB | `-p amem --qos=mem-normal` |
| `figure_samples_alpine.sh RUN` | redraws Fig. 9 and Fig. S4 from `RUN/sample/samples.npz` (`FIG_ARGS`, e.g. `--match --no_ratio --n_show 5 --only maps`; `OUT`) | 4 cores, 240 GB with 20,000 samples | `-p amem --qos=mem-normal` |
| `mesh_c8_alpine.sh` | the continental mesh with the eight regions at another resolution or frame width (`H`, `H_EXT`, `PAD`, `TAG`) | 4 CPUs, 64 GB | `-p amem --qos=mem-normal` |
| `run_mle_c8_alpine.sh TAG`, `run_mle_g9_alpine.sh TAG` | continental fits (eight data-driven / nine geography regions) | one exclusive 64-core node, up to 7 days | `-p amem --qos=mem-long` |
| `run_mle_c8_norm_alpine.sh TAG` | eight-region fit of the normalized model (`solver/build_norm`) | one exclusive 64-core node | `-p amem --qos=mem-long` |
| `final_eval_alpine.sh c8\|g9 HISTORY` | high-accuracy re-evaluation of the best point of the earlier fits | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `sample_alpine.sh c8\|g9 POINT [N]` | samples of a fitted model and the figures | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `selfcheck_alpine.sh c8\|g9 RUN FINAL` | samples used as data: the scales must come back | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `rerun_old_alpine.sh sampling\|mafit` | region-aware re-runs of Sections 5.2.2, 5.2.3, 5.3.1 and S2 | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `rerun_nested_fixed_alpine.sh NESTED_DIR [NSETS]` | Supplement S2 with the noise level fixed at its true value: three starts on the data set of `rerun_old_alpine.sh sampling`, `NSETS` (default 19) further data sets with one start each, log-likelihood at the true parameters, summary over the data sets | 48 CPUs | `-p amem --qos=mem-normal --mem=240G` |
| `profile_kappa_alpine.sh`, `test_norm_alpine.sh`, `alpine_point_test.sh` | checks of the normalized model and of one evaluation | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `run_mle_c8.sh`, `run_mle_g9_u16.sh`, `run_mle_b7.sh`, `run_mle_large.sh`, `final_eval_u16.sh` | earlier fits and evaluations with 32 ranks × 3 threads (first legs of the c8 and g9 searches; other region schemes) | 96 CPUs, 420 GB | a partition with ≥ 96-core nodes |
| `bench_own.sh`, `bench_large.sh`, `bench_duffy.sh`, `bench_duffy2.sh` | benchmarks of the TLR engine and the near-field quadrature | 64–96 CPUs, 300–480 GB | a partition with ≥ 96-core nodes |
| `choose_route_alpine.sh [c8\|g9\|ma]` | times `--assembly=direct` and `h2` (one outer step, one inner evaluation, peak memory) and writes the recommended route to `$WM_RUNS/assembly.txt` | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `validate_direct.sh`, `validate_ma.sh` | direct vs. H² assembly; TLR server vs. the collocation likelihood | 32 CPUs, 64 GB | `-p acpu --qos=cpu-normal` |
| `h2r_validate.sh [tests]` | builds `solver/build_h2r`; compares `--assembly=h2` and `h2dense` with `direct` (dense A, log det, log-likelihood) | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `h2t_timing.sh [tests] [configs]` | phase timings of `direct` and `h2` for several ranks × threads splits | one exclusive 64-core node | `-p amem --qos=mem-normal` |
| `h2t_scale.sh [refinements]` | `h2` on the c8 mesh refined (N ≈ 236k at one refinement) | one exclusive node, ≈ 600 GB, 6 h | `-p amem --qos=mem-normal` |
| `h2r_threshold.sh` | coupling threshold of `h2dense` (two builds, `H2R_BIN_A`, `H2R_BIN_B`) | one exclusive node | `-p amem --qos=mem-normal` |
| `h2r_check.py` | comparisons used by the four H² scripts | — | — |

On CURC add `-A <account>` to every line, e.g. `sbatch -A <account> -p amem --qos=mem-normal blanca/sample_alpine.sh c8 …`.
