# Reproduction notebooks

One JupyterLab notebook per section of the paper. Each one redraws the section's figures and tables from
saved results, and documents the cluster job that recomputes those results.

| Notebook | Paper items | Needs |
|---|---|---|
| [`00_overview.ipynb`](00_overview.ipynb) | status of every item, runs behind the paper | — |
| [`01_sec2_sec5_1_methods_convergence.ipynb`](01_sec2_sec5_1_methods_convergence.ipynb) | Fig. 1, Fig. 2, 1D rates of Section 5.1.2 | (gaps: no source or data; see below) |
| [`02_sec5_2_sampling.ipynb`](02_sec5_2_sampling.ipynb) | Figs. 3–5, S2–S5 | `runs/rerun_old_36275497/{concentric,ma}` (Figs. 4, 5, S3, S4); repository mesh (Fig. S5) |
| [`03_sec5_3_1_era5_coastal.ipynb`](03_sec5_3_1_era5_coastal.ipynb) | Table 1, Fig. S6 | `runs/rerun_old_36275675/mafit`; repository NetCDF files (Fig. S6) |
| [`04_sec5_3_2_era5_continental.ipynb`](04_sec5_3_2_era5_continental.ipynb) | Fig. 6, Table 2, Figs. 7–9, in-text numbers | `runs/final_c8_36271015`, `runs/sample_c8_36271206`, `data/era5_B`; raw ERA5 for Fig. 6 |
| [`05_supp_S2_synthetic.ipynb`](05_supp_S2_synthetic.ipynb) | Fig. S1, Table S1 | `runs/rerun_old_36275497/nested` (Fig. S1 runs without it) |

Every item has a *Regenerate* cell. It calls the repository's own figure script (e.g.
`inverse_problem/era5_large/make_era5_samples_figure.py`), or builds the table from the fit's JSON, and
writes into `reproduce/output/`. Next to it, a *Recompute* block (Markdown, never run automatically)
gives the Slurm job that produced the saved results. **ok**/**DIFF** lines compare recomputed numbers with
the values printed in the paper.

## 1. Environment

Conda or mamba:

```bash
mamba env create -f reproduce/environment.yml
conda activate wm-repro
```

or pip:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r reproduce/requirements.txt
```

The notebooks need numpy, scipy, matplotlib, xarray and netCDF4 (Python ≥ 3.9). They were checked with
Python 3.10, numpy 2.2, scipy 1.15, matplotlib 3.10 and xarray 2025.6. Neither the solver nor MPI is needed
to redraw figures; recomputing results needs the solver build of the main [README](../README.md).

## 2. Saved results

`wmrepro.py` resolves the results root in this order:

1. `$WM_RESULTS`;
2. `reproduce/results/` if it holds `runs/` or `data/`;
3. `$WM_ROOT`, by default the folder above the repository, if it holds `runs/`. This is the layout of
   `blanca/env.sh`, so on the cluster where the results were computed the notebooks read them in place.

To work on a laptop, copy the needed subset (≈380 MB) from the cluster, keeping its layout:

```bash
export WM_REMOTE=<user>@login.rc.colorado.edu     # the cluster that holds the results
bash reproduce/fetch_results.sh                   # results and derived data
bash reproduce/fetch_results.sh --with-raw        # + 1.1 GB of raw ERA5 files (Fig. 6 only)
bash reproduce/fetch_results.sh --list            # the file list
```

`WM_REMOTE` (`<user>@<login host>`, required), `WM_REMOTE_ROOT` (default `/projects/<user>/whittle_matern`)
and `WM_SSH` name the source. For an existing ssh control socket, for example:

```bash
WM_REMOTE=<user>@login.rc.colorado.edu WM_SSH="ssh -o ControlPath=/tmp/cu-%r@%h:%p" bash reproduce/fetch_results.sh
```

`WM_OUT` changes the output folder (default `reproduce/output/`). `WM_PAPER_FIGURES` points at the paper's
`figures/` folder (default: two levels above the repository), so the notebooks can name the paper's PDF of
each figure.

## 3. Launching JupyterLab

**Laptop:**

```bash
cd <repo>/reproduce && jupyter lab
```

**CURC, Open OnDemand:** start a JupyterLab session (Alpine), add the `wm-repro` environment as a kernel
(`python -m ipykernel install --user --name wm-repro`), open `reproduce/` in the repository on `/projects`,
and run the notebooks. The results are read in place.

**CURC, through an ssh tunnel:** start JupyterLab inside a light job, not on a login node. For example
`sinteractive --partition=acompile --time=02:00:00 --ntasks=4`, then
`jupyter lab --no-browser --ip=$(hostname) --port=8899`, and on the laptop
`ssh -N -L 8899:<node>:8899 <user>@login.rc.colorado.edu`.

**Without Jupyter:** `python reproduce/run_notebooks.py [02 04 …]` runs the code cells of the notebooks in
order, headless (Agg backend), and reports each cell. This is how the notebooks were checked. With
`--inplace` it executes them through `nbclient` and saves the outputs into the notebooks.

## 4. What can and cannot be regenerated

| Item | State |
|---|---|
| Figs. 4, 5, S3, S4; Tables 1, 2, S1; Figs. 7–9 | regenerated from the saved CURC results |
| Figs. S1, S5, S6 | regenerated from files in the repository alone |
| Fig. 6 | regenerated on CURC, or locally after `fetch_results.sh --with-raw` |
| Fig. 1 | schematic; no source in the repository |
| Fig. 2 | no plotting script and no archived data; `01_…` computes panels (c, d) from recomputed logs (`WM_CONV_DIR`) |
| Figs. 3, S2 | the VTU output of the square sampling run is not archived; `02_…` redraws them once it is recomputed (`WM_SQUARE_RUN`) |
| 1D rates (Section 5.1.2) | MATLAB code in `1d_matern/`, not tracked by git; outputs not archived |

The numbers in the text of Sections 5.3.1, 5.3.2 and S2 (costs, log-likelihood differences, the model
checks, the warming trend, the region diagnostics) are recomputed and compared in notebooks 03–05.

**Check of 2026-11-24.** All six notebooks were run on CURC with `run_notebooks.py` (Alpine `acompile`, job
36303008, 82 s), using the drivers' Python environment (Python 3.10.2, numpy 2.2.6, matplotlib 3.10.9). Every
code cell ran, and all 122 comparisons with the paper agreed. The regenerated PNGs of Figs. 4–9, S3 and S4 are
byte-identical to the PNGs in the paper's `figures/` folder; Figs. S5 and S6 match the paper's PDFs visually.
JupyterLab itself and the environment files were not installed for this check, and `fetch_results.sh` was
only dry-run (all 41 files exist on CURC).
