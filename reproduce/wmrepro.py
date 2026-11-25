"""Helpers of the reproduction notebooks.

* where the saved results are (``ROOT``) and which runs produced the paper (``RUNS``);
* running the repository's figure scripts with the current interpreter (``script``);
* the tables of the paper, built from the JSON results of the fits (``table_*``);
* comparisons with the numbers printed in the paper (``check``).

Results root, in this order:
  1. ``$WM_RESULTS``;
  2. ``reproduce/results`` if it holds ``runs/`` or ``data/`` (filled by ``fetch_results.sh``);
  3. ``$WM_ROOT`` (default: the folder above the repository) if it holds ``runs/``, the layout of
     ``blanca/env.sh`` (as on CU Boulder CURC, where the saved results live).
Figures are written to ``$WM_OUT`` (default ``reproduce/output``).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPRO = Path(__file__).resolve().parent
REPO = REPRO.parent
# project folder of blanca/env.sh: the repository, data/ and runs/ side by side
WM_ROOT = Path(os.environ.get("WM_ROOT", REPO.parent))
OUT = Path(os.environ.get("WM_OUT", REPRO / "output"))
# the paper's own figures (the repository sits in <paper>/code/Whittle_Matern_sampling)
PAPER_FIGURES = Path(os.environ.get("WM_PAPER_FIGURES", REPO.parent.parent / "figures"))
DEG_KM = 111.19  # one degree of great-circle arc in km (projected units of the continental domain)


def results_root():
    env = os.environ.get("WM_RESULTS")
    if env:
        return Path(env)
    local = REPRO / "results"
    if (local / "runs").is_dir() or (local / "data").is_dir():
        return local
    if (WM_ROOT / "runs").is_dir():
        return WM_ROOT
    return local


ROOT = results_root()

# Runs (Slurm job ids) behind the paper's figures and tables, relative to ROOT.
RUNS = dict(
    sampling="runs/rerun_old_36275497",     # Figs 4, 5, S3, S4 (samples); Supplement S2 (Table S1)
    coastal_fit="runs/rerun_old_36275675/mafit",  # Table 1 (three starts fit0..fit2)
    c8_final="runs/final_c8_36271015",      # Table 2 (high-accuracy re-evaluation of the best point)
    c8_samples="runs/sample_c8_36271206",   # Figs 7-9 (450 samples at the estimate)
    c8_selfcheck="runs/selfcheck_c8_36272920",  # samples used as data (in-text check)
    g9_final="runs/final_g9_29941068",      # geography model (in-text log-likelihood)
    c8_legs=("runs/mle_c8_r1", "runs/mle_c8_r2", "runs/mle_c8_r3"),  # the three legs of the c8 search
    era5_B="data/era5_B",                   # continental observations, meshes, regions
    era5_raw="data/era5_raw",               # raw ERA5 files (Fig. 6 only)
)

# Figure numbers of the paper -> file name in the paper's figures/ folder
PAPER_FILES = {
    "Fig. 1": "hmatrix_tlr_cartoon.pdf", "Fig. 2": "selfconv_2d.pdf",
    "Fig. 3": "experiment_b_sl0.55_sr0.9_k0.7.pdf", "Fig. 4": "experiment_c_mean_sample_regionaware.pdf",
    "Fig. 5": "experiment_a_mean_sample_regionaware.pdf", "Fig. 6": "era5_B_skt_regions8.pdf",
    "Fig. 7": "era5_B_samples_c8_maps.pdf", "Fig. 8": "era5_B_samples_c8_vario.pdf",
    "Fig. 9": "era5_B_samples_c8_sd.pdf", "Fig. S1": "nested_domain.pdf",
    "Fig. S2": "experiment_b_line_profiles.pdf", "Fig. S3": "experiment_c_profiles_regionaware.pdf",
    "Fig. S4": "experiment_a_profiles_regionaware.pdf", "Fig. S5": "ma_mesh_materialid.pdf",
    "Fig. S6": "era5_skt_realization.pdf",
}


# Inputs of every item (relative to ROOT; "repo:" = file of this repository) and its notebook.
_S = RUNS["sampling"]
ITEMS = {
    "Fig. 1": ("01", []),
    "Fig. 2": ("01", []),
    "Fig. 3": ("02", []),
    "Fig. 4": ("02", [f"{_S}/concentric/run/samples.npz", f"{_S}/concentric/points_meta.json"]),
    "Fig. 5": ("02", [f"{_S}/ma/run/samples.npz", f"{_S}/ma/points_meta.json"]),
    "Table 1": ("03", [f"{RUNS['coastal_fit']}/fit{k}/mle_result.json" for k in range(3)]),
    "Fig. 6": ("04", [f"{RUNS['era5_raw']}/e5.oper.an.sfc.128_235_skt.ll025sc.2023070100_2023073123.nc",
                      f"{RUNS['era5_raw']}/e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc",
                      f"{RUNS['era5_raw']}/e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc",
                      "data/era5_large/smoothness_map.npz", f"{RUNS['era5_B']}/regions/regions_cluster.npz"]),
    "Table 2": ("04", [f"{RUNS['c8_final']}/final_point.json"]),
    "Figs. 7-9": ("04", [f"{RUNS['c8_samples']}/samples.npz", f"{RUNS['c8_final']}/final_point.json",
                         f"{RUNS['era5_B']}/obs_replicates_helmert.txt"]),
    "Fig. S1": ("05", []),
    "Table S1": ("05", [f"{_S}/nested/fit{k}/mle_result.json" for k in range(3)]),
    "Fig. S2": ("02", []),
    "Fig. S3": ("02", [f"{_S}/concentric/run/samples.npz"]),
    "Fig. S4": ("02", [f"{_S}/ma/run/samples.npz"]),
    "Fig. S5": ("02", ["repo:solver/resources/gmsh/ma_domain_fine.vtk"]),
    "Fig. S6": ("03", ["repo:inverse_problem/mle/era5_ma_skt_20230715_18utc.nc",
                       "repo:inverse_problem/mle/era5_ma_july_skt_monthly.nc"]),
}
NO_SOURCE = {"Fig. 1": "schematic; no source in the repository",
             "Fig. 2": "no plotting script; convergence data not archived (recompute with mpi-tests)",
             "Fig. 3": "VTU output of the square sampling run not archived (recompute)",
             "Fig. S2": "VTU output of the square sampling run not archived (recompute)"}


def status():
    """Which items can be regenerated from the saved results found under ROOT."""
    rows = []
    for item, (nb, req) in ITEMS.items():
        miss = [r for r in req if not (REPO / r[5:] if r.startswith("repo:") else ROOT / r).exists()]
        if item in NO_SOURCE:
            st = "gap: " + NO_SOURCE[item]
        elif miss:
            st = "missing inputs: " + ", ".join(Path(m).name for m in miss)
        else:
            st = "ready"
        rows.append([item, nb, st])
    show_md(markdown_table(["Item", "Notebook", "Status"], rows))
    return rows


# ---------------------------------------------------------------------------------------- paths
def path(rel, required=True):
    """Absolute path of a saved result (relative to ROOT); a clear error if it is missing."""
    p = Path(rel) if os.path.isabs(str(rel)) else ROOT / rel
    if required and not p.exists():
        raise FileNotFoundError(
            f"{p} not found.\n  Results root: {ROOT}\n  Fetch the saved results with "
            f"`bash reproduce/fetch_results.sh` (see reproduce/README.md), set WM_RESULTS, "
            f"or run the notebook where the results are (WM_ROOT).")
    return p


def have(*rels):
    """True if every saved result exists."""
    return all((Path(r) if os.path.isabs(str(r)) else ROOT / r).exists() for r in rels)


def out(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def info():
    print(f"repository     : {REPO}")
    print(f"results root   : {ROOT}  ({'found' if ROOT.exists() else 'MISSING'})")
    print(f"output folder  : {OUT}")
    print(f"paper figures  : {PAPER_FIGURES}  ({'found' if PAPER_FIGURES.exists() else 'not found'})")
    print(f"python         : {sys.executable} {sys.version.split()[0]}")


# ------------------------------------------------------------------------------------ running
def run(cmd, cwd=None, env=None, quiet=False):
    """Run a command; print its output; raise if it fails."""
    cmd = [str(c) for c in cmd]
    e = dict(os.environ)
    e.setdefault("MPLBACKEND", "Agg")
    if env:
        e.update({k: str(v) for k, v in env.items()})
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=e, capture_output=True, text=True)
    text = (r.stdout or "") + (r.stderr or "")
    if not quiet or r.returncode != 0:
        lines = text.strip().splitlines()
        print("\n".join(lines[-40:]))
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}")
    return text


def script(rel, *args, cwd=None, env=None, quiet=False):
    """Run a Python script of the repository (path relative to the repository root)."""
    return run([sys.executable, REPO / rel, *args], cwd=cwd or OUT, env=env, quiet=quiet)


def stage_rerun(case):
    """A directory in the layout read by inverse_problem/rerun_old/make_rerun_figures.py, linking the saved
    files of a sampling re-run.  The saved points_meta.json holds the absolute path of the mesh on the machine of the run; if that
    path does not exist here, the staged copy points at the mesh of this repository."""
    rel = f"{RUNS['sampling']}/{case}"
    src = path(rel)
    for f in ("obs_coords.txt", "params.json", "points_meta.json", "run/samples.npz"):
        path(f"{rel}/{f}")
    st = out(f"stage_{case}")
    (st / "run").mkdir(parents=True, exist_ok=True)
    for f in ("obs_coords.txt", "params.json", "run/samples.npz"):
        link = st / f
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src / f)
    with open(src / "points_meta.json") as f:
        meta = json.load(f)
    if "mesh" in meta and not Path(meta["mesh"]).exists():
        meta["mesh"] = str(REPO / "solver" / "resources" / "gmsh" / Path(meta["mesh"]).name)
        print(f"mesh path of points_meta.json -> {meta['mesh']}")
    with open(st / "points_meta.json", "w") as f:
        json.dump(meta, f)
    return st


# ------------------------------------------------------------------------------------ display
def show(*files, width=900):
    """Display PNG figures in the notebook (and print their paths)."""
    try:
        from IPython.display import Image, display
        in_notebook = True
    except ImportError:
        in_notebook = False
    for f in files:
        f = Path(f)
        print(f"  {f}  ({f.stat().st_size / 1e3:.0f} kB)" if f.exists() else f"  {f}  MISSING")
        if in_notebook and f.exists() and f.suffix.lower() == ".png":
            display(Image(filename=str(f), width=width))


def paper_file(fig):
    """The paper's PDF of a figure ('Fig. 4'), or None if the paper folder is not available."""
    p = PAPER_FIGURES / PAPER_FILES[fig]
    return p if p.exists() else None


def show_md(text):
    try:
        from IPython.display import Markdown, display
        display(Markdown(text))
    except ImportError:
        print(text)


# ------------------------------------------------------------------------------------- checks
def check(label, value, paper, digits=None, tol=None):
    """Compare a recomputed number with the paper's: same value when rounded to `digits` decimals,
    or relative difference below `tol`."""
    if digits is not None:
        ok = round(value, digits) == round(paper, digits)
        shown = f"{value:.{digits}f}"
    else:
        ok = abs(value - paper) <= (tol or 1e-9) * max(1.0, abs(paper))
        shown = f"{value:.6g}"
    print(f"  {'ok ' if ok else 'DIFF'}  {label:<44s} recomputed {shown:>12s}   paper {paper}")
    return ok


def markdown_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def load_json(rel):
    with open(path(rel)) as f:
        return json.load(f)


def history(rel):
    """Records of a history.jsonl (one JSON object per outer/inner evaluation)."""
    with open(path(rel)) as f:
        return [json.loads(l) for l in f if l.strip()]


# ------------------------------------------------------------------------------------- tables
def fit_results(run_dir, n=3):
    """Best points of the starts fit0..fit{n-1} of a re-run (mle_result.json)."""
    return [load_json(f"{run_dir}/fit{k}/mle_result.json")["best"] for k in range(n)]


TABLE1_PAPER = dict(s_land=0.671, s_water=0.756, nu_land=0.343, nu_water=0.511, kappa_land=0.005, kappa_water=0.005,
                    mu_land=0.206, mu_water=0.239, eta=0.052, loglik=-6021.87)


def table_coastal():
    """Table 1: ERA5 estimates for the coastal land--water domain (three starts, best reported)."""
    starts = fit_results(RUNS["coastal_fit"])
    best = max(starts, key=lambda b: b["loglik"])
    rows = []
    for r in ("land", "water"):
        s, k = best[f"s_{r}"], best[f"kappa_{r}"]
        rows.append([r.capitalize(), f"{s:.3f}", f"{2 * s - 1:.3f}",
                     f"{k:.3f}" + ("†" if k <= 0.005 * (1 + 1e-9) else ""), f"{best[f'mu_{r}']:.3f}"])
    show_md(markdown_table(["", "ŝ", "ν̂ = 2ŝ−1", "κ̂", "μ̂"], rows) +
            f"\nrelative nugget η̂ = {best['eta']:.3f}, log-likelihood {best['loglik']:.2f}")
    print("starts (s_land, s_water, mu_land, mu_water, eta, loglik):")
    for k, b in enumerate(starts):
        print(f"  fit{k}: {b['s_land']:.4f} {b['s_water']:.4f} {b['mu_land']:.4f} {b['mu_water']:.4f} "
              f"{b['eta']:.4f} {b['loglik']:.3f}")
    return best, starts


C8_NAMES = ["cold_land", "highplains", "midlat_land", "subtrop_land", "lakes_stl", "shelf", "subtrop_sea", "tropical"]
C8_LABELS = ["Cold continental land", "Western high plains", "Mid-latitude land", "Subtropical land",
             "Great Lakes & St. Lawrence", "Shelf and coastal water", "Subtropical Atlantic & Gulf", "Tropical sea"]
TABLE2_PAPER = dict(
    n_o=[5423, 2575, 6729, 2129, 895, 4268, 10291, 6591],
    s=[0.786, 0.645, 0.883, 0.731, 0.645, 0.863, 0.990, 0.990],
    nu=[0.57, 0.29, 0.77, 0.46, 0.29, 0.73, 0.98, 0.98],
    kappa=[0.0050, 0.0336, 0.0546, 0.0192, 0.0352, 0.0749, 0.4746, 0.4634],
    rho_km=[None, 5040, 5046, 11119, 4806, 3576, 656, 672],  # None: "> 10^4"
    mu=[0.778, 0.782, 0.763, 0.771, 0.650, 0.800, 1.060, 1.338],
    eta=0.0081, sigma_o=0.102, loglik=550459.0)


def practical_range_km(s, kappa):
    return math.sqrt(8 * (2 * s - 1)) / kappa * DEG_KM


def table_continental(final=None, s_hi=0.99, k_lo=0.005):
    """Table 2: eight-region estimates from final_point.json (n_{o,r} from its outer record)."""
    fp = load_json(final or f"{RUNS['c8_final']}/final_point.json")
    o = fp["outer"]
    rows = []
    for i, (n, lab) in enumerate(zip(C8_NAMES, C8_LABELS)):
        s, k, mu = fp[f"s_{n}"], fp[f"kappa_{n}"], fp[f"mu_{n}"]
        rho = practical_range_km(s, k)
        rows.append([lab, f"{int(o[f'n_region_{i}']):,}", f"{s:.3f}" + ("†" if s >= s_hi - 1e-9 else ""),
                     f"{2 * s - 1:.2f}", f"{k:.4f}" + ("†" if k <= k_lo * (1 + 1e-9) else ""),
                     "> 10^4" if k <= k_lo * (1 + 1e-9) else f"{rho:,.0f}", f"{mu:.3f}"])  # range not identified at the bound
    show_md(markdown_table(["Region", "n_o,r", "ŝ", "ν̂", "κ̂", "ρ̂ (km)", "μ̂"], rows) +
            f"\nη̂ = {fp['eta']:.4f}, σ̂_o = {math.sqrt(fp['sigma2_o']):.3f} °C, "
            f"maximized log-likelihood {fp['loglik']:,.1f} (search value {fp['loglik_search']:,.1f})")
    return fp


def check_table2(fp):
    ok = True
    o = fp["outer"]
    P = TABLE2_PAPER
    for i, n in enumerate(C8_NAMES):
        s, k, mu = fp[f"s_{n}"], fp[f"kappa_{n}"], fp[f"mu_{n}"]
        ok &= check(f"n_o {n}", o[f"n_region_{i}"], P["n_o"][i], digits=0)
        ok &= check(f"s {n}", s, P["s"][i], digits=3)
        ok &= check(f"nu {n}", 2 * s - 1, P["nu"][i], digits=2)
        ok &= check(f"kappa {n}", k, P["kappa"][i], digits=4)
        if P["rho_km"][i] is not None:
            ok &= check(f"range km {n}", practical_range_km(s, k), P["rho_km"][i], digits=0)
        ok &= check(f"mu {n}", mu, P["mu"][i], digits=3)
    ok &= check("eta", fp["eta"], P["eta"], digits=4)
    ok &= check("sigma_o", math.sqrt(fp["sigma2_o"]), P["sigma_o"], digits=3)
    ok &= check("log-likelihood", fp["loglik"], P["loglik"], digits=1)
    return ok


TABLES1_PAPER = dict(s_core=0.814, s_ring=0.636, kappa_core=1.17, kappa_ring=3.59, mu_core=0.907, mu_ring=1.789,
                     sigma_o=0.101, loglik=51625.99)
TABLES1_TRUE = dict(s_core=0.80, s_ring=0.62, kappa_core=1.00, kappa_ring=3.00, mu_core=1.00, mu_ring=2.00, sigma_o=0.100)


def table_synthetic():
    """Table S1: synthetic nested-disk experiment, true vs. estimated (three starts, best reported)."""
    starts = fit_results(f"{RUNS['sampling']}/nested")
    best = max(starts, key=lambda b: b["loglik"])
    est = dict(best, sigma_o=math.sqrt(best["sigma2_o"]))
    cols = ["s_core", "s_ring", "kappa_core", "kappa_ring", "mu_core", "mu_ring", "sigma_o"]
    fmt = dict(s_core=3, s_ring=3, kappa_core=2, kappa_ring=2, mu_core=3, mu_ring=3, sigma_o=3)
    rows = [["True"] + [f"{TABLES1_TRUE[c]:.{fmt[c]}f}" for c in cols],
            ["Estimated"] + [f"{est[c]:.{fmt[c]}f}" for c in cols]]
    show_md(markdown_table([""] + ["s_core", "s_ring", "κ_core", "κ_ring", "μ_core", "μ_ring", "σ_o"], rows) +
            f"\nlog-likelihood {best['loglik']:.2f}")
    print("log-likelihood of the three starts:", [round(b["loglik"], 2) for b in starts])
    return est, starts
