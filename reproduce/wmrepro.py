"""Helpers of the reproduction notebooks.

* ``setup``: the seeds of the paper and the way the jobs are launched, passed to the shell cells as environment
  variables;
* where every step writes its output (``RUNS``, ``DATA``, ``OUT``);
* running the repository's figure scripts with the current interpreter (``script``) and showing the result;
* the tables of the paper, built from the files the jobs write (``table_era5``, ``table_synthetic``);
* comparisons with the numbers printed in the paper (``check``).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPRO = Path(__file__).resolve().parent
REPO = REPRO.parent
WM_ROOT = Path(os.environ.get("WM_ROOT", REPO.parent))          # data/ and runs/ live next to the repository
RUNS = Path(os.environ.get("WM_RUNS", WM_ROOT / "runs"))
DATA = Path(os.environ.get("WM_DATA", WM_ROOT / "data"))
PAPER = RUNS / "paper"                                          # every step of the notebooks writes below here
OUT = Path(os.environ.get("WM_OUT", REPRO / "output"))          # figures drawn by the notebooks

# Seeds used for the paper.  Keep them to obtain the paper's samples; change them to draw new ones.
SEEDS = {
    "SEED_CONCENTRIC": 20261124,   # 300 samples on the concentric disks (Figs. 4, S3)
    "SEED_MA": 20261125,           # 300 samples on the land-water domain (Figs. 6, 7)
    "SEED_NESTED": 20261020,       # the synthetic data set of Supplement S2 (Fig. S1, Table S1)
    "SEED_BASE": 20261100,         # further synthetic data sets: seed SEED_BASE + i, i = 1..19 (Table S1)
    "SEED": 20261124,              # 20,000 samples of the fitted ERA5 model (Fig. 9, Fig. S4)
}
# Seeds fixed in the compiled solver (not settable; listed for completeness):
FIXED_SEEDS = {
    "white noise of mpi-tests (Figs. 2, 3, S2)": "42 + 123456789 * MPI rank, so the samples depend on the number of ranks",
    "TLR sketches of Algorithm 1": "20261122",
    "model noise added to the ERA5 samples": "SEED + 7919",
    "semivariogram pair sampling of make_era5_samples_figure.py": "5 (--seed)",
}


def setup(seeds=None, launch="bash", tlr_binary=None, preload="", **env):
    """Export the seeds, the launcher and the paths for the shell cells (%%bash) of the notebooks.

    tlr_binary: the likelihood server used by every job (default: the build of 00_setup);
    preload: a library preloaded before MKL (empty by default; see the main README, Section 3.2)."""
    seeds = {**SEEDS, **(seeds or {})}
    e = {"WM_REPO": REPO, "WM_ROOT": WM_ROOT, "WM_RUNS": RUNS, "WM_DATA": DATA, "PAPER_RUNS": PAPER,
         "LAUNCH": launch, "TLR_PRELOAD_FIRST": preload,
         "TLR_BINARY": tlr_binary or REPO / "solver" / "build_alpine" / "source" / "mpi_main_tlr_mle",
         **seeds, **env}
    for k, v in e.items():
        os.environ[k] = str(v)
    os.environ.setdefault("MPLBACKEND", "Agg")
    PAPER.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"repository : {REPO}")
    print(f"data       : {DATA}")
    print(f"runs       : {PAPER}  (every step writes below this folder)")
    print(f"launcher   : {launch}")
    print("seeds      : " + ", ".join(f"{k}={v}" for k, v in seeds.items()))
    changed = {k: v for k, v in seeds.items() if v != SEEDS[k]}
    if changed:
        print("NOTE: these seeds differ from the paper's, so the samples will differ:", changed)


# ------------------------------------------------------------------------------------ running
def run(cmd, cwd=None, quiet=False):
    """Run a command; print the end of its output; raise if it fails."""
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    text = (r.stdout or "") + (r.stderr or "")
    if not quiet or r.returncode != 0:
        print("\n".join(text.strip().splitlines()[-30:]))
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}")
    return text


def script(rel, *args, cwd=None, quiet=False):
    """Run a Python script of the repository (path relative to the repository root)."""
    return run([sys.executable, REPO / rel, *args], cwd=cwd or OUT, quiet=quiet)


def need(*paths):
    """Stop with a clear message if a step has not been run yet."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("run the steps above first; missing:\n  " + "\n  ".join(missing))


def out(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def show(*files, width=900):
    """Display PNG figures in the notebook (and print their paths)."""
    try:
        from IPython.display import Image, display
    except ImportError:
        display = None
    for f in map(Path, files):
        print(f"  {f}" + ("" if f.exists() else "  MISSING"))
        if display and f.exists() and f.suffix.lower() == ".png":
            display(Image(filename=str(f), width=width))


def show_md(text):
    try:
        from IPython.display import Markdown, display
        display(Markdown(text))
    except ImportError:
        print(text)


def markdown_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def check(label, value, paper, digits):
    """Compare a reproduced number with the paper's (same value when rounded to `digits` decimals)."""
    ok = round(value, digits) == round(paper, digits)
    print(f"  {'ok  ' if ok else 'DIFF'}  {label:<40s} reproduced {value:>12.{digits}f}   paper {paper}")
    return ok


# ------------------------------------------------------------------------------------- Table 1
DEG_KM = 111.19   # one degree of great-circle arc in km (projected units of the continental domain)
C8_NAMES = ["cold_land", "highplains", "midlat_land", "subtrop_land", "lakes_stl", "shelf", "subtrop_sea", "tropical"]
C8_LABELS = ["Cold continental land", "Western high plains", "Mid-latitude land", "Subtropical land",
             "Great Lakes & St. Lawrence", "Shelf and coastal water", "Subtropical Atlantic & Gulf", "Tropical sea"]
TABLE1_PAPER = dict(
    n_o=[2636, 997, 6110, 785, 601, 3183, 8314, 3274],
    s=[0.797, 0.643, 0.779, 0.564, 0.558, 0.811, 0.988, 0.990],
    kappa=[0.005, 0.009, 0.019, 0.015, 0.005, 0.017, 0.334, 0.445],
    rho_km=[47535, 18040, 12577, 7502, 20470, 14408, 931, 700],
    mu=[1.215, 1.203, 1.267, 1.421, 1.040, 1.465, 1.699, 2.093],
    sigma_o=[0.028, 0.071, 0.041, 0.208, 0.238, 0.022, 0.001, 0.001],
    loglik=1367737.5)


def practical_range_km(s, kappa):
    return math.sqrt(8 * (2 * s - 1)) / kappa * DEG_KM


def table_era5(final_point, compare=True):
    """Table 1 from final_point.json of the final evaluation; compared with the paper's values."""
    fp = json.load(open(final_point))
    o = fp["outer"]
    rows, ok = [], True
    P = TABLE1_PAPER
    for i, (n, lab) in enumerate(zip(C8_NAMES, C8_LABELS)):
        s, k, mu = fp[f"s_{n}"], fp[f"kappa_{n}"], fp[f"mu_{n}"]
        so = math.sqrt(fp.get(f"sigma2_o_{n}", fp["sigma2_o"]))
        rows.append([lab, f"{int(o[f'n_region_{i}']):,}", f"{s:.3f}", f"{2 * s - 1:.2f}", f"{k:.3f}",
                     f"{practical_range_km(s, k):,.0f}", f"{mu:.3f}", f"{max(so, 0.001):.3f}"])
        if compare:
            ok &= check(f"n_o,r {n}", o[f"n_region_{i}"], P["n_o"][i], 0)
            ok &= check(f"s {n}", s, P["s"][i], 3)
            ok &= check(f"kappa {n}", k, P["kappa"][i], 3)
            ok &= check(f"mu {n}", mu, P["mu"][i], 3)
            ok &= check(f"sigma_o {n}", max(so, 0.001), P["sigma_o"][i], 3)
    show_md(markdown_table(["Region", "n_o,r", "ŝ", "ν̂", "κ̂", "ρ̂ (km)", "μ̂", "σ̂_o (°C)"], rows) +
            f"\nmaximized log-likelihood {fp['loglik']:,.1f}")
    if compare:
        ok &= check("log-likelihood", fp["loglik"], P["loglik"], 1)
        print("all entries agree with Table 1" if ok else "some entries differ from Table 1")
    return fp


# ------------------------------------------------------------------------------------ Table S1
TABLES1_PAPER = dict(true=[0.80, 0.62, 1.00, 3.00, 1.00, 2.00],
                     mean=[0.799, 0.619, 0.96, 2.99, 1.005, 2.007],
                     sd=[0.005, 0.005, 0.16, 0.27, 0.031, 0.075])
TABLES1_DIGITS = [3, 3, 2, 2, 3, 3]


def table_synthetic(summary, compare=True):
    """Table S1 from summary.json of rerun_nested_fixed_alpine.sh (20 data sets, noise level known)."""
    S = json.load(open(summary))
    keys = S["keys"]
    fmt = lambda v, d: f"{v:.{d}f}"
    rows = [["True"] + [fmt(S["true"][k], d) for k, d in zip(keys, TABLES1_DIGITS)],
            ["Mean of the estimates"] + [fmt(v, d) for v, d in zip(S["mean"], TABLES1_DIGITS)],
            ["Standard deviation"] + [fmt(v, d) for v, d in zip(S["sd"], TABLES1_DIGITS)]]
    show_md(markdown_table(["", "s_core", "s_ring", "κ_core", "κ_ring", "μ_core", "μ_ring"], rows) +
            f"\n{len(S['rows'])} data sets")
    if compare:
        ok = True
        for row in ("mean", "sd"):
            for k, v, p, d in zip(keys, S[row], TABLES1_PAPER[row], TABLES1_DIGITS):
                ok &= check(f"{row} {k}", v, p, d)
        print("all entries agree with Table S1" if ok else "some entries differ from Table S1")
    return S
