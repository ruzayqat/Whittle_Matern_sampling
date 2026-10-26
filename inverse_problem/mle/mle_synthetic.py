#!/usr/bin/env python3
"""Synthetic maximum-likelihood experiment for the Section 5 (Algorithm 1)
scalable MLE.

The estimator is validated on synthetic data drawn from a KNOWN shape vector
theta* = (s(x), kappa(x)) that is piecewise constant on the mesh regions
(land = user_index {1,3}, water = user_index {2,4}).  The likelihood is the
TLR/Woodbury value produced by ``mpi_main_likelihood`` (loglik_tlr), i.e. the
Algorithm 1 evaluation only.

Pipeline
--------
1. *Data*: write a prm that fixes theta*, evaluates the reference marginal
   covariance C(theta*) at the observation locations, and dumps it.  Draw
   ``n_r`` independent, mean-zero replicates  y^(k) ~ N(0, C(theta*))  in
   NumPy (the "years" of David's summer-average model) and store them as the
   n_o x n_r replicate matrix.
2. *Fit*: minimise the negative log-likelihood  -loglik_tlr(theta)  over the
   shape vector with Nelder-Mead + random restarts.  The order s is
   reparametrised as  s = s_lo + (s_hi - s_lo) * sigmoid(z)  so that the
   Matern validity constraint  s > d/4 = 0.5  (in d = 2) is enforced, and
   kappa = exp(z) stays positive.

Each likelihood evaluation shells out to the solver binary (which computes the
Algorithm 1 TLR log-likelihood); no dense O(n_o^3) route is used inside the
optimiser.

The observation coordinates must all lie inside the mesh so that no point is
dropped (the reference-C rows then align one-to-one with the replicate rows).

Usage
-----
    python3 mle_synthetic.py generate   # build synthetic data from theta*
    python3 mle_synthetic.py fit        # run Nelder-Mead MLE
    python3 mle_synthetic.py all        # generate then fit
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

# --------------------------------------------------------------------------
# Environment / paths (edit here or via environment variables).
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
# Defaults: this repository's solver build and the toolchain of the machine used for the paper.
#   MLE_SOLVER_DIR  solver source directory      (default: <repo>/solver)
#   MLE_BUILD_DIR   CMake build directory         (default: $MLE_SOLVER_DIR/build)
#   MPIRUN          mpirun executable             (default: the paper machine's OpenMPI, else "mpirun")
#   MKL_LIB_DIR     MKL libraries preloaded for the solver run (skipped if they do not exist)
SOLVER = os.environ.get("MLE_SOLVER_DIR", os.path.abspath(os.path.join(HERE, "..", "..", "solver")))
BUILD = os.environ.get("MLE_BUILD_DIR", os.path.join(SOLVER, "build"))
BINARY = os.path.join(BUILD, "source", "mpi_main_likelihood")
_PAPER_MPIRUN = (
    "/home/ruzayqhm/spack/opt/spack/linux-ubuntu20.04-cascadelake/"
    "gcc-9.4.0/openmpi-5.0.3-q4az63nspipnapw6j6khgjztynch4pls/bin/mpirun"
)
MPIRUN = os.environ.get("MPIRUN", _PAPER_MPIRUN if os.path.exists(_PAPER_MPIRUN) else "mpirun")
MKL_DIR = os.environ.get("MKL_LIB_DIR", "/opt/intel/oneapi/mkl/2024.1/lib")
# The host is a 2-socket, 104-logical-CPU Xeon (nproc misreports 1 only because
# OMP_NUM_THREADS=1).  Use real MPI parallelism; override with env MLE_NP.
NP = int(os.environ.get("MLE_NP", "8"))  # MPI ranks (power of 2)

# MLE_WORK_DIR: output directory (default work/); MLE_RUN_DIR: working directory of the solver runs
# (default the build directory); MLE_RESTARTS: comma-separated Nelder-Mead restarts to run (default all),
# so that the restarts can run as separate jobs.
WORK = os.environ.get("MLE_WORK_DIR", os.path.join(HERE, "work"))
os.makedirs(WORK, exist_ok=True)


# --------------------------------------------------------------------------
# Experiment configuration.
# --------------------------------------------------------------------------
@dataclass
class Config:
    # base parameter file that defines the mesh + solver settings; the shape
    # overrides / observation files are appended per evaluation.
    base_prm: str
    # observation coordinates ("x y" per line), ALL strictly inside the mesh.
    obs_coords: str
    sigma_o: float = 0.1
    n_r: int = 30  # replicates ("years")
    seed: int = 20260727
    # region -> (user_index list).  land = {1,3}, water = {2,4}.
    regions: dict = field(
        default_factory=lambda: {"land": [1, 3], "water": [2, 4]}
    )
    # true shape parameters (the target the MLE must recover).
    true_s: dict = field(default_factory=lambda: {"land": 0.75, "water": 0.60})
    true_kappa: dict = field(
        default_factory=lambda: {"land": 1.0, "water": 2.0}
    )
    # order bounds for the reparametrisation (Matern validity: s > d/4 = 0.5).
    s_lo: float = 0.51
    s_hi: float = 0.95
    # lower bound for the range parameter kappa (reparametrised as
    # kappa = kappa_lo + exp(z) > kappa_lo).  kappa_lo = 0 reproduces the
    # unbounded kappa = exp(z); a positive value (e.g. 0.005) prevents the MLE
    # from driving kappa -> 0 (an unidentified, infinite-range escape).
    kappa_lo: float = 0.0
    # which parameters to estimate; the rest are held at truth.
    fit_s: bool = True
    fit_kappa: bool = True
    # estimate the observation-noise / nugget sigma_o jointly (real data: the
    # nugget is unknown).  When True, sigma_o above is the START value and the
    # MLE recovers it (reparametrised sigma_o = exp(z) > 0).
    fit_sigma_o: bool = False
    # estimate the per-region marginal scale mu jointly (real data: mu is
    # unknown).  When True, mu below holds START values and the MLE recovers
    # each region scale (reparametrised mu = exp(z) > 0), supplied to the
    # solver through the drop-safe "Mu override list" (user_index:mu).
    fit_mu: bool = False
    # parametrise the nugget through the dimensionless RELATIVE nugget
    # eta := sigma_o^2 / mean(mu^{-2}) (the solver derives sigma_o^2 from eta
    # over the located points).  When True, eta0 is the START value and the
    # MLE recovers eta (reparametrised eta = exp(z) > 0).  Takes precedence
    # over fit_sigma_o.
    fit_eta: bool = False
    eta0: float = 1.0e-2
    # for a real-data experiment: True => generate() draws synthetic data and
    # the result writer reports the recovered vs. true values; False => the
    # replicates are supplied externally and there is no ground truth.
    synthetic: bool = True
    # replicate matrix path (n_o x n_r).  Empty => work/obs_replicates.txt.
    replicates: str = ""
    # per-region marginal-scale mu (KNOWN, supplied to the solver as D =
    # diag(1/mu); mirrors the empirical per-location std of the real data).
    # Empty => mu = 1 everywhere (no mu file written).
    mu: dict = field(default_factory=dict)
    # observation mu file (written by generate() when mu is non-empty).
    obs_mu: str = ""
    # radius classifier -> region name, used to assign each observation point
    # its mu (nested-disk geometry).  None => single region (all points map to
    # the first region key).
    region_of_xy: object = None


def default_config() -> Config:
    """Fast validation config: single-region disk mesh (user_index 0), so the
    shape vector is the GLOBAL (s, kappa) recovered as a 2-D problem."""
    return Config(
        base_prm=os.path.join(
            SOLVER, "resources", "tests", "mle_base_disk.prm"
        ),
        obs_coords=os.path.join(
            SOLVER, "resources", "tests", "obs_coords_p1.txt"
        ),
        sigma_o=0.1,
        n_r=30,
        regions={"global": [0]},
        true_s={"global": 0.72},
        true_kappa={"global": 1.5},
    )


# Nested-disk geometry (must match the r1, r2 in dealii_utilities.cc
# nested_disk branch: r1 = 0.40 R, r2 = 0.72 R with R = domain_size = 1).
NESTED_R1 = 0.40
NESTED_R2 = 0.72


def _nested_region_of_xy(x: float, y: float) -> str:
    """Classify an observation point into the nested-disk interior region."""
    r = (x * x + y * y) ** 0.5
    return "core" if r < NESTED_R1 else "ring"


def nested_config() -> Config:
    """Two-region nested-disk experiment (user request): a concentric CORE
    (user_index 1) and RING (user_index 2) inside an absorbing outer buffer
    (user_index 3), each interior region with its OWN (s, kappa, mu).  The MLE
    recovers the 4 shape parameters (s_core, s_ring, kappa_core, kappa_ring);
    mu is known and supplied per observation point by radius."""
    return Config(
        base_prm=os.path.join(
            SOLVER, "resources", "tests", "mle_base_nested.prm"
        ),
        # observation grid written by generate() (interior points only).
        obs_coords=os.path.join(WORK, "nested_coords.txt"),
        sigma_o=0.1,
        n_r=30,
        # region -> user_index list.  The outer buffer (region 3) is tied to
        # the ring's parameters so the collar matches the adjacent field.
        regions={"core": [1], "ring": [2, 3]},
        true_s={"core": 0.80, "ring": 0.62},
        true_kappa={"core": 1.0, "ring": 3.0},
        mu={"core": 1.0, "ring": 2.0},
        obs_mu=os.path.join(WORK, "nested_mu.txt"),
        region_of_xy=_nested_region_of_xy,
        s_lo=0.51,
        s_hi=0.95,
    )


def era5_config() -> Config:
    """Real-data ERA5 experiment (Section 5.5): a coastal land--water domain
    with per-region smoothness s, range kappa, and marginal scale mu on land
    (user_index {1,3}) and water (user_index {2,4}), plus a shared relative
    nugget eta.  Seven parameters are estimated jointly from the ERA5 JJA
    2m-temperature anomalies; there is NO ground truth.  mu is fitted through
    the drop-safe "Mu override list" and the nugget through eta, so points
    that fall outside the mesh are simply dropped without misaligning D."""
    data = os.path.join(
        os.path.dirname(SOLVER), "inverse_problem", "mle", "data"
    )
    return Config(
        base_prm=os.path.join(
            SOLVER, "resources", "tests", "mle_base_era5.prm"
        ),
        obs_coords=os.path.join(data, "obs_coords.txt"),
        replicates=os.path.join(data, "obs_replicates.txt"),
        n_r=46,
        regions={"land": [1, 3], "water": [2, 4]},
        # START values (no ground truth); the Nelder--Mead restarts perturb
        # these.  Land is expected rougher (smaller s) than water.
        true_s={"land": 0.70, "water": 0.80},
        true_kappa={"land": 0.05, "water": 0.05},
        mu={"land": 1.0, "water": 1.0},
        s_lo=0.51,
        s_hi=0.95,
        # lower-bound kappa >= 0.005 so the land range cannot collapse to 0.
        kappa_lo=0.005,
        fit_s=True,
        fit_kappa=True,
        fit_mu=True,
        fit_eta=True,
        eta0=1.0e-2,
        synthetic=False,
        # nugget supplied through eta; obs_mu unused (mu is fitted via the
        # override list, not a per-point file).
        obs_mu="",
        region_of_xy=None,
    )


def era5_fine_config() -> Config:
    """ERA5 experiment on the finer mesh ma_domain_fine.vtk (mesh sizes x 0.675, about twice the DoF)."""
    cfg = era5_config()
    cfg.base_prm = os.path.join(SOLVER, "resources", "tests", "mle_base_era5_fine.prm")
    return cfg


CONFIGS = {
    "disk": default_config,
    "nested": nested_config,
    "era5": era5_config,
    "era5_fine": era5_fine_config,
}


# --------------------------------------------------------------------------
# prm writing + solver invocation.
# --------------------------------------------------------------------------
def _override_lists(cfg: Config, s: dict, kappa: dict, mu: dict | None = None):
    """Return the (order_list, kappa_list, mu_list) prm strings for the region
    values.  mu_list is empty unless ``mu`` is provided (fitted-scale case)."""
    order_terms, kappa_terms, mu_terms = [], [], []
    for region, uidx_list in cfg.regions.items():
        for u in uidx_list:
            if region in s:
                order_terms.append(f"{u}:{s[region]:.10g}")
            if region in kappa:
                kappa_terms.append(f"{u}:{kappa[region]:.10g}")
            if mu is not None and region in mu:
                mu_terms.append(f"{u}:{mu[region]:.10g}")
    return (
        ", ".join(order_terms),
        ", ".join(kappa_terms),
        ", ".join(mu_terms),
    )


def write_prm(
    cfg: Config,
    tag: str,
    s: dict,
    kappa: dict,
    replicates_file: str | None,
    loglik_file: str,
    reference_cov_file: str | None = None,
    sigma_o: float | None = None,
    mu: dict | None = None,
    eta: float | None = None,
) -> str:
    """Append a [Covariance Settings] block to the base prm and return the
    path of the generated prm."""
    with open(cfg.base_prm) as f:
        base = f.read()
    order_list, kappa_list, mu_list = _override_lists(cfg, s, kappa, mu)
    if sigma_o is None:
        sigma_o = cfg.sigma_o
    lines = [
        base.rstrip(),
        "",
        "subsection Covariance Settings",
        f"  set Observation coords file       = {cfg.obs_coords}",
        f"  set Order override list           = {order_list}",
        f"  set Kappa override list           = {kappa_list}",
        f"  set Likelihood output file        = {loglik_file}",
    ]
    # Nugget: the dimensionless relative nugget eta (>= 0) takes precedence in
    # the solver; otherwise fall back to the absolute noise sigma_o.
    if eta is not None:
        lines.append(f"  set Relative nugget eta           = {eta:.10g}")
    else:
        lines.append(f"  set Observation noise sigma       = {sigma_o:.10g}")
    # Marginal scale mu: fitted per-region scales go through the drop-safe
    # override list; a known per-point mu file is used only otherwise.
    if mu_list:
        lines.append(f"  set Mu override list              = {mu_list}")
    elif cfg.obs_mu:
        lines.append(f"  set Observation mu file           = {cfg.obs_mu}")
    if replicates_file is not None:
        lines.append(
            f"  set Observation replicates file   = {replicates_file}"
        )
    if reference_cov_file is not None:
        lines.append(
            f"  set Reference covariance output file = {reference_cov_file}"
        )
    lines += ["end", ""]
    prm_path = os.path.join(WORK, f"mle_{tag}.prm")
    with open(prm_path, "w") as f:
        f.write("\n".join(lines))
    return prm_path


def run_solver(prm_path: str, used_prm: str) -> str:
    """Run the solver binary and return its combined stdout/stderr."""
    env = dict(os.environ)
    mkl_libs = [
        os.path.join(MKL_DIR, so)
        for so in (
            "libmkl_core.so",
            "libmkl_gnu_thread.so",
            "libmkl_gf_lp64.so",
        )
    ]
    if all(os.path.exists(f) for f in mkl_libs):
        env["LD_PRELOAD"] = ":".join(mkl_libs)
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    cmd = [
        MPIRUN,
        "--oversubscribe",
        "-np",
        str(NP),
        BINARY,
        prm_path,
        used_prm,
    ]
    run_dir = os.environ.get("MLE_RUN_DIR", BUILD)
    os.makedirs(run_dir, exist_ok=True)
    proc = subprocess.run(
        cmd, cwd=run_dir, env=env, capture_output=True, text=True
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(
            f"solver exited with code {proc.returncode} for {prm_path}\n"
            f"--- last 30 lines of solver output ---\n"
            + "\n".join(out.splitlines()[-30:])
        )
    return out


def parse_loglik(loglik_file: str) -> float:
    """Return the Section 5 log-likelihood from the solver output file.

    Prefer the TLR value ``loglik_tlr`` when the dense identity/TLR validation
    block is enabled ("Validate identity route").  When validation is off (the
    default, fast production path) the solver emits only the exact reference
    value ``loglik_ref`` — n_o CG solves + a tiny n_o x n_o Cholesky, with no
    large dense matrix — which we then use.  Raise only if neither is present.
    """
    vals = {}
    with open(loglik_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                try:
                    vals[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    if "loglik_tlr" in vals:
        return vals["loglik_tlr"]
    if "loglik_ref" in vals:
        return vals["loglik_ref"]
    raise RuntimeError(
        f"loglik_tlr / loglik_ref missing from {loglik_file}; "
        f"found keys {sorted(vals)}"
    )


# --------------------------------------------------------------------------
# Step 1: synthetic data generation.
# --------------------------------------------------------------------------
def _build_nested_obs(cfg: Config):
    """Write the interior observation grid (coords) and the per-point mu file
    for the nested-disk experiment.  Points are laid on a regular grid and
    kept only if strictly inside the interior (r < NESTED_R2), so the solver
    drops none and the reference-C rows align with the replicate rows."""
    n_side = 19
    # Stay well inside the interior boundary (r2 = 0.72): near the boundary a
    # point can fall into an exterior (material_id 1) cell and be dropped,
    # which would misalign the mu file (read as the first n_o raw entries,
    # NOT subselected by the kept set).  r < 0.65 keeps every point.
    r_keep = 0.65
    lo, hi = -r_keep, r_keep
    axis = np.linspace(lo, hi, n_side)
    pts, mus = [], []
    for x in axis:
        for y in axis:
            if x * x + y * y < r_keep**2:
                pts.append((x, y))
                region = cfg.region_of_xy(x, y)
                mus.append(cfg.mu.get(region, 1.0))
    pts = np.asarray(pts)
    np.savetxt(cfg.obs_coords, pts, header="x y", fmt="%.6f")
    np.savetxt(cfg.obs_mu, np.asarray(mus), fmt="%.6f")
    n_core = sum(1 for x, y in pts if cfg.region_of_xy(x, y) == "core")
    print(
        f"[gen] nested obs grid: {len(pts)} interior points "
        f"({n_core} core, {len(pts) - n_core} ring) -> {cfg.obs_coords}"
    )


def generate(cfg: Config):
    print(f"[gen] true s     = {cfg.true_s}")
    print(f"[gen] true kappa = {cfg.true_kappa}")
    if cfg.mu:
        print(f"[gen] region mu  = {cfg.mu}")
    # For a geometry-classified experiment (nested disk) build the interior
    # observation grid and the per-point mu file from the region classifier.
    if cfg.region_of_xy is not None:
        _build_nested_obs(cfg)
    cov_file = os.path.join(WORK, "reference_C.txt")
    loglik_file = os.path.join(WORK, "loglik_gen.txt")
    prm = write_prm(
        cfg,
        tag="gen",
        s=cfg.true_s,
        kappa=cfg.true_kappa,
        replicates_file=None,  # no data yet; single synthetic column is fine
        loglik_file=loglik_file,
        reference_cov_file=cov_file,
    )
    print(f"[gen] running solver to dump C(theta*) -> {cov_file}")
    out = run_solver(prm, os.path.join(WORK, "used_gen.prm"))
    m = re.search(r"observation points located", out)
    if m:
        print("[gen] " + out[m.start() - 40 : m.end() + 30].strip())
    if not os.path.exists(cov_file):
        print(out[-2000:])
        raise RuntimeError("reference covariance was not written")
    C = np.loadtxt(cov_file)
    if C.ndim == 0:
        C = C.reshape(1, 1)
    n_o = C.shape[0]
    print(f"[gen] C is {n_o} x {n_o}; drawing {cfg.n_r} replicates ~ N(0, C)")
    # Cholesky draw: y = L z, z ~ N(0, I).
    L = np.linalg.cholesky(C)
    rng = np.random.default_rng(cfg.seed)
    Z = rng.standard_normal((n_o, cfg.n_r))
    Y = L @ Z  # n_o x n_r
    rep_file = os.path.join(WORK, "obs_replicates.txt")
    np.savetxt(rep_file, Y, fmt="%.10e")
    print(f"[gen] wrote replicate matrix {Y.shape} -> {rep_file}")
    # sanity: sample covariance should approach C for large n_r.
    S = (Y @ Y.T) / cfg.n_r
    rel = np.linalg.norm(S - C) / np.linalg.norm(C)
    print(f"[gen] ||sampleCov - C|| / ||C|| = {rel:.3f} (n_r={cfg.n_r})")


# --------------------------------------------------------------------------
# Step 2: Nelder-Mead MLE.
# --------------------------------------------------------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _start_mu(cfg: Config) -> dict:
    """Per-region marginal-scale start values (defaults to 1 per region)."""
    return {r: float(cfg.mu.get(r, 1.0)) for r in cfg.regions}


def _unpack(z, cfg: Config):
    """Map the unconstrained vector z to (s, kappa, mu, sigma_o, eta).

    Order of the free coordinates: s (per region), kappa (per region),
    mu (per region), then the nugget (relative eta if ``fit_eta`` else the
    absolute sigma_o).  Non-fitted blocks keep their configured values.
    """
    s, kappa = dict(cfg.true_s), dict(cfg.true_kappa)
    mu = _start_mu(cfg)
    sigma_o, eta = cfg.sigma_o, cfg.eta0
    i = 0
    if cfg.fit_s:
        for region in cfg.regions:
            s[region] = cfg.s_lo + (cfg.s_hi - cfg.s_lo) * _sigmoid(z[i])
            i += 1
    if cfg.fit_kappa:
        for region in cfg.regions:
            kappa[region] = cfg.kappa_lo + float(np.exp(z[i]))
            i += 1
    if cfg.fit_mu:
        for region in cfg.regions:
            mu[region] = float(np.exp(z[i]))
            i += 1
    if cfg.fit_eta:
        eta = float(np.exp(z[i]))
        i += 1
    elif cfg.fit_sigma_o:
        sigma_o = float(np.exp(z[i]))
        i += 1
    return s, kappa, mu, sigma_o, eta


def _pack(cfg: Config, s: dict, kappa: dict, mu: dict | None = None,
          sigma_o: float | None = None, eta: float | None = None):
    """Inverse of _unpack: map (s, kappa, mu, sigma_o, eta) to the
    unconstrained vector."""
    if mu is None:
        mu = _start_mu(cfg)
    z = []
    if cfg.fit_s:
        for region in cfg.regions:
            frac = (s[region] - cfg.s_lo) / (cfg.s_hi - cfg.s_lo)
            frac = min(max(frac, 1e-6), 1 - 1e-6)
            z.append(np.log(frac / (1 - frac)))
    if cfg.fit_kappa:
        for region in cfg.regions:
            z.append(np.log(max(kappa[region] - cfg.kappa_lo, 1e-8)))
    if cfg.fit_mu:
        for region in cfg.regions:
            z.append(np.log(mu[region]))
    if cfg.fit_eta:
        z.append(np.log(cfg.eta0 if eta is None else eta))
    elif cfg.fit_sigma_o:
        z.append(np.log(cfg.sigma_o if sigma_o is None else sigma_o))
    return np.array(z)


def fit(cfg: Config):
    rep_file = cfg.replicates or os.path.join(WORK, "obs_replicates.txt")
    if not os.path.exists(rep_file):
        raise RuntimeError(f"missing replicate matrix {rep_file} "
                           "(run 'generate' first for synthetic configs)")

    history = []
    eval_count = [0]

    def negloglik(z):
        s, kappa, mu, sigma_o, eta = _unpack(z, cfg)
        tag = f"fit{eval_count[0]:04d}"
        loglik_file = os.path.join(WORK, f"loglik_{tag}.txt")
        prm = write_prm(
            cfg,
            tag=tag,
            s=s,
            kappa=kappa,
            replicates_file=rep_file,
            loglik_file=loglik_file,
            sigma_o=sigma_o,
            mu=mu if cfg.fit_mu else None,
            eta=eta if cfg.fit_eta else None,
        )
        run_solver(prm, os.path.join(WORK, f"used_{tag}.prm"))
        ll = parse_loglik(loglik_file)
        eval_count[0] += 1
        history.append((dict(s), dict(kappa), dict(mu), sigma_o, eta, ll))
        svals = " ".join(f"{k}={v:.4f}" for k, v in s.items())
        kvals = " ".join(f"{k}={v:.4f}" for k, v in kappa.items())
        extra = ""
        if cfg.fit_mu:
            extra += " mu[" + " ".join(
                f"{k}={v:.4f}" for k, v in mu.items()) + "]"
        if cfg.fit_eta:
            extra += f" eta={eta:.5g}"
        elif cfg.fit_sigma_o:
            extra += f" sigma_o={sigma_o:.4f}"
        print(f"[fit {eval_count[0]:3d}] s[{svals}] kappa[{kvals}]{extra}"
              f"  ll={ll:.6f}")
        return -ll

    # random restarts around the truth (perturbed) + a couple of cold starts.
    rng = np.random.default_rng(cfg.seed + 1)
    starts = []
    # cold start: mid-range s, kappa=1, mu=start, eta=eta0.
    s0 = {r: 0.5 * (cfg.s_lo + cfg.s_hi) for r in cfg.regions}
    k0 = {r: 1.0 for r in cfg.regions}
    starts.append(_pack(cfg, s0, k0))
    # perturbed-truth restarts.
    n_restart = 2
    for _ in range(n_restart):
        sp = {
            r: float(np.clip(cfg.true_s[r] + rng.normal(0, 0.08),
                             cfg.s_lo + 1e-3, cfg.s_hi - 1e-3))
            for r in cfg.regions
        }
        kp = {
            r: float(cfg.true_kappa[r] * np.exp(rng.normal(0, 0.4)))
            for r in cfg.regions
        }
        mp = {
            r: float(_start_mu(cfg)[r] * np.exp(rng.normal(0, 0.3)))
            for r in cfg.regions
        }
        ep = float(cfg.eta0 * np.exp(rng.normal(0, 0.6)))
        starts.append(_pack(cfg, sp, kp, mp, eta=ep))

    # Build an explicit initial simplex with real spread in z-space.  The
    # default Nelder-Mead simplex perturbs a (near-)zero coordinate by only
    # 2.5e-4, which is catastrophic here because the cold start sits at z~0
    # (mid-range s, kappa=1) -> the optimiser would crawl.  A step of ~0.6 in
    # z gives a ~1.8x change in kappa and ~0.06 change in s per vertex.
    def _simplex(z0, step=0.6):
        z0 = np.asarray(z0, dtype=float)
        n = z0.size
        simplex = np.empty((n + 1, n), dtype=float)
        simplex[0] = z0
        for i in range(n):
            simplex[i + 1] = z0
            simplex[i + 1, i] += step
        return simplex

    selected = os.environ.get("MLE_RESTARTS")
    keep = [int(i) for i in selected.split(",")] if selected else range(len(starts))
    best = None
    t0 = time.time()
    for si, z0 in [(i, z) for i, z in enumerate(starts) if i in keep]:
        print(f"\n=== restart {si} ===")
        res = minimize(
            negloglik,
            z0,
            method="Nelder-Mead",
            options=dict(xatol=1e-3, fatol=1e-3, maxiter=400, disp=False,
                         initial_simplex=_simplex(z0)),
        )
        s_hat, k_hat, mu_hat, sig_hat, eta_hat = _unpack(res.x, cfg)
        if best is None or res.fun < best[0]:
            best = (res.fun, s_hat, k_hat, mu_hat, sig_hat, eta_hat)
        print(f"=== restart {si} done: -ll={res.fun:.6f} "
              f"s={s_hat} kappa={k_hat} mu={mu_hat} "
              f"eta={eta_hat:.5g} ===")

    dt = time.time() - t0
    print("\n" + "=" * 60)
    print(f"MLE finished in {dt:.1f}s, {eval_count[0]} evaluations")
    if cfg.synthetic:
        print(f"true  s     = {cfg.true_s}")
    print(f"est   s     = {best[1]}")
    if cfg.synthetic:
        print(f"true  kappa = {cfg.true_kappa}")
    print(f"est   kappa = {best[2]}")
    if cfg.fit_mu:
        print(f"est   mu    = {best[3]}")
    if cfg.fit_eta:
        print(f"est   eta   = {best[5]:.6g}")
    elif cfg.fit_sigma_o:
        print(f"est   sigma_o = {best[4]:.6g}")
    print(f"max loglik  = {-best[0]:.6f}")

    # persist the estimate + full history.
    with open(os.path.join(WORK, "mle_result.txt"), "w") as f:
        f.write(f"# MLE result ({eval_count[0]} evals, {dt:.1f}s)\n")
        for region in cfg.regions:
            if cfg.synthetic:
                f.write(f"s_{region}_true {cfg.true_s[region]:.6f} "
                        f"s_{region}_est {best[1][region]:.6f}\n")
            else:
                f.write(f"s_{region}_est {best[1][region]:.6f}\n")
        for region in cfg.regions:
            if cfg.synthetic:
                f.write(f"kappa_{region}_true {cfg.true_kappa[region]:.6f} "
                        f"kappa_{region}_est {best[2][region]:.6f}\n")
            else:
                f.write(f"kappa_{region}_est {best[2][region]:.6f}\n")
        if cfg.fit_mu:
            for region in cfg.regions:
                f.write(f"mu_{region}_est {best[3][region]:.6f}\n")
        if cfg.fit_eta:
            f.write(f"eta_est {best[5]:.8g}\n")
        elif cfg.fit_sigma_o:
            f.write(f"sigma_o_est {best[4]:.8g}\n")
        f.write(f"max_loglik {-best[0]:.6f}\n")
    print(f"wrote {os.path.join(WORK, 'mle_result.txt')}")


# --------------------------------------------------------------------------
def main():
    # usage: mle_synthetic.py [generate|fit|all] [disk|nested|era5|era5_fine]
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    which = sys.argv[2] if len(sys.argv) > 2 else "nested"
    cfg = CONFIGS[which]()
    print(f"[main] config = {which}, mode = {mode}, np = {NP}")
    if mode in ("generate", "all"):
        generate(cfg)
    if mode in ("fit", "all"):
        fit(cfg)


if __name__ == "__main__":
    main()
