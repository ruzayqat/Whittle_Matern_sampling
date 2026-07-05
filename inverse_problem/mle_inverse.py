#!/usr/bin/env python3
"""
Maximum-likelihood estimation of a step-function variable smoothness
s(x) = (s_land, s_water) for the variable-order Whittle-Matern field, from
mean-zero Gaussian replicate observations (e.g. de-trended ERA5 skin temperature).

Model
-----
The field is mean-zero Gaussian with covariance R(theta) determined by the FE
discretisation of the variable-order operator A(theta).  Restricted to the
observation DoFs P, the (unit-scale) covariance is

    Sigma_0(theta) = P A(theta)^{-1} M A(theta)^{-1} P^T ,

computed by the C++ binary `mpi_main_covariance`, which writes Sigma_0 to a
file.  theta = (s_land, s_water, kappa) enters through the per-region parsed
smoothness functions (user_index {1,3} -> s_land, {2,4} -> s_water) and the
range kappa, which may itself be global or region dependent
(kappa_land, kappa_water) via the per-region parsed Kappa functions.

The observation model for K mean-zero replicates Y (K x N_obs) is

    y_k ~ N(0, C),   C = D Sigma_0 D + sigma_eps^2 I ,
    D   = diag(sigma_{region(i)}),

where sigma_{region} is the field standard deviation (equivalently the SPDE
scale mu_{region} = 1 / sigma_{region}) and sigma_eps^2 is an i.i.d.
measurement-noise nugget.  With a single global sigma (D = sigma I) and no
nugget, sigma^2 profiles out in closed form and C reduces to the classical
profile likelihood.

Estimation
----------
theta = (s_land, s_water, kappa) is estimated by *numerical optimisation*
(Nelder-Mead, with optional multistart), NOT by a grid search.  Each objective
evaluation runs one solver call to assemble Sigma_0 (cached by theta) and then
maximises the log-likelihood over the cheap scale/nugget parameters
(sigma_land, sigma_water, sigma_eps) in an inner optimisation.

Region-dependent parameters
---------------------------
* Region-dependent variance / SPDE scale mu (--region-variance): supported here
  purely at the covariance level via D = diag(sigma_{region}); the field is
  sigma(x) times the unit-scale SPDE field, i.e. mu(x) = 1/sigma(x) takes the
  values mu_land, mu_water.  This lets land and water carry different marginal
  variances instead of forcing that contrast into the smoothness.
* Region-dependent range kappa (--region-kappa): supported.  The solver now
  reads per-region "Kappa Function user_index N" subsections (user_index
  {1,3} -> kappa_land, {2,4} -> kappa_water); with --region-kappa the optimiser
  estimates (s_land, s_water, kappa_land, kappa_water).  Without the flag kappa
  is a single (optimised or fixed) global value.

Usage
-----
    python3 mle_inverse.py \
        --solver ../solver/build/source/mpi_main_covariance \
        --mesh   ../solver/resources/gmsh/ma_domain.vtk \
        --obs-dofs   obs_dof_indices.txt \
        --obs-coords obs_coords.txt \
        --replicates obs_replicates.npy \
        --s-bounds 0.5 0.95 --kappa-bounds 0.01 1.0 \
        --region-variance --nugget
"""

import argparse
import hashlib
import os
import subprocess
import sys

import numpy as np

# ----------------------------------------------------------------------------
# .prm generation
# ----------------------------------------------------------------------------
PRM_TEMPLATE = """\
set deal.II verbose level = 0

subsection CG Solver Settings
  set Absolute tolerance = 1e-10
  set Max iterations     = 10000
  set Relevant tolerance = 0.0001
  set Solver type        = cg
  set Precondition type  = identity
  set Print iterations   = false
end

subsection Constant Order Parameters
  set Order = {s_mid}
  set Sinc quadrature spacing = 0.5
end

subsection Constants
  set kappa = {kappa}
  set tau   = 1
end

subsection Multigrid Settings
  set Min level                         = 3
  set Max level                         = 4
  set Coarse solver absolute tolerance  = 1e-13
  set Coarse solver maximum iteration   = 10000
  set Coarse solver relative tolerance  = 0.0001
  set Coarse solver type                = cg
  set Multigrid smoother parameter      = 1.0
  set Multigrid smoother n steps        = 15
  set Multigrid cycle type              = v_cycle
end

subsection Diffusion Function
  set Function constants  =
  set Function expression = 1.0
  set Variable names      = x,y,t
end

subsection Coefficient Function
  set Function constants  = s = 0.3, dim = 2
  set Function expression = 1
  set Variable names      = x,y,t
end

subsection Fractional Order Range Settings
  set Max order = 0.9
  set Min order = 0.55
end

subsection Fractional Power Function
  set Function constants  =
  set Function expression = {s_land}
  set Variable names      = x,y,t
end

# 4-region land/water scheme: {{1,3}} = land -> s_land, {{2,4}} = water -> s_water
set Fractional power user_index list = 1, 2, 3, 4

# interior land (MA + NH/RI)
subsection Fractional Power Function user_index 1
  set Function constants  =
  set Function expression = {s_land}
  set Variable names      = x,y,t
end

# interior water
subsection Fractional Power Function user_index 2
  set Function constants  =
  set Function expression = {s_water}
  set Variable names      = x,y,t
end

# exterior land
subsection Fractional Power Function user_index 3
  set Function constants  =
  set Function expression = {s_land}
  set Variable names      = x,y,t
end

# exterior water
subsection Fractional Power Function user_index 4
  set Function constants  =
  set Function expression = {s_water}
  set Variable names      = x,y,t
end
{kappa_region_block}
subsection Right Hand Side Function
  set Function constants  =
  set Function expression = 0
  set Variable names      = x,y,t
end

subsection Quadrature Settings
  set Quadrature order for far field = 1
  set Quadrature order for near field xi = 3
  set Quadrature order for near field eta = 7
end

subsection Triangulation settings
  set Boundary mapping degree      = 1
  set Number of global refinements = {refinements}
  set Domain type                  = vtk
  set Domain mesh file             = {mesh}
  set Nonlocal boundary condition  = false
  set Domain size                  = 1
end

subsection HMatrix Settings
  set Leaf size = 8
  set Admissiblility parameter = 1.
  set N interpolation points = 8
end

subsection Fast Multiple Method Settings
  set N interpolation points = 8
  set Number of bodies per each leaf = 400
  set Admissiblility parameter = 1.
end

subsection Covariance Settings
  set Observation dof file = {obs_dofs}
  set Covariance output file = {cov_out}
  set Dof support points file = {sp_out}
end
"""


def _kappa_region_block(kappa_land, kappa_water):
    """PRM fragment declaring per-region Kappa functions.

    Returns an empty string when kappa is global (kappa_land == kappa_water),
    in which case the C++ solver falls back to the scalar `set kappa` in the
    Constants subsection.  Otherwise emits the "Kappa user_index list" and the
    per-user-index "Kappa Function user_index N" subsections
    ({1,3} -> kappa_land, {2,4} -> kappa_water).
    """
    if kappa_land == kappa_water:
        return ""
    expr = {1: kappa_land, 2: kappa_water, 3: kappa_land, 4: kappa_water}
    tags = {1: "interior land", 2: "interior water",
            3: "exterior land", 4: "exterior water"}
    lines = ["", "# region-dependent range kappa: {1,3} land, {2,4} water",
             "set Kappa user_index list = 1, 2, 3, 4"]
    for ui in (1, 2, 3, 4):
        lines += [
            f"# {tags[ui]}",
            f"subsection Kappa Function user_index {ui}",
            "  set Function constants  =",
            f"  set Function expression = {expr[ui]}",
            "  set Variable names      = x,y,t",
            "end",
        ]
    return "\n".join(lines) + "\n"


def write_prm(path, s_land, s_water, mesh, obs_dofs, cov_out,
              kappa=0.7, kappa_water=None, refinements=0, sp_out=None):
    kappa_land = kappa
    if kappa_water is None:
        kappa_water = kappa_land
    s_min = min(s_land, s_water)
    s_max = max(s_land, s_water)
    s_mid = 0.5 * (s_land + s_water)
    if sp_out is None:
        sp_out = cov_out + ".support_points.txt"
    with open(path, "w") as f:
        f.write(PRM_TEMPLATE.format(
            s_land=s_land, s_water=s_water, s_min=s_min, s_max=s_max,
            s_mid=s_mid, kappa=kappa_land,
            kappa_region_block=_kappa_region_block(kappa_land, kappa_water),
            refinements=refinements,
            mesh=os.path.abspath(mesh),
            obs_dofs=os.path.abspath(obs_dofs),
            cov_out=os.path.abspath(cov_out),
            sp_out=os.path.abspath(sp_out)))


# ----------------------------------------------------------------------------
# Solver invocation (cached by theta)
# ----------------------------------------------------------------------------
class CovarianceOracle:
    def __init__(self, solver, mesh, obs_dofs, workdir, n_cores=8,
                 mpirun=None, kappa=1.0, refinements=1, run_script=None):
        self.solver = os.path.abspath(solver)
        self.mesh = mesh
        self.obs_dofs = obs_dofs
        self.workdir = workdir
        self.n_cores = n_cores
        self.mpirun = mpirun
        self.run_script = os.path.abspath(run_script) if run_script else None
        self.kappa = kappa
        self.refinements = refinements
        self.cache = {}
        os.makedirs(workdir, exist_ok=True)

    def _key(self, s_land, s_water, kappa_land, kappa_water):
        return hashlib.md5(
            f"{s_land:.6f}_{s_water:.6f}_{kappa_land:.6f}_{kappa_water:.6f}"
            .encode()).hexdigest()[:10]

    def covariance(self, s_land, s_water, kappa=None, kappa_water=None):
        kappa_land = self.kappa if kappa is None else kappa
        if kappa_water is None:
            kappa_water = kappa_land
        key = self._key(s_land, s_water, kappa_land, kappa_water)
        if key in self.cache:
            return self.cache[key]
        prm = os.path.join(self.workdir, f"cov_{key}.prm")
        cov_out = os.path.join(self.workdir, f"cov_{key}.txt")
        sp_out = os.path.join(self.workdir, f"cov_{key}.support_points.txt")
        write_prm(prm, s_land, s_water, self.mesh, self.obs_dofs, cov_out,
                  kappa=kappa_land, kappa_water=kappa_water,
                  refinements=self.refinements, sp_out=sp_out)
        if self.run_script:
            # run_covariance.sh sets the MKL/OpenMPI environment for us.
            cmd = [self.run_script, os.path.abspath(prm), str(self.n_cores)]
        elif self.mpirun:
            cmd = [self.mpirun, "-np", str(self.n_cores), self.solver, prm]
        else:
            cmd = [self.solver, prm]
        subprocess.run(cmd, check=True, cwd=self.workdir,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        Sigma = np.loadtxt(cov_out)
        if Sigma.ndim == 1:
            n = int(round(np.sqrt(Sigma.size)))
            Sigma = Sigma.reshape(n, n)
        Sigma = 0.5 * (Sigma + Sigma.T)        # symmetrise
        self.cache[key] = Sigma
        return Sigma


# ----------------------------------------------------------------------------
# Region tags for the observation DoFs
# ----------------------------------------------------------------------------
def load_region_is_land(obs_coords_path, n_obs):
    """Return a boolean array (True = land) for the observation locations.

    obs_coords.txt (written by era5_preprocess.py) has columns
        x  y  user_index
    with user_index in {1,3} = land, {2,4} = water, in the same order as the
    rows/columns of the covariance Sigma_0.  Returns None if unavailable.
    """
    if not obs_coords_path or not os.path.exists(obs_coords_path):
        return None
    data = np.loadtxt(obs_coords_path)
    if data.ndim == 1:
        data = data[None, :]
    uidx = data[:, 2].astype(int)
    if len(uidx) != n_obs:
        print(f"  WARNING: obs_coords has {len(uidx)} rows but Sigma has "
              f"{n_obs}; ignoring region tags.")
        return None
    return np.isin(uidx, [1, 3])


# ----------------------------------------------------------------------------
# Gaussian log-likelihood
# ----------------------------------------------------------------------------
def profile_loglik(Sigma, Y, jitter=1e-10):
    """Profile log-likelihood with a single global variance sigma^2 profiled out.

    Sigma : (N,N) unit-scale covariance shape, Y : (K,N) mean-zero replicates.
    """
    N = Sigma.shape[0]
    K = Y.shape[0]
    S = Sigma + jitter * np.trace(Sigma) / N * np.eye(N)
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        return -np.inf
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    Z = np.linalg.solve(L, Y.T)
    quad = np.sum(Z * Z)
    sigma2 = quad / (K * N)
    return -0.5 * K * (logdet + N * (1.0 + np.log(2.0 * np.pi) + np.log(sigma2)))


def full_negloglik(Sigma0, Y, d, sigma_eps2, jitter=1e-10):
    """Exact Gaussian negative log-likelihood for C = D Sigma0 D + sigma_eps^2 I.

    Sigma0 : (N,N) unit-scale covariance shape.
    Y      : (K,N) mean-zero replicates.
    d      : (N,) per-location field standard deviations (diag of D).
    """
    N = Sigma0.shape[0]
    K = Y.shape[0]
    C = (d[:, None] * d[None, :]) * Sigma0
    C = C + (sigma_eps2 + jitter * np.trace(C) / N) * np.eye(N)
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        return np.inf
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    Z = np.linalg.solve(L, Y.T)
    quad = np.sum(Z * Z)
    return 0.5 * (K * logdet + quad + K * N * np.log(2.0 * np.pi))


def optimize_scales(Sigma0, Y, region_is_land=None,
                    region_variance=False, nugget=False, jitter=1e-10):
    """Maximise the log-likelihood over the (cheap) variance / nugget scales.

    Free parameters (optimised in log-space so positivity is automatic):
        * sigma            (or sigma_land, sigma_water if region_variance)
        * sigma_eps        (only if nugget)

    Returns (loglik, dict(sigma_land, sigma_water, sigma_eps)).  No solver calls
    are made here, so this inner optimisation is cheap.
    """
    N = Sigma0.shape[0]
    K = Y.shape[0]
    if region_is_land is None:
        region_variance = False
        region_is_land = np.ones(N, dtype=bool)

    # Closed-form global-sigma seed (also the exact answer in the simplest case).
    try:
        L0 = np.linalg.cholesky(Sigma0 + jitter * np.trace(Sigma0) / N * np.eye(N))
        Z0 = np.linalg.solve(L0, Y.T)
        sig2_0 = float(np.sum(Z0 * Z0) / (K * N))
    except np.linalg.LinAlgError:
        sig2_0 = 1.0
    s0 = np.sqrt(max(sig2_0, 1e-12))

    # Fast path: single global sigma, no nugget -> closed form.
    if not region_variance and not nugget:
        ll = profile_loglik(Sigma0, Y, jitter=jitter)
        return ll, dict(sigma_land=s0, sigma_water=s0, sigma_eps=0.0)

    from scipy.optimize import minimize

    def unpack(p):
        k = 0
        if region_variance:
            sl, sw = np.exp(p[k]), np.exp(p[k + 1])
            k += 2
        else:
            sl = sw = np.exp(p[k])
            k += 1
        se2 = np.exp(2.0 * p[k]) if nugget else 0.0
        return sl, sw, se2

    def neg(p):
        sl, sw, se2 = unpack(p)
        d = np.where(region_is_land, sl, sw)
        return full_negloglik(Sigma0, Y, d, se2, jitter=jitter)

    p0 = [np.log(s0), np.log(s0)] if region_variance else [np.log(s0)]
    if nugget:
        p0.append(np.log(max(1e-2 * s0, 1e-6)))

    res = minimize(neg, np.array(p0), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 4000})
    sl, sw, se2 = unpack(res.x)
    return -res.fun, dict(sigma_land=float(sl), sigma_water=float(sw),
                          sigma_eps=float(np.sqrt(se2)))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solver", required=True, help="mpi_main_covariance binary.")
    p.add_argument("--mesh", required=True, help="ma_domain.vtk mesh.")
    p.add_argument("--obs-dofs", required=True, help="obs_dof_indices.txt.")
    p.add_argument("--obs-coords", default=None,
                   help="obs_coords.txt (x y user_index); required for "
                        "--region-variance to tag land vs water. If omitted, "
                        "obs_coords.txt next to --obs-dofs is tried.")
    p.add_argument("--replicates", required=True, help="obs_replicates.npy (K x N).")
    p.add_argument("--s-bounds", nargs=2, type=float, metavar=("LO", "HI"),
                   default=[0.5, 0.95],
                   help="Box bounds for s_land and s_water (default 0.5 0.95).")
    p.add_argument("--kappa-bounds", nargs=2, type=float, metavar=("LO", "HI"),
                   default=[0.01, 1.0],
                   help="Box bounds for kappa (default 0.01 1.0).")
    p.add_argument("--x0", nargs=3, type=float, metavar=("SL", "SW", "K"),
                   default=None,
                   help="Initial guess (s_land s_water kappa). Default: box "
                        "midpoints.")
    p.add_argument("--fix-kappa", type=float, default=None,
                   help="Hold kappa fixed at this value (optimise smoothness "
                        "only). By default kappa is optimised within "
                        "--kappa-bounds.")
    p.add_argument("--refinements", type=int, default=0)
    p.add_argument("--mpirun", default=None,
                   help="Path to mpirun (omit to run the binary serially).")
    p.add_argument("--run-script", default=None,
                   help="Path to run_covariance.sh (sets MKL/MPI env); "
                        "preferred over --mpirun.")
    p.add_argument("--n-cores", type=int, default=8)
    p.add_argument("--workdir", default="mle_work")
    p.add_argument("--nugget", action="store_true",
                   help="Estimate an i.i.d. measurement-noise nugget "
                        "(sigma_eps^2) jointly with the field scale.")
    p.add_argument("--region-variance", action="store_true",
                   help="Region-dependent field variance sigma (=> region "
                        "dependent SPDE scale mu = 1/sigma) for land vs water.")
    p.add_argument("--region-kappa", action="store_true",
                   help="Region-dependent range kappa: estimate kappa_land and "
                        "kappa_water separately (both within --kappa-bounds) "
                        "instead of a single global kappa. Ignored when "
                        "--fix-kappa is given.")
    p.add_argument("--restarts", type=int, default=1,
                   help="Number of optimiser restarts from perturbed starts "
                        "(guards against local optima). Default 1.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    Y = np.load(args.replicates)
    if Y.ndim == 1:
        Y = Y[None, :]
    print(f"Replicates Y: {Y.shape[0]} x {Y.shape[1]}")

    region_is_land = None
    if args.region_variance:
        coords = args.obs_coords
        if not coords:
            cand = os.path.join(os.path.dirname(os.path.abspath(args.obs_dofs)),
                                "obs_coords.txt")
            coords = cand if os.path.exists(cand) else None
        region_is_land = load_region_is_land(coords, Y.shape[1])
        if region_is_land is None:
            sys.exit("ERROR: --region-variance requires --obs-coords with "
                     "user_index (land/water) tags.")
        print(f"Region tags: land={int(region_is_land.sum())}, "
              f"water={int((~region_is_land).sum())}")

    slo, shi = float(args.s_bounds[0]), float(args.s_bounds[1])
    klo, khi = float(args.kappa_bounds[0]), float(args.kappa_bounds[1])
    optimize_kappa = args.fix_kappa is None
    region_kappa = args.region_kappa and optimize_kappa
    if args.region_kappa and not optimize_kappa:
        print("  NOTE: --region-kappa ignored because --fix-kappa was given.")
    kappa_init = args.fix_kappa if args.fix_kappa is not None else 0.5 * (klo + khi)

    oracle = CovarianceOracle(args.solver, args.mesh, args.obs_dofs,
                              args.workdir, n_cores=args.n_cores,
                              mpirun=args.mpirun, kappa=kappa_init,
                              refinements=args.refinements,
                              run_script=args.run_script)

    def unpack(x):
        sl, sw = float(x[0]), float(x[1])
        if not optimize_kappa:
            return sl, sw, args.fix_kappa, args.fix_kappa
        if region_kappa:
            return sl, sw, float(x[2]), float(x[3])
        return sl, sw, float(x[2]), float(x[2])

    def loglik_at(sl, sw, kp_land, kp_water):
        Sigma0 = oracle.covariance(sl, sw, kappa=kp_land, kappa_water=kp_water)
        ll, _ = optimize_scales(Sigma0, Y, region_is_land,
                                region_variance=args.region_variance,
                                nugget=args.nugget)
        return ll

    ncall = [0]

    def objective(x):
        sl, sw, kl, kw = unpack(x)
        if not (slo <= sl <= shi and slo <= sw <= shi):
            return 1e12
        if optimize_kappa and not (klo <= kl <= khi and klo <= kw <= khi):
            return 1e12
        try:
            ll = loglik_at(sl, sw, kl, kw)
        except subprocess.CalledProcessError as e:
            print(f"  solver failed at ({sl:.3f},{sw:.3f},"
                  f"k=({kl:.3f},{kw:.3f})): {e}")
            return 1e12
        ncall[0] += 1
        if region_kappa:
            print(f"  [{ncall[0]:3d}] s_land={sl:.4f} s_water={sw:.4f} "
                  f"kappa_land={kl:.4f} kappa_water={kw:.4f}  loglik={ll:.4f}")
        else:
            print(f"  [{ncall[0]:3d}] s_land={sl:.4f} s_water={sw:.4f} "
                  f"kappa={kl:.4f}  loglik={ll:.4f}")
        return -ll

    # Initial guess.
    s_mid = 0.5 * (slo + shi)
    if args.x0 is not None:
        x0_full = np.array(args.x0, dtype=float)      # (s_land, s_water, kappa)
    else:
        x0_full = np.array([s_mid, s_mid, kappa_init])

    # Parameter-vector layout depends on how kappa is treated.
    if not optimize_kappa:
        x0 = x0_full[:2]
        lo, hi, scale = [slo, slo], [shi, shi], [0.05, 0.05]
    elif region_kappa:
        x0 = np.array([x0_full[0], x0_full[1], x0_full[2], x0_full[2]])
        lo, hi = [slo, slo, klo, klo], [shi, shi, khi, khi]
        scale = [0.05, 0.05, 0.1, 0.1]
    else:
        x0 = x0_full[:3]
        lo, hi, scale = [slo, slo, klo], [shi, shi, khi], [0.05, 0.05, 0.1]
    lo, hi, scale = np.array(lo), np.array(hi), np.array(scale)

    from scipy.optimize import minimize
    rng = np.random.default_rng(args.seed)

    label = "s_land, s_water"
    if optimize_kappa and region_kappa:
        label += ", kappa_land, kappa_water"
    elif optimize_kappa:
        label += ", kappa"
    print(f"Optimising ({label}) by Nelder-Mead"
          f"{'' if args.fix_kappa is None else f' (kappa fixed at {args.fix_kappa})'}"
          f"; {args.restarts} start(s):")

    best = None
    for r in range(args.restarts):
        start = x0 if r == 0 else np.clip(
            x0 + rng.normal(scale=scale, size=len(x0)), lo, hi)
        res = minimize(objective, start, method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 400})
        if best is None or res.fun < best.fun:
            best = res

    x = best.x
    sl, sw, kl, kw = unpack(x)

    # Final refit of the scale/nugget parameters at the optimum.
    Sigma0 = oracle.covariance(sl, sw, kappa=kl, kappa_water=kw)
    ll, scales = optimize_scales(Sigma0, Y, region_is_land,
                                 region_variance=args.region_variance,
                                 nugget=args.nugget)

    # nu = 2 s - d/2 with d = 2  =>  nu = 2 s - 1.
    nu_land, nu_water = 2.0 * sl - 1.0, 2.0 * sw - 1.0
    sig_l, sig_w, sig_e = (scales["sigma_land"], scales["sigma_water"],
                           scales["sigma_eps"])
    mu_l, mu_w = 1.0 / sig_l, 1.0 / sig_w
    sig2_mean = 0.5 * (sig_l ** 2 + sig_w ** 2)
    eta = (sig_e ** 2 / sig2_mean) if sig2_mean > 0 else 0.0

    print("\n=== MLE (numerical optimisation) ===")
    print(f"loglik      = {ll:.4f}   (objective evaluations: {ncall[0]})")
    print(f"s_land      = {sl:.4f}   (nu_land  = {nu_land:.4f})")
    print(f"s_water     = {sw:.4f}   (nu_water = {nu_water:.4f})")
    if region_kappa:
        print(f"kappa_land  = {kl:.4f}")
        print(f"kappa_water = {kw:.4f}")
    else:
        print(f"kappa       = {kl:.4f}"
              f"{'  (fixed)' if not optimize_kappa else ''}")
    if args.region_variance:
        print(f"sigma_land  = {sig_l:.6g}   (mu_land  = {mu_l:.6g})")
        print(f"sigma_water = {sig_w:.6g}   (mu_water = {mu_w:.6g})")
    else:
        print(f"sigma       = {sig_l:.6g}   (mu = {mu_l:.6g})")
    if args.nugget:
        print(f"sigma_eps   = {sig_e:.6g}   (nugget ratio eta = "
              f"sigma_eps^2/mean(sigma^2) = {eta:.4g})")

    # Persist a compact summary.
    summary = os.path.join(args.workdir, "mle_result.txt")
    with open(summary, "w") as f:
        f.write("# MLE result (numerical optimisation)\n")
        f.write(f"loglik {ll:.6f}\n")
        f.write(f"s_land {sl:.6f}\n")
        f.write(f"s_water {sw:.6f}\n")
        f.write(f"nu_land {nu_land:.6f}\n")
        f.write(f"nu_water {nu_water:.6f}\n")
        f.write(f"kappa {kl:.6f}\n")
        f.write(f"kappa_land {kl:.6f}\n")
        f.write(f"kappa_water {kw:.6f}\n")
        f.write(f"sigma_land {sig_l:.6g}\n")
        f.write(f"sigma_water {sig_w:.6g}\n")
        f.write(f"mu_land {mu_l:.6g}\n")
        f.write(f"mu_water {mu_w:.6g}\n")
        f.write(f"sigma_eps {sig_e:.6g}\n")
        f.write(f"eta {eta:.6g}\n")
        f.write(f"region_variance {int(args.region_variance)}\n")
        f.write(f"region_kappa {int(region_kappa)}\n")
        f.write(f"nugget {int(args.nugget)}\n")
    print(f"\nWrote summary to {summary}")


if __name__ == "__main__":
    main()
