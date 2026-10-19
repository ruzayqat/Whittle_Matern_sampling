#!/usr/bin/env python3
"""
Nested-disk synthetic maximum-likelihood experiment with the marginal scales mu estimated per region
(paper: Section "Synthetic validation of the estimation scheme", Table 1), by the nested scheme of the
section "Nested maximum likelihood estimation":

  outer: Nelder-Mead over theta_s = (s_core, s_ring, kappa_core, kappa_ring); for each proposal the solver
         (mpi_main_likelihood, configured as in mle_synthetic.py) runs once with D = I and writes the dense
         n_o x n_o reference covariance C_1 = Sigma(theta_s) + sigma_o^2 I ("Reference covariance output file");
  inner: maximization over theta_c = (mu_core, mu_ring) of the Gaussian log-likelihood of the replicates with
         C(mu) = D Sigma D + sigma_o^2 I, D = diag(1/mu_r(i)), reusing the cached Sigma (n_o x n_o algebra).

The region r(i) of each observation is the one used to generate the data, i.e. the per-point mu file that
mle_synthetic.generate writes (assignment by radius). The solver's "Mu override list" instead assigns mu by
the user_index of the mesh cell that contains the point, which puts 4 ring points (r just above 0.40) into
the core; that is a different model from the generating one, so it is not used here.
The outer search uses the parameterization, the three starts (cold start and two perturbed-truth starts,
rng seed + 1), the initial simplex (step 0.6) and the tolerances of mle_synthetic.fit.

Usage (work directory $NESTED_WORK, default ./work_nested; MPI ranks $MLE_NP, default 8):
  nested_profile_mu.py generate             data at the true parameters (n_r = 30, seed 20260727) and the
                                            reference covariance C(theta*) -> gen/
  nested_profile_mu.py replicates N SEED    N new replicates y ~ N(0, C(theta*))  -> gen/obs_replicates_nrN.txt
  nested_profile_mu.py check [REPS]         inner log-likelihood vs the solver, at mu = 1 and at the true mu
  nested_profile_mu.py fit [REPS]           the nested fit; result in fit_<REPS name>/result.json
REPS defaults to gen/obs_replicates.txt. Table 1 of the paper (n_r = 480):
  nested_profile_mu.py generate && nested_profile_mu.py replicates 480 20261020 &&
  nested_profile_mu.py fit work_nested/gen/obs_replicates_nr480.txt
"""
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

import mle_synthetic as ms

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.environ.get("NESTED_WORK", os.path.join(HERE, "work_nested")))
GEN = os.path.join(BASE, "gen")
os.makedirs(GEN, exist_ok=True)
ms.WORK = GEN                      # nested_config() places the observation and mu files in WORK
cfg = ms.nested_config()
regions = list(cfg.regions)        # ["core", "ring"]
mu_true = {r: float(cfg.mu[r]) for r in regions}
sigma2 = cfg.sigma_o ** 2


def usage():
    raise SystemExit(__doc__)


mode = sys.argv[1] if len(sys.argv) > 1 else usage()

if mode == "generate":
    ms.generate(cfg)
    raise SystemExit(0)

if mode == "replicates":
    n_r, seed = int(sys.argv[2]), int(sys.argv[3])
    C = np.loadtxt(os.path.join(GEN, "reference_C.txt"))
    Y = np.linalg.cholesky(C) @ np.random.default_rng(seed).standard_normal((C.shape[0], n_r))
    out = os.path.join(GEN, f"obs_replicates_nr{n_r}.txt")
    np.savetxt(out, Y, fmt="%.10e")
    print(f"n_o = {C.shape[0]}, n_r = {n_r}, seed = {seed}: "
          f"||sampleCov - C|| / ||C|| = {np.linalg.norm(Y @ Y.T / n_r - C) / np.linalg.norm(C):.3f} -> {out}")
    raise SystemExit(0)

if mode not in ("check", "fit"):
    usage()

REPS = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(GEN, "obs_replicates.txt")
WD = os.path.join(BASE, "fit_" + os.path.splitext(os.path.basename(REPS))[0])
os.makedirs(WD, exist_ok=True)
ms.WORK = WD                       # generated prm files go here
cfg.replicates = REPS
Y = np.loadtxt(REPS)               # n_o x n_r
n_o, n_r = Y.shape
mu_pt = np.loadtxt(cfg.obs_mu)     # per-point mu of the generating model: region by radius
in_core = np.isclose(mu_pt, mu_true["core"])
assert mu_pt.shape == (n_o,) and np.all(in_core | np.isclose(mu_pt, mu_true["ring"]))
masks = {"core": in_core, "ring": ~in_core}
LOG2PI = np.log(2 * np.pi)


def loglik_mu(Sigma, mu):
    """Gaussian log-likelihood of the n_r replicates for C = D Sigma D + sigma_o^2 I."""
    d = np.empty(n_o)
    for r in regions:
        d[masks[r]] = 1.0 / mu[r]
    L = np.linalg.cholesky(d[:, None] * Sigma * d[None, :] + sigma2 * np.eye(n_o))
    quad = np.sum(solve_triangular(L, Y, lower=True) ** 2)
    return -0.5 * (n_r * n_o * LOG2PI + 2.0 * n_r * np.log(np.diag(L)).sum() + quad)


def inner_max(Sigma):
    """max over (mu_core, mu_ring) > 0 in log mu, from the per-region moment estimate."""
    var_y = np.sum(Y ** 2, axis=1) / n_r
    t0 = [-0.5 * np.log(max(np.mean(var_y[masks[r]]) - sigma2, 1e-6) / np.mean(np.diag(Sigma)[masks[r]]))
          for r in regions]
    f = lambda t: -loglik_mu(Sigma, dict(zip(regions, np.exp(t))))
    res = minimize(f, np.array(t0), method="Nelder-Mead",
                   options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000, initial_simplex=np.array(
                       [t0, [t0[0] + 0.3, t0[1]], [t0[0], t0[1] + 0.3]])))
    res2 = minimize(f, res.x, method="L-BFGS-B")
    best = res2 if res2.fun <= res.fun else res
    return -best.fun, dict(zip(regions, np.exp(best.x)))


def solver_run(s, kappa, tag, with_mu_file=False):
    """Run the solver; return C_1 - sigma_o^2 I (D = I) and the solver's log-likelihood values."""
    covf, llf = os.path.join(WD, f"C_{tag}.txt"), os.path.join(WD, f"loglik_{tag}.txt")
    obs_mu = cfg.obs_mu
    if not with_mu_file:
        cfg.obs_mu = ""            # no mu file and no override list: D = I
    prm = ms.write_prm(cfg, tag, s, kappa, REPS, llf, reference_cov_file=covf)
    cfg.obs_mu = obs_mu
    ms.run_solver(prm, os.path.join(WD, f"used_{tag}.prm"))
    vals = {}
    for line in open(llf):
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("#"):
            vals[parts[0]] = parts[1]
    C1 = np.loadtxt(covf)
    os.remove(covf)
    assert abs(float(vals["nugget_s2"]) - sigma2) < 1e-12
    if not with_mu_file:
        assert abs(float(vals["mean_mu_inv2"]) - 1.0) < 1e-12, "the solver did not use D = I"
    return C1 - sigma2 * np.eye(n_o), float(vals["loglik_ref"])


if mode == "check":
    s, kappa = dict(cfg.true_s), dict(cfg.true_kappa)
    Sigma, ll1 = solver_run(s, kappa, "check_mu1")
    _, ll_true = solver_run(s, kappa, "check_mutrue", with_mu_file=True)
    print(f"at the true (s, kappa), n_r = {n_r}:")
    print(f"  mu = 1:      solver {ll1:.10f}   inner {loglik_mu(Sigma, {r: 1.0 for r in regions}):.10f}")
    print(f"  mu = truth:  solver {ll_true:.10f}   inner {loglik_mu(Sigma, mu_true):.10f}")
    llp, mup = inner_max(Sigma)
    print(f"  maximized over mu: {llp:.10f} at mu = {mup}")
    raise SystemExit(0)

# ---- fit
n_eval = [0]


def negprofile(z):
    s, kappa, _, _, _ = ms._unpack(z, cfg)
    Sigma, _ = solver_run(s, kappa, f"fit{n_eval[0]:04d}")
    ll, mu = inner_max(Sigma)
    n_eval[0] += 1
    print(f"[fit {n_eval[0]:3d}] s[" + " ".join(f"{k}={v:.4f}" for k, v in s.items()) + "] kappa["
          + " ".join(f"{k}={v:.4f}" for k, v in kappa.items()) + "] mu["
          + " ".join(f"{k}={v:.4f}" for k, v in mu.items()) + f"]  ll={ll:.6f}", flush=True)
    return -ll


cfg.fit_mu = False                 # mu is handled by the inner maximization
rng = np.random.default_rng(cfg.seed + 1)
starts = [ms._pack(cfg, {r: 0.5 * (cfg.s_lo + cfg.s_hi) for r in regions}, {r: 1.0 for r in regions})]
for _ in range(2):                 # as mle_synthetic.fit (the mu and eta draws only advance the rng)
    sp = {r: float(np.clip(cfg.true_s[r] + rng.normal(0, 0.08), cfg.s_lo + 1e-3, cfg.s_hi - 1e-3)) for r in regions}
    kp = {r: float(cfg.true_kappa[r] * np.exp(rng.normal(0, 0.4))) for r in regions}
    mp = {r: float(ms._start_mu(cfg)[r] * np.exp(rng.normal(0, 0.3))) for r in regions}
    ep = float(cfg.eta0 * np.exp(rng.normal(0, 0.6)))
    starts.append(ms._pack(cfg, sp, kp, mp, eta=ep))


def simplex(z0, step=0.6):
    sx = np.tile(np.asarray(z0, float), (len(z0) + 1, 1))
    for i in range(len(z0)):
        sx[i + 1, i] += step
    return sx


print(f"[nested fit] true s = {cfg.true_s}, kappa = {cfg.true_kappa}, mu = {mu_true}; n_o = {n_o} "
      f"({in_core.sum()} core, {(~in_core).sum()} ring), n_r = {n_r}; data {REPS}", flush=True)
best, restarts, t0 = None, [], time.time()
for si, z0 in enumerate(starts):
    print(f"\n=== restart {si} ===", flush=True)
    res = minimize(negprofile, z0, method="Nelder-Mead",
                   options=dict(xatol=1e-3, fatol=1e-3, maxiter=400, initial_simplex=simplex(z0)))
    s_hat, k_hat, _, _, _ = ms._unpack(res.x, cfg)
    Sigma, _ = solver_run(s_hat, k_hat, f"restart{si}")
    ll_hat, mu_hat = inner_max(Sigma)
    restarts.append(dict(loglik=ll_hat, s=s_hat, kappa=k_hat, mu=mu_hat, evaluations=int(res.nfev)))
    print(f"=== restart {si} done ({res.nit} iterations, {res.nfev} evaluations): "
          f"ll={ll_hat:.6f} s={s_hat} kappa={k_hat} mu={mu_hat} ===", flush=True)
    if best is None or ll_hat > best["loglik"]:
        best = restarts[-1]
json.dump(dict(data=REPS, n_o=n_o, n_r=n_r, truth=dict(s=cfg.true_s, kappa=cfg.true_kappa, mu=mu_true),
               best=best, restarts=restarts, seconds=time.time() - t0),
          open(os.path.join(WD, "result.json"), "w"), indent=1)
print(f"\nnested fit finished in {time.time() - t0:.0f} s, {n_eval[0]} outer evaluations")
print(f"est s = {best['s']}  kappa = {best['kappa']}  mu = {best['mu']}  max loglik = {best['loglik']:.6f}")
