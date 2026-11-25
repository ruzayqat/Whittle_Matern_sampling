#!/usr/bin/env python3
"""Nested maximum-likelihood estimation with the scalable TLR likelihood.

The C++ server ``mpi_main_tlr_mle`` (solver/source/mpi_main_tlr_mle.cc) keeps
the mesh, the observation operator and the data in memory and evaluates, for
R regions (each with its own smoothness s_r, inverse range kappa_r and
marginal scale mu_r) and a relative nugget eta,

  outer(theta_s)   theta_s = (s_0..s_{R-1}, kappa_0..kappa_{R-1}):
                   assemble A(theta_s), TLR(A) + TLR Cholesky (log det A) and
                   TLR(Q) by Algorithm 1 (expensive, once per theta_s);
  inner(rho, eta)  rho_r = mu_r / mu_ref:
                   sparse update of TLR(Q_post), TLR Cholesky and
                   TLR-preconditioned refined solves (cheap, reuses TLR(Q)).

The overall scale a = 1/mu_ref is profiled out in closed form.  The search is
nested: the derivative-free trust-region method BOBYQA (Py-BOBYQA) over the
2R shape parameters (s_r, log kappa_r), and for every outer point an inner
BOBYQA over (log rho_r, r != ref; log eta) warm-started at the best inner
optimum found so far.  Compared with a joint Nelder--Mead search over all
3R + 1 parameters in which every evaluation re-assembles the operator, this
needs one operator assembly per outer point and none for the scale/nugget
directions.

Usage (inside a Slurm allocation):
  python tlr_mle_driver.py fit   --prm P --work W --np 64 --regions land:1,3 water:2,4 --ref water
  python tlr_mle_driver.py point --prm P --work W --theta s_0 .. kappa_0 .. [--rho r_0 .. --eta E]
  python tlr_mle_driver.py sample --prm P --work W --final final_point.json --n 450
"""

import argparse
import json
import math
import os
import signal
import subprocess
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BINARY = os.environ.get("TLR_BINARY", os.path.join(REPO, "solver", "build", "source", "mpi_main_tlr_mle"))

# Table 1 (Massachusetts) estimates: starting values for land-like / water regions.
TABLE1 = dict(s_land=0.701, s_water=0.796, kappa_land=0.130, kappa_water=0.246,
              mu_land=0.190, mu_water=0.220, eta=0.047)
S_LO, S_HI = 0.51, 0.95
K_LO, K_HI = 0.005, 5.0


def parse_regions(specs):
    names, ids = [], []
    for sp in specs:
        name, lst = sp.split(":")
        names.append(name)
        ids.append([int(v) for v in lst.split(",") if v])
    return names, ids


class Server:
    """File-based client of the persistent MPI likelihood server."""

    def __init__(self, prm, work, np_ranks, server_args, region_ids, ref, mpirun="mpirun"):
        self.work = os.path.abspath(work)
        os.makedirs(self.work, exist_ok=True)
        for f in os.listdir(self.work):
            if f.startswith(("cmd_", "res_")):
                os.remove(os.path.join(self.work, f))
        self.id = 0
        self.R = len(region_ids)
        reg = ";".join(",".join(str(u) for u in g) for g in region_ids)
        cmd = [mpirun, "--bind-to", "none", "-np", str(np_ranks), BINARY, os.path.abspath(prm), self.work,
               f"--regions={reg}", f"--ref={ref}"] + server_args
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_PROC_BIND="false")
        # OpenMPI's shared-memory single-copy (CMA, process_vm_readv) is not
        # permitted on Blanca ("Read -1, expected ..., errno = 1"): use copy-in/out.
        env.setdefault("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
        # deal.II links GSL's reference CBLAS (libgslcblas), whose cblas_* symbols
        # would shadow MKL's: preload MKL so that every BLAS call is MKL's.
        mkl = os.environ.get("MKLROOT")
        if mkl:
            libs = [os.path.join(mkl, "lib", "intel64", f) for f in
                    ("libmkl_gf_lp64.so", "libmkl_gnu_thread.so", "libmkl_core.so")]
            # libraries that must precede MKL (e.g. the AMD CPU-dispatch fix
            # libfakeintel.so on Alpine's AMD EPYC nodes)
            first = [f for f in os.environ.get("TLR_PRELOAD_FIRST", "").split(":") if f]
            if all(os.path.exists(f) for f in libs):
                env["LD_PRELOAD"] = ":".join(first + libs + ([env["LD_PRELOAD"]] if env.get("LD_PRELOAD") else []))
        self.logf = open(os.path.join(self.work, "server.log"), "a")
        print("[driver] launching:", " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(cmd, cwd=self.work, env=env, stdout=self.logf, stderr=subprocess.STDOUT)

    def request(self, kv, timeout=48 * 3600):
        self.id += 1
        tmp = os.path.join(self.work, f"cmd_{self.id}.tmp")
        with open(tmp, "w") as f:
            for k, v in kv.items():
                f.write(f"{k} {v}\n")
        os.rename(tmp, os.path.join(self.work, f"cmd_{self.id}.txt"))
        res = os.path.join(self.work, f"res_{self.id}.txt")
        t0 = time.time()
        while not os.path.exists(res):
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with code {self.proc.returncode}; see {self.logf.name}")
            if time.time() - t0 > timeout:
                raise TimeoutError(res)
            time.sleep(0.05)
        out = {}
        with open(res) as f:
            for line in f:
                p = line.split()
                if len(p) == 2:
                    try:
                        out[p[0]] = float(p[1])
                    except ValueError:
                        out[p[0]] = p[1]
        return out

    def outer(self, s, kappa):
        kv = dict(type="outer")
        for g in range(self.R):
            kv[f"s_{g}"] = repr(float(s[g]))
            kv[f"kappa_{g}"] = repr(float(kappa[g]))
        return self.request(kv)

    def inner(self, rho, eta, profile=True, a=1.0):
        kv = dict(type="inner", profile=int(profile), a=repr(float(a)))
        if np.ndim(eta) == 0:
            kv["eta"] = repr(float(eta))
        else:  # one relative nugget per region
            for g, e in enumerate(eta):
                kv[f"eta_{g}"] = repr(float(e))
        for g in range(self.R):
            kv[f"rho_{g}"] = repr(float(rho[g]))
        return self.request(kv)

    def close(self):
        try:
            self.request(dict(type="quit"), timeout=600)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=300)
        except Exception:
            self.proc.send_signal(signal.SIGTERM)


class NestedMLE:
    def __init__(self, server, names, ref, logpath, rho0, eta0, inner_maxfun=60, inner_rhobeg=0.12,
                 inner_rhoend=2e-4, nugget="common"):
        self.srv = server
        self.inner_rhobeg = inner_rhobeg
        self.inner_rhoend = inner_rhoend
        self.names = names
        self.R = len(names)
        self.ref = ref
        self.free = [g for g in range(self.R) if g != ref]
        self.log = open(logpath, "a")
        self.inner_maxfun = inner_maxfun
        self.nugget = nugget
        e0 = [float(eta0)] * self.R if np.ndim(eta0) == 0 else [float(v) for v in eta0]
        if nugget == "common":
            e0 = [float(np.exp(np.mean(np.log(e0))))]
        self.best_inner = np.array([math.log(rho0[g]) for g in self.free] + [math.log(v) for v in e0])
        self.history = []
        self.n_inner = 0

    def rho_of(self, u):
        rho = [1.0] * self.R
        for i, g in enumerate(self.free):
            rho[g] = math.exp(u[i])
        return rho

    def eta_fields(self, u, best):
        """Record fields of the nugget(s): eta (geometric mean if per region), eta_<name>, sigma2_o(_<name>)."""
        e = self.eta_of(u)
        out = dict(sigma2_o=best.get("sigma2_o"))
        if self.nugget == "common":
            out["eta"] = e
        else:
            out["eta"] = float(np.exp(np.mean(np.log(e))))
            for g, n in enumerate(self.names):
                out[f"eta_{n}"] = e[g]
                out[f"sigma2_o_{n}"] = best.get(f"sigma2_o_{g}")
        return out

    def eta_of(self, u):
        """The relative nugget(s): a scalar, or a list with one value per region."""
        e = [math.exp(v) for v in u[len(self.free):]]
        return e[0] if self.nugget == "common" else e

    def inner_opt(self, theta):
        import pybobyqa
        cache = {}

        def f(u):
            key = tuple(round(float(v), 12) for v in u)
            if key not in cache:
                r = self.srv.inner(self.rho_of(u), self.eta_of(u))
                self.n_inner += 1
                ll = r.get("loglik")
                if not isinstance(ll, float) or not math.isfinite(ll):
                    # failed factorization (not positive definite): reject the point
                    r["loglik"] = -1e30
                cache[key] = r
                self.log.write(json.dumps(dict(kind="inner", theta=theta, u=list(map(float, u)), **r)) + "\n")
                self.log.flush()
            return -cache[key]["loglik"]

        ne = 1 if self.nugget == "common" else self.R
        lo = np.array([math.log(0.02)] * len(self.free) + [math.log(1e-6)] * ne)
        hi = np.array([math.log(50.0)] * len(self.free) + [math.log(2.0)] * ne)
        u0 = np.clip(self.best_inner, lo + 1e-6, hi - 1e-6)
        # first inner search from the user's start: wide trust region; later
        # searches are warm-started at the previous inner optimum
        rb = self.inner_rhobeg if self.n_inner > 0 else 0.25
        sol = pybobyqa.solve(f, u0, bounds=(lo, hi), rhobeg=rb, rhoend=self.inner_rhoend, maxfun=self.inner_maxfun,
                             seek_global_minimum=False)
        best = cache[min(cache, key=lambda k: -cache[k]["loglik"])]
        self.best_inner = np.array(sol.x, dtype=float)
        return float(-sol.f), sol.x, best, len(cache)

    def outer_f(self, x):
        s = [float(v) for v in x[:self.R]]
        kappa = [float(math.exp(v)) for v in x[self.R:]]
        theta = {f"s_{n}": s[g] for g, n in enumerate(self.names)}
        theta.update({f"kappa_{n}": kappa[g] for g, n in enumerate(self.names)})
        t0 = time.time()
        ro = self.srv.outer(s, kappa)
        t1 = time.time()
        ll, u, best, nin = self.inner_opt(theta)
        t2 = time.time()
        rho = self.rho_of(u)
        rec = dict(kind="outer", **theta, loglik=ll, **self.eta_fields(u, best),
                   **{f"rho_{n}": rho[g] for g, n in enumerate(self.names)},
                   **{f"mu_{n}": best.get(f"mu_{g}") for g, n in enumerate(self.names)},
                   n_inner=nin, sec_outer=t1 - t0, sec_inner=t2 - t1, outer=ro)
        self.history.append(rec)
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        sv = ",".join(f"{v:.4f}" for v in s)
        kv = ",".join(f"{v:.4f}" for v in kappa)
        mv = ",".join(f"{best.get(f'mu_{g}', float('nan')):.4f}" for g in range(self.R))
        ev = ",".join(f"{rec[f'eta_{n}']:.5f}" for n in self.names) if self.nugget == "region" else f"{rec['eta']:.5f}"
        print(f"[outer {len(self.history):3d}] s=({sv}) kappa=({kv}) mu=({mv}) eta=({ev}) "
              f"ll={ll:.4f} [outer {t1 - t0:.0f}s, inner {nin}x {t2 - t1:.0f}s]", flush=True)
        return -ll


# Starting scale ratios rho = mu_r / mu_ref (ref: warm water) for the named
# regions of the seven-region scheme (era5_domain.classify_b7); unknown
# land-like regions start at the Table 1 land/water ratio.
RHO_START = dict(highland=0.4, coolatl=0.7, gulf=1.0, lakes=0.6, warmatl=1.0, water=1.0)
WATER_WORDS = ("water", "ocean", "sea", "atl", "gulf", "lake")


def default_starts(names):
    s, k, rho = [], [], []
    for n in names:
        water = any(w in n for w in WATER_WORDS)
        s.append(TABLE1["s_water"] if water else TABLE1["s_land"])
        k.append(TABLE1["kappa_water"] if water else TABLE1["kappa_land"])
        rho.append(RHO_START.get(n, 1.0 if water else TABLE1["mu_land"] / TABLE1["mu_water"]))
    return s, k, rho


def record_eta(rec, names):
    """The nugget(s) of a stored point: one per region if present, else the common eta."""
    if all(f"eta_{n}" in rec for n in names):
        return [rec[f"eta_{n}"] for n in names]
    return rec["eta"]


def best_outer_record(path):
    """Best outer record of an earlier history.jsonl (resume / polish), or a final_point.json."""
    if path.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    best = None
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "outer" and (best is None or r["loglik"] > best["loglik"]):
                best = r
    if best is None:
        raise RuntimeError(f"no outer evaluation in {path}")
    return best


def cmd_fit(args):
    import pybobyqa
    names, ids = parse_regions(args.regions)
    ref = names.index(args.ref)
    s0, k0, rho0 = default_starts(names)
    eta0 = args.start_eta[0] if len(args.start_eta) == 1 else list(args.start_eta)
    if args.start_s:
        s0 = args.start_s
    if args.start_kappa:
        k0 = args.start_kappa
    if args.start_rho:
        rho0 = args.start_rho
    resumed = None
    if args.init_from:
        # resume from the best point of an earlier run (same regions)
        resumed = best_outer_record(args.init_from)
        s0 = [resumed[f"s_{n}"] for n in names]
        k0 = [resumed[f"kappa_{n}"] for n in names]
        if not args.init_shape_only:
            rho0 = [resumed[f"rho_{n}"] for n in names]
            eta0 = record_eta(resumed, names)
        print(f"[driver] resuming from {args.init_from}{' (s, kappa only)' if args.init_shape_only else ''}: "
              f"loglik {resumed['loglik']:.4f}", flush=True)
    srv = Server(args.prm, args.work, args.np, args.server_args.split(), ids, ref)
    try:
        mle = NestedMLE(srv, names, ref, os.path.join(args.work, "history.jsonl"), rho0, eta0,
                        inner_maxfun=args.inner_maxfun, inner_rhobeg=args.inner_rhobeg,
                        inner_rhoend=args.inner_rhoend, nugget=args.nugget)
        if resumed is not None and not args.init_shape_only:
            mle.n_inner = 1  # warm inner start: the stored optimum, not the wide first search
        R = len(names)
        x0 = np.array(list(s0) + [math.log(v) for v in k0])
        lo = np.array([args.s_lo] * R + [math.log(K_LO)] * R)
        hi = np.array([args.s_hi] * R + [math.log(K_HI)] * R)
        x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
        t0 = time.time()
        stages = []
        if args.maxfun > 0:
            print(f"[driver] stage 1: maxfun {args.maxfun}, rhobeg {args.rhobeg}, rhoend {args.rhoend}, "
                  f"inner maxfun {mle.inner_maxfun}", flush=True)
            sol = pybobyqa.solve(mle.outer_f, x0, bounds=(lo, hi), rhobeg=args.rhobeg, rhoend=args.rhoend,
                                 maxfun=args.maxfun, scaling_within_bounds=True, seek_global_minimum=False)
            stages.append(dict(stage=1, n_outer=len(mle.history), flag=int(sol.flag), msg=str(sol.msg)))
        if args.polish_maxfun > 0 and mle.history:
            # polish: restart from the best point with small outer steps and a
            # larger, tighter inner search (outer points now differ little)
            best = min(mle.history, key=lambda r: -r["loglik"])
            xb = np.array([best[f"s_{n}"] for n in names] + [math.log(best[f"kappa_{n}"]) for n in names])
            e = record_eta(best, names)
            mle.best_inner = np.array([math.log(best[f"rho_{names[g]}"]) for g in mle.free] +
                                      [math.log(v) for v in ([e] if np.ndim(e) == 0 else e)])
            mle.inner_maxfun = args.polish_inner_maxfun
            mle.inner_rhoend = args.polish_inner_rhoend
            mle.inner_rhobeg = args.polish_inner_rhobeg
            print(f"[driver] stage 2 (polish) from loglik {best['loglik']:.4f}: maxfun {args.polish_maxfun}, "
                  f"rhobeg {args.polish_rhobeg}, rhoend {args.polish_rhoend}, inner maxfun {mle.inner_maxfun}",
                  flush=True)
            n1 = len(mle.history)
            sol2 = pybobyqa.solve(mle.outer_f, np.clip(xb, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                                  rhobeg=args.polish_rhobeg, rhoend=args.polish_rhoend, maxfun=args.polish_maxfun,
                                  scaling_within_bounds=True, seek_global_minimum=False)
            stages.append(dict(stage=2, n_outer=len(mle.history) - n1, flag=int(sol2.flag), msg=str(sol2.msg)))
        best = min(mle.history, key=lambda r: -r["loglik"])
        out = dict(best=best, regions=dict(zip(names, ids)), ref=args.ref, n_outer=len(mle.history),
                   n_inner=mle.n_inner, seconds=time.time() - t0, stages=stages,
                   start=dict(s=list(s0), kappa=list(k0), rho=list(rho0), eta=eta0, init_from=args.init_from))
        with open(os.path.join(args.work, "mle_result.json"), "w") as f:
            json.dump(out, f, indent=1, default=float)
        print(json.dumps(out, indent=1, default=float))
    finally:
        srv.close()


def cmd_point(args):
    """One outer evaluation, then given (rho, eta) points or an inner optimization."""
    names, ids = parse_regions(args.regions)
    ref = names.index(args.ref)
    R = len(names)
    srv = Server(args.prm, args.work, args.np, args.server_args.split(), ids, ref)
    try:
        t = args.theta
        if args.from_best:
            best = best_outer_record(args.from_best)
            t = [best[f"s_{n}"] for n in names] + [best[f"kappa_{n}"] for n in names]
        ro = srv.outer(t[:R], t[R:])
        print("[outer]", json.dumps(ro), flush=True)
        if args.from_best:
            # high-accuracy re-evaluation at the best point of a history:
            # inner search started at its (rho, eta), wider budget, tight tolerance
            best = best_outer_record(args.from_best)
            rho0 = [best[f"rho_{n}"] for n in names]
            e0 = record_eta(best, names)
            mle = NestedMLE(srv, names, ref, os.path.join(args.work, "history.jsonl"), rho0, e0,
                            inner_maxfun=args.inner_maxfun, inner_rhobeg=args.inner_rhobeg,
                            inner_rhoend=args.inner_rhoend, nugget="common" if np.ndim(e0) == 0 else "region")
            mle.n_inner = 1  # warm: start from the stored inner optimum with inner_rhobeg
            ll, u, rb, nin = mle.inner_opt({"theta": list(t)})
            rho = mle.rho_of(u)
            rec = dict(loglik=ll, n_inner=nin, loglik_search=best["loglik"], **mle.eta_fields(u, rb),
                       **{f"s_{n}": t[g] for g, n in enumerate(names)},
                       **{f"kappa_{n}": t[R + g] for g, n in enumerate(names)},
                       **{f"rho_{n}": rho[g] for g, n in enumerate(names)},
                       **{f"mu_{n}": rb.get(f"mu_{g}") for g, n in enumerate(names)},
                       a=rb.get("a"), outer=ro)
            with open(os.path.join(args.work, "final_point.json"), "w") as f:
                json.dump(rec, f, indent=1, default=float)
            print("[final]", json.dumps(rec, default=float), flush=True)
        elif args.rho:
            ri = srv.inner(args.rho, args.eta, profile=not args.fixed_a, a=args.a)
            print("[inner]", json.dumps(dict(rho=args.rho, eta=args.eta, **ri)), flush=True)
        else:
            _, _, rho0 = default_starts(names)
            mle = NestedMLE(srv, names, ref, os.path.join(args.work, "history.jsonl"), rho0, args.eta or 0.05,
                            inner_maxfun=args.inner_maxfun)
            ll, u, best, nin = mle.inner_opt({"theta": list(t)})
            print("[inner-opt]", json.dumps(dict(loglik=ll, u=list(map(float, u)), n=nin, **best)), flush=True)
    finally:
        srv.close()


def cmd_sample(args):
    """Samples of the fitted model at the observation points.

    One outer step at the fitted theta_s, then u = A^{-1} M^{1/2} z (dense
    Cholesky of A, lumped mass) evaluated at the observation points, so that
    u ~ N(0, Q^{-1}) with Q = A M^{-1} A, and the observation-scale samples
    y = u / mu_r(x) + sigma_o * eps, which have the fitted covariance C of the
    July anomalies.  Writes samples.npz (input rows, regions, u, y).
    """
    names, ids = parse_regions(args.regions)
    ref = names.index(args.ref)
    R = len(names)
    if args.final.endswith(".jsonl"):
        fp = best_outer_record(args.final)  # best point of a search history
    else:
        with open(args.final) as f:
            fp = json.load(f)
    t = [fp[f"s_{n}"] for n in names] + [fp[f"kappa_{n}"] for n in names]
    mu = np.array([fp[f"mu_{n}"] for n in names])
    sig = np.array([math.sqrt(fp.get(f"sigma2_o_{n}", fp["sigma2_o"])) for n in names])
    rho = [fp.get(f"rho_{n}", 1.0) for n in names]
    val = dict(theta=t, rho=rho, eta=fp.get("eta"), loglik_reported=fp.get("loglik"))
    srv = Server(args.prm, args.work, args.np, args.server_args.split(), ids, ref)
    try:
        ro = srv.outer(t[:R], t[R:])
        print("[outer]", json.dumps(ro), flush=True)
        t0 = time.time()
        rs = srv.request(dict(type="sample", n=args.n, seed=args.seed))
        print("[sample]", json.dumps(rs), f"({time.time() - t0:.1f} s)", flush=True)
        val.update(logdetA_tlr=rs.get("logdetA"), logdetA_dense=rs.get("logdetA_dense"))
        if "eta" in fp:
            ri = srv.inner(rho, record_eta(fp, names))  # likelihood at the point (Algorithm 1 route)
            print("[inner]", json.dumps(ri), flush=True)
            val.update(loglik_alg1=ri.get("loglik"), logdetQpost_alg1=ri.get("logdetQpost"),
                       a_alg1=ri.get("a"), sec_outer=ro.get("sec_total"), sec_inner=ri.get("sec"))
    finally:
        srv.close()
    if args.validate and "eta" in fp:
        # the same point with TLR(Q) compressed from the exact dense Q = A M^{-1} A
        # (no Algorithm 1) and dense Cholesky factorizations of A and Q_post
        srv = Server(args.prm, os.path.join(args.work, "exact"), args.np,
                     args.server_args.split() + ["--exact_q=1", "--dense_check=1"], ids, ref)
        try:
            ro2 = srv.outer(t[:R], t[R:])
            ri2 = srv.inner(rho, record_eta(fp, names))
            print("[inner exact Q]", json.dumps(ri2), flush=True)
            val.update(loglik_exactQ=ri2.get("loglik"), logdetQpost_exactQ_tlr=ri2.get("logdetQpost"),
                       logdetQpost_dense=ri2.get("logdetQpost_dense"), logdetA_dense_check=ro2.get("logdetA_dense"))
        finally:
            srv.close()
    with open(os.path.join(args.work, "validation.json"), "w") as f:
        json.dump(val, f, indent=1, default=float)
    print("[validation]", json.dumps(val, default=float), flush=True)
    n_o, n = int(rs["n_o"]), int(rs["n"])
    U = np.fromfile(rs["file"], dtype=np.float64).reshape(n, n_o).T  # (n_o, n)
    rows = np.loadtxt(rs["rows"])
    raw, reg = rows[:, 0].astype(int), rows[:, 1].astype(int)
    sd = rows[:, 2] if rows.shape[1] > 2 else np.ones(len(raw))  # normalization (1 if not normalized)
    rng = np.random.default_rng(args.seed + 7919)
    Y = U / (mu[reg] * sd)[:, None] + sig[reg][:, None] * rng.standard_normal(U.shape)
    out = os.path.join(args.work, "samples.npz")
    np.savez_compressed(out, rows=raw, reg=reg, names=np.array(names), u=U.astype(np.float32),
                        y=Y.astype(np.float32), s=np.array(t[:R]), kappa=np.array(t[R:]), mu=mu, sigma_o=sig,
                        sd=sd, seed=args.seed, final=os.path.abspath(args.final))
    sd_model = np.array([Y[reg == g].std() for g in range(R)])
    print("[samples] wrote", out, "| SD of y per region:",
          ", ".join(f"{names[g]} {sd_model[g]:.3f}" for g in range(R)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "point", "sample"):
        q = sub.add_parser(name)
        q.add_argument("--prm", required=True)
        q.add_argument("--work", required=True)
        q.add_argument("--np", type=int, default=64)
        q.add_argument("--server_args", default="")
        q.add_argument("--regions", nargs="+", default=["land:1,3", "water:2,4"])
        q.add_argument("--ref", default="water")
        q.add_argument("--inner_maxfun", type=int, default=60)
        q.add_argument("--inner_rhobeg", type=float, default=0.12)
        q.add_argument("--inner_rhoend", type=float, default=2e-4)
    f = sub.choices["fit"]
    f.add_argument("--start_s", type=float, nargs="*", default=None)
    f.add_argument("--start_kappa", type=float, nargs="*", default=None)
    f.add_argument("--start_rho", type=float, nargs="*", default=None)
    f.add_argument("--start_eta", type=float, nargs="+", default=[TABLE1["eta"]],
                   help="one value, or one per region (with --nugget region)")
    f.add_argument("--nugget", choices=["common", "region"], default="common",
                   help="one relative nugget for all regions or one per region")
    f.add_argument("--s_lo", type=float, default=S_LO, help="lower bound of every s_r (> 1/2)")
    f.add_argument("--s_hi", type=float, default=S_HI, help="upper bound of every s_r (< 1; needs --max_order >= s_hi)")
    f.add_argument("--init_from", default=None, help="resume from the best point of an earlier history.jsonl")
    f.add_argument("--init_shape_only", action="store_true",
                   help="take only (s, kappa) from --init_from; scales and nuggets from --start_rho/--start_eta")
    f.add_argument("--polish_maxfun", type=int, default=0, help="stage 2 (polish) outer budget; 0 = none")
    f.add_argument("--polish_rhobeg", type=float, default=0.015)
    f.add_argument("--polish_rhoend", type=float, default=2e-4)
    f.add_argument("--polish_inner_maxfun", type=int, default=150)
    f.add_argument("--polish_inner_rhobeg", type=float, default=0.05)
    f.add_argument("--polish_inner_rhoend", type=float, default=1e-4)
    f.add_argument("--rhobeg", type=float, default=0.08)
    f.add_argument("--rhoend", type=float, default=1e-3)
    f.add_argument("--maxfun", type=int, default=120)
    q = sub.choices["point"]
    q.add_argument("--theta", type=float, nargs="*", default=None, help="s_0..s_{R-1} kappa_0..kappa_{R-1}")
    q.add_argument("--from_best", default=None, help="history.jsonl: re-evaluate its best point (theta, rho, eta)")
    q.add_argument("--rho", type=float, nargs="*", default=None, help="rho per region (ref ignored)")
    q.add_argument("--eta", type=float, default=None)
    q.add_argument("--fixed_a", action="store_true")
    q.add_argument("--a", type=float, default=1.0)
    q = sub.choices["sample"]
    q.add_argument("--final", required=True,
                   help="final_point.json of a fit, or a history.jsonl (its best point): theta, mu_r, sigma2_o")
    q.add_argument("--n", type=int, default=450, help="number of samples")
    q.add_argument("--seed", type=int, default=20261124)
    q.add_argument("--validate", action="store_true",
                   help="also evaluate the point with the exact dense Q and dense Cholesky factorizations")
    args = p.parse_args()
    dict(fit=cmd_fit, point=cmd_point, sample=cmd_sample)[args.cmd](args)


if __name__ == "__main__":
    main()
