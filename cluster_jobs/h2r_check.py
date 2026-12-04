#!/usr/bin/env python
"""Region-aware H2 assembly check for the TLR likelihood server.

Runs mpi_main_tlr_mle for one outer step at a given theta_s = (s_g, kappa_g)
per region with several assembly variants, writes the dense A of each
(--dump_A), and compares every variant with the first one (the direct,
region-aware reference):

    max|dA| / max|A|, ||dA||_F / ||A||_F, max_i |dA_ii| / A_ii,
    log det A (TLR and, with --dense_check=1, dense Cholesky) differences,
    and the assembly / extraction times reported by the server.

Variants: "direct" (--assembly=direct), "h2" (--assembly=h2: TLR(A) tile by
tile, admissible tiles from the Chebyshev interpolation of the region-pair
kernels, no dense A; its dump is the expansion of TLR(A)), "h2dense"
(--assembly=h2dense: the distributed region-aware H2 coupling applied to the
identity) and "h2legacy" (h2dense with H2_REGION_TREE=0: median-split trees,
global s, kappa of the prm file in the admissible blocks).  With --inner the
server also evaluates the log-likelihood once (rho = 1, eta given) and the
log-likelihoods are compared; --no_dump skips the dense A files (timings).

Example:
  python h2r_check.py --binary .../mpi_main_tlr_mle --prm s.prm --work W \
     --np 32 --regions "1;2" --s 0.55 0.9 --kappa 0.7 0.7 \
     --obs_coords C --obs_replicates R --variants direct h2 h2legacy
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np


def launch(args, variant, work):
    os.makedirs(work, exist_ok=True)
    for f in os.listdir(work):
        if f.startswith(("cmd_", "res_")):
            os.remove(os.path.join(work, f))
    # "name+key=value+key2=value2": extra server options of this variant
    base, *extra = variant.split("+")
    asm = {"direct": "direct", "h2": "h2", "h2dense": "h2dense", "h2legacy": "h2dense"}[base]
    dump = None if args.no_dump else os.path.join(work, "A.bin")
    cmd = ["mpirun", "--bind-to", "none", "-np", str(args.np), args.binary, os.path.abspath(args.prm), work,
           f"--regions={args.regions}", f"--ref={args.ref}", f"--assembly={asm}"] + \
          ([f"--dump_A={dump}"] if dump else []) + \
          [f"--obs_coords={args.obs_coords}", f"--obs_replicates={args.obs_replicates}"] + args.server_args.split() + \
          [f"--{e}" for e in extra]
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_PROC_BIND="false")
    env.setdefault("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
    if base == "h2legacy":
        env["H2_REGION_TREE"] = "0"
    else:
        env.pop("H2_REGION_TREE", None)
    mkl = os.environ.get("MKLROOT")
    if mkl:
        libs = [os.path.join(mkl, "lib", "intel64", f) for f in
                ("libmkl_gf_lp64.so", "libmkl_gnu_thread.so", "libmkl_core.so")]
        first = [f for f in os.environ.get("TLR_PRELOAD_FIRST", "").split(":") if f]
        if all(os.path.exists(f) for f in libs):
            env["LD_PRELOAD"] = ":".join(first + libs + ([env["LD_PRELOAD"]] if env.get("LD_PRELOAD") else []))
    log = open(os.path.join(work, "server.log"), "w")
    print(f"[check] {variant}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, dump


def request(proc, work, i, kv, timeout=6 * 3600):
    tmp = os.path.join(work, f"cmd_{i}.tmp")
    with open(tmp, "w") as f:
        for k, v in kv.items():
            f.write(f"{k} {v}\n")
    os.rename(tmp, os.path.join(work, f"cmd_{i}.txt"))
    res = os.path.join(work, f"res_{i}.txt")
    t0 = time.time()
    while not os.path.exists(res):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}; see {work}/server.log")
        if time.time() - t0 > timeout:
            raise TimeoutError(res)
        time.sleep(0.05)
    time.sleep(0.05)
    out = {}
    with open(res) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                try:
                    out[p[0]] = float(p[1])
                except ValueError:
                    out[p[0]] = p[1]
    return out


def run_variant(args, variant):
    work = os.path.join(os.path.abspath(args.work), variant.replace("+", "_").replace("=", ""))
    proc, dump = launch(args, variant, work)
    kv = {"type": "outer"}
    for g, (s, k) in enumerate(zip(args.s, args.kappa)):
        kv[f"s_{g}"] = repr(s)
        kv[f"kappa_{g}"] = repr(k)
    t0 = time.time()
    res = request(proc, work, 1, kv)
    res["wall_outer"] = time.time() - t0
    nxt = 2
    if args.inner:
        kvi = {"type": "inner", "eta": repr(args.eta), "profile": "1"}
        for g in range(len(args.s)):
            kvi[f"rho_{g}"] = "1.0"
        t0 = time.time()
        ri = request(proc, work, nxt, kvi)
        nxt += 1
        for k, v in ri.items():
            res["inner_" + k] = v
        res["wall_inner"] = time.time() - t0
    request(proc, work, nxt, {"type": "quit"})
    proc.wait()
    # assembly details printed by the server
    keys = ("Hmatrix constructed", "density:", "far-field coupling", "direct far-field coupling", "kernel tables",
            "H2 coupling rows", "dense A_ff extracted", "log det A:", "outer theta", "dense A (", "h2 tiles",
            "TLR(A) tiles", "admissible tiles against", "Algorithm 1", "own TLR Cholesky", "refined solves",
            "log det Q_post", "memory usage")
    with open(os.path.join(work, "server.log")) as f:
        lines = [l.rstrip() for l in f if any(k in l for k in keys)]
    return res, dump, lines


def compare(fa, fb, block=2048):
    """Entrywise comparison over the free DoFs (the dummy positions that pad A
    to a multiple of the tile size, unit columns e_p, are left out)."""
    n = int(round((os.path.getsize(fa) / 8) ** 0.5))
    assert os.path.getsize(fb) == os.path.getsize(fa) and n * n * 8 == os.path.getsize(fa)
    A = np.memmap(fa, dtype=np.float64, mode="r", shape=(n, n), order="F")
    B = np.memmap(fb, dtype=np.float64, mode="r", shape=(n, n), order="F")
    # dummy positions: unit columns of A
    dummy = np.zeros(n, dtype=bool)
    for j0 in range(0, n, block):
        j1 = min(n, j0 + block)
        a = np.abs(np.asarray(A[:, j0:j1]))
        jj = np.arange(j0, j1)
        dummy[j0:j1] = (a[jj, jj - j0] == 1.0) & (a.sum(axis=0) == 1.0)
    free = ~dummy
    amax = dmax = fa2 = fd2 = drel = 0.0
    arg = (0, 0)
    for j0 in range(0, n, block):
        j1 = min(n, j0 + block)
        cols = np.arange(j0, j1)[free[j0:j1]]
        if cols.size == 0:
            continue
        a = np.asarray(A[:, j0:j1])[:, free[j0:j1]][free]
        d = np.asarray(B[:, j0:j1])[:, free[j0:j1]][free] - a
        amax = max(amax, float(np.abs(a).max()))
        k = int(np.abs(d).argmax())
        if abs(d.flat[k]) > dmax:
            dmax = float(abs(d.flat[k]))
            rows = np.flatnonzero(free)
            arg = (int(rows[k // d.shape[1]]), int(cols[k % d.shape[1]]))
        fa2 += float((a * a).sum())
        fd2 += float((d * d).sum())
        # diagonal entries of these columns: row index of column c among the free rows
        rpos = np.searchsorted(np.flatnonzero(free), cols)
        diag_a = a[rpos, np.arange(cols.size)]
        diag_d = d[rpos, np.arange(cols.size)]
        drel = max(drel, float((np.abs(diag_d) / np.abs(diag_a)).max()))
    return dict(n=n, n_free=int(free.sum()), max_abs_A=amax, max_abs_dA=dmax, rel_max=dmax / amax, at=arg,
                rel_fro=(fd2 / fa2) ** 0.5, rel_diag=drel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--prm", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--np", type=int, default=32)
    ap.add_argument("--regions", required=True, help='user indices per region, e.g. "1,3;2,4"')
    ap.add_argument("--ref", type=int, default=1)
    ap.add_argument("--s", type=float, nargs="+", required=True)
    ap.add_argument("--kappa", type=float, nargs="+", required=True)
    ap.add_argument("--obs_coords", required=True)
    ap.add_argument("--obs_replicates", required=True)
    ap.add_argument("--server_args", default="--tile=512 --dense_check=1 --threads=64 --near=table")
    ap.add_argument("--variants", nargs="+", default=["direct", "h2"])
    ap.add_argument("--keep", action="store_true", help="keep the dense A files")
    ap.add_argument("--no_dump", action="store_true", help="no dense A files (timing runs)")
    ap.add_argument("--inner", action="store_true", help="also one inner (log-likelihood) evaluation")
    ap.add_argument("--eta", type=float, default=0.05, help="relative nugget of the inner evaluation")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    assert len(args.s) == len(args.kappa) == len(args.regions.split(";"))

    results = {}
    for v in args.variants:
        res, dump, lines = run_variant(args, v)
        results[v] = dict(res=res, dump=dump)
        print(f"[check] ---- {v}: wall {res['wall_outer']:.1f} s, sec_assemble {res.get('sec_assemble')}, "
              f"sec_extract {res.get('sec_extract')}, sec_potrfA {res.get('sec_potrfA')}, sec_alg1 "
              f"{res.get('sec_alg1')}, logdetA {res.get('logdetA')}, logdetA_dense {res.get('logdetA_dense')}"
              + (f", loglik {res.get('inner_loglik')} (inner {res.get('wall_inner', 0):.1f} s, refine_res "
                 f"{res.get('inner_refine_res')})" if args.inner else ""), flush=True)
        for l in lines:
            print("    " + l, flush=True)

    ref = args.variants[0]
    summary = {"label": args.label, "reference": ref, "variants": {}}
    for v in args.variants[1:]:
        c = {} if args.no_dump else compare(results[ref]["dump"], results[v]["dump"])
        r0, r1 = results[ref]["res"], results[v]["res"]
        for k in ("inner_loglik", "inner_logdetQpost", "inner_quad_unit", "logdetQ"):
            c["d_" + k] = r1.get(k, float("nan")) - r0.get(k, float("nan"))
        for k in ("sec_potrfA", "sec_alg1", "sec_total", "wall_inner"):
            c[f"{k}_ref"] = r0.get(k)
            c[k] = r1.get(k)
        c["dlogdetA_tlr"] = r1.get("logdetA", float("nan")) - r0.get("logdetA", float("nan"))
        c["dlogdetA_dense"] = r1.get("logdetA_dense", float("nan")) - r0.get("logdetA_dense", float("nan"))
        c["logdetA_dense_ref"] = r0.get("logdetA_dense")
        c["logdetA_dense"] = r1.get("logdetA_dense")
        for k in ("sec_assemble", "sec_extract", "sec_density", "sec_near", "sec_K", "wall_outer"):
            c[f"{k}_ref"] = r0.get(k)
            c[k] = r1.get(k)
        summary["variants"][v] = c
        if not args.no_dump:
            print(f"[check] {v} vs {ref}: max|dA|/max|A| = {c['rel_max']:.3e} (at {c['at']}), "
                  f"||dA||_F/||A||_F = {c['rel_fro']:.3e}, max |dA_ii|/A_ii = {c['rel_diag']:.3e}", flush=True)
        print(f"[check] {v} vs {ref}: d logdet A (dense) = {c['dlogdetA_dense']:.6g}, (TLR) = "
              f"{c['dlogdetA_tlr']:.6g}, d logdet Q = {c['d_logdetQ']:.6g}, d loglik = {c['d_inner_loglik']:.6g}",
              flush=True)
    with open(os.path.join(os.path.abspath(args.work), "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))
    if not args.keep:
        for v in args.variants:
            try:
                if results[v]["dump"]:
                    os.remove(results[v]["dump"])
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
