#!/usr/bin/env python3
"""Profile of the log-likelihood in the inverse range of one region.

All other parameters are held at a given point (best outer record of a history,
or a final_point.json); kappa of REGION takes the values KAPPAS.  For every
value: one outer step and the inner evaluation at the point's scale ratios and
nuggets (fixed), plus an inner re-optimization of (rho, eta) started there.
usage: profile_kappa.py PRM WORK POINT REGION "SERVER ARGS" k1 k2 ...
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlr_mle_driver as T

prm, work, point, region, server_args = sys.argv[1:6]
kappas = [float(v) for v in sys.argv[6:]]
names = ["cold_land", "highplains", "midlat_land", "subtrop_land", "lakes_stl", "shelf", "subtrop_sea", "tropical"]
ids = [[g + 1] for g in range(8)]
fp = T.best_outer_record(point)
s = [fp[f"s_{n}"] for n in names]
k0 = [fp[f"kappa_{n}"] for n in names]
rho = [fp[f"rho_{n}"] for n in names]
eta = T.record_eta(fp, names)
g = names.index(region)
print(f"[profile] point {point}: loglik {fp['loglik']:.3f}, kappa_{region} = {k0[g]:.5f}", flush=True)
srv = T.Server(prm, work, 32, server_args.split(), ids, 6)
out = []
try:
    for kv in kappas:
        k = list(k0)
        k[g] = kv
        srv.outer(s, k)
        r = srv.inner(rho, eta)
        mle = T.NestedMLE(srv, names, 6, os.path.join(work, "history.jsonl"), rho, eta, inner_maxfun=60,
                          inner_rhobeg=0.05, inner_rhoend=1e-4, nugget="region" if isinstance(eta, list) else "common")
        mle.n_inner = 1
        ll_opt, u, best, nin = mle.inner_opt({"theta": s + k})
        rec = dict(kappa=kv, loglik_fixed_inner=r["loglik"], loglik_reoptimized=ll_opt, n_inner=nin,
                   range_km=math.sqrt(8 * (2 * s[g] - 1)) / kv * 111.19)
        out.append(rec)
        print("[profile]", json.dumps(rec), flush=True)
finally:
    srv.close()
with open(os.path.join(work, "profile.json"), "w") as f:
    json.dump(dict(region=region, point=point, s=s[g], results=out), f, indent=1)
