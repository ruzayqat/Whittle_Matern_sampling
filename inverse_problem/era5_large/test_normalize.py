#!/usr/bin/env python3
"""Checks of the normalized model and the per-region nuggets (server built in solver/build_norm).

  regression  : normalize off, one eta given as a common value and as equal per-region values;
                both must reproduce the log-likelihood of the final 8-region point
  normalized  : normalize on (with the dense check of the standard deviations), detrended data,
                log-likelihood at the final point with one nugget per region
usage: test_normalize.py regression|normalized PRM WORK FINAL_POINT REPLICATES
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlr_mle_driver as T
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))

mode, prm, work, final, reps = sys.argv[1:6]
D = os.path.join(DATA, "era5_B")
names = ["cold_land", "highplains", "midlat_land", "subtrop_land", "lakes_stl", "shelf", "subtrop_sea", "tropical"]
ids = [[g + 1] for g in range(8)]
fp = json.load(open(final))
s = [fp[f"s_{n}"] for n in names]
k = [fp[f"kappa_{n}"] for n in names]
rho = [fp[f"rho_{n}"] for n in names]
eta = fp["eta"]
args = (f"--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --near=table --local_duffy=1 "
        f"--near_xi=4 --near_eta=9 --threads=64 --obs_coords={D}/obs_coords.txt --obs_replicates={reps}").split()
if mode == "normalized":
    args += ["--normalize=1", "--dense_check=1"]
srv = T.Server(prm, work, 32, args, ids, 6)
try:
    ro = srv.outer(s, k)
    print("[outer]", json.dumps(ro), flush=True)
    r1 = srv.inner(rho, eta)
    r2 = srv.inner(rho, [eta] * 8)
    print(f"[check] common eta: loglik {r1['loglik']:.6f}; equal per-region etas: {r2['loglik']:.6f}; "
          f"final point: {fp['loglik']:.6f}", flush=True)
    if mode == "normalized":
        e = [eta] * 6 + [eta / 10, eta / 10]
        r3 = srv.inner(rho, e)
        print(f"[check] normalized, smaller ocean nuggets: loglik {r3['loglik']:.4f}, a {r3['a']:.5f}, "
              f"sigma2_o per region {[round(r3.get(f'sigma2_o_{g}'), 5) for g in range(8)]}", flush=True)
finally:
    srv.close()
