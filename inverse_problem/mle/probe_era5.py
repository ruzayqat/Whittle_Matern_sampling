#!/usr/bin/env python3
"""One-shot ERA5 mesh probe: write a single prm at the start parameters, run
the solver once, and report how many observation points locate in the mesh,
their land/water split, N, and the wall-clock time of one evaluation."""

import os
import time

import mle_synthetic as M

cfg = M.era5_config()
rep = cfg.replicates
loglik = os.path.join(M.WORK, "loglik_probe.txt")

s, kappa, mu, sigma_o, eta = M._unpack(M._pack(cfg, cfg.true_s, cfg.true_kappa),
                                       cfg)
prm = M.write_prm(
    cfg, tag="probe", s=cfg.true_s, kappa=cfg.true_kappa,
    replicates_file=rep, loglik_file=loglik,
    mu=M._start_mu(cfg), eta=cfg.eta0,
)
print(f"[probe] NP={M.NP} prm={prm}")
t0 = time.time()
out = M.run_solver(prm, os.path.join(M.WORK, "used_probe.prm"))
dt = time.time() - t0
print(f"[probe] one evaluation took {dt:.1f}s")

for key in ("observation points located", "land", "water", "N =", "n_o",
            "loglik_tlr", "TLR path", "Nf", "user_index"):
    for line in out.splitlines():
        if key in line:
            print("   ", line.strip()[:160])
            break

if os.path.exists(loglik):
    print("[probe] loglik file:")
    print(open(loglik).read())
else:
    print("[probe] NO loglik file; tail of solver output:")
    print(out[-3000:])
