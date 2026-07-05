#!/usr/bin/env python3
"""
Generate synthetic mean-zero Gaussian replicates for validating the MLE
recovery of the step-function smoothness s(x) = (s_land, s_water).

Pipeline
--------
1. Read `dof_support_points.txt` (global_dof_index x y tag) produced by
   `mpi_main_covariance`.  Select n_obs observation DoFs, balanced between land
   (tag 1) and water (tag 2) and spatially thinned, and write
   `obs_dof_indices.txt` / `obs_coords.txt`.
2. Run the covariance binary at the *ground-truth* (s_land, s_water) to obtain
   Sigma_true at the observation DoFs.
3. Draw K i.i.d. replicates Y ~ N(0, sigma2_true * Sigma_true) and save them to
   `obs_replicates.npy` (K x n_obs).

The MLE driver `mle_inverse.py` should then recover the ground-truth values.
"""

import argparse
import os

import numpy as np

from mle_inverse import CovarianceOracle


def thin_subset(coords, tags, n_obs, seed=0, free_mask=None):
    """Pick n_obs DoFs balanced land/water with greedy spatial thinning.

    Only unconstrained DoFs (free_mask True) are eligible: a unit RHS at a
    constrained (hanging/boundary) DoF breaks the fractional CG solve.
    """
    rng = np.random.default_rng(seed)
    if free_mask is None:
        free_mask = np.ones(len(tags), dtype=bool)
    n_each = {1: n_obs // 2, 2: n_obs - n_obs // 2}
    chosen = []
    for tag, k in n_each.items():
        idx = np.where((tags == tag) & free_mask)[0]
        if len(idx) <= k:
            chosen.extend(idx.tolist())
            continue
        # greedy farthest-point sampling for spatial spread
        pts = coords[idx]
        start = rng.integers(len(idx))
        sel = [start]
        d = np.linalg.norm(pts - pts[start], axis=1)
        while len(sel) < k:
            nxt = int(np.argmax(d))
            sel.append(nxt)
            d = np.minimum(d, np.linalg.norm(pts - pts[nxt], axis=1))
        chosen.extend(idx[sel].tolist())
    return np.array(sorted(chosen))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solver", required=True)
    p.add_argument("--mesh", required=True)
    p.add_argument("--support-points", required=True,
                   help="dof_support_points.txt from mpi_main_covariance.")
    p.add_argument("--n-obs", type=int, default=16)
    p.add_argument("--replicates", type=int, default=200,
                   help="Number K of synthetic mean-zero realisations.")
    p.add_argument("--s-land", type=float, default=0.7)
    p.add_argument("--s-water", type=float, default=0.4)
    p.add_argument("--sigma2", type=float, default=1.0,
                   help="Overall variance scale of the synthetic field.")
    p.add_argument("--sigma-eps", type=float, default=0.0,
                   help="Std. dev. of i.i.d. measurement noise added to each "
                        "observation (Bolin's epsilon ~ N(0, sigma_eps^2 I)). "
                        "0 disables observation noise.")
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--refinements", type=int, default=0)
    p.add_argument("--mpirun", default=None)
    p.add_argument("--run-script", default=None,
                   help="Path to run_covariance.sh (sets MKL/MPI env).")
    p.add_argument("--n-cores", type=int, default=8)
    p.add_argument("--workdir", default="synth_work")
    p.add_argument("--outdir", default=".")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1. select observation DoFs ------------------------------------------------
    data = np.loadtxt(args.support_points)
    dof_idx = data[:, 0].astype(int)
    coords = data[:, 1:3]
    tags = data[:, 3].astype(int)
    # Column 4 (if present) flags constrained DoFs: 1 = constrained.
    if data.shape[1] >= 5:
        free_mask = data[:, 4].astype(int) == 0
    else:
        free_mask = np.ones(len(tags), dtype=bool)
    n_free = int(free_mask.sum())
    print(f"{len(tags)} interior DoFs, {n_free} unconstrained (eligible).")

    sel = thin_subset(coords, tags, args.n_obs, seed=args.seed,
                      free_mask=free_mask)
    obs_dofs = dof_idx[sel]
    obs_coords = coords[sel]
    obs_tags = tags[sel]

    obs_file = os.path.join(args.outdir, "obs_dof_indices.txt")
    np.savetxt(obs_file, obs_dofs, fmt="%d")
    np.savetxt(os.path.join(args.outdir, "obs_coords.txt"),
               np.column_stack([obs_dofs, obs_coords, obs_tags]),
               fmt="%.8g", header="dof x y tag(1=land,2=water)")
    n_land = int(np.sum(obs_tags == 1))
    n_water = int(np.sum(obs_tags == 2))
    print(f"Selected {len(obs_dofs)} observation DoFs "
          f"({n_land} land, {n_water} water) -> {obs_file}")

    # 2. ground-truth covariance ------------------------------------------------
    oracle = CovarianceOracle(args.solver, args.mesh, obs_file,
                              args.workdir, n_cores=args.n_cores,
                              mpirun=args.mpirun, kappa=args.kappa,
                              refinements=args.refinements,
                              run_script=args.run_script)
    print(f"Computing Sigma_true at s_land={args.s_land}, "
          f"s_water={args.s_water} ...")
    Sigma = oracle.covariance(args.s_land, args.s_water)
    Sigma = 0.5 * (Sigma + Sigma.T)
    print(f"Sigma_true shape {Sigma.shape}, "
          f"trace {np.trace(Sigma):.4g}, cond {np.linalg.cond(Sigma):.3g}")

    # 3. draw replicates --------------------------------------------------------
    rng = np.random.default_rng(args.seed + 1)
    jitter = 1e-10 * np.trace(Sigma) / Sigma.shape[0]
    L = np.linalg.cholesky(args.sigma2 * Sigma + jitter * np.eye(Sigma.shape[0]))
    Z = rng.standard_normal((args.replicates, Sigma.shape[0]))
    Y = Z @ L.T
    if args.sigma_eps > 0.0:
        # i.i.d. measurement noise epsilon ~ N(0, sigma_eps^2 I) (Bolin model).
        Y += args.sigma_eps * rng.standard_normal(Y.shape)
    Y -= Y.mean(axis=0, keepdims=True)   # enforce empirical mean-zero per DoF

    out = os.path.join(args.outdir, "obs_replicates.npy")
    np.save(out, Y)
    print(f"Saved {Y.shape[0]} x {Y.shape[1]} replicates -> {out}")
    print(f"Ground truth: s_land={args.s_land}, s_water={args.s_water}, "
          f"sigma2={args.sigma2}, sigma_eps={args.sigma_eps}")


if __name__ == "__main__":
    main()
