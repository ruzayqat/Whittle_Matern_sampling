#!/usr/bin/env python3
"""July anomalies with the per-location mean profiled out (Helmert contrasts).

The n_r July means y_1..y_n at each location are modelled as y_k = m + e_k with
an unknown per-location mean m and e_k iid N(0, C).  The orthonormal Helmert
contrasts

    z_j = sqrt(j / (j + 1)) * (mean(y_1, ..., y_j) - y_{j+1}),   j = 1, ..., n - 1,

are exactly iid N(0, C) and free of m, so the likelihood of the n - 1 contrast
replicates is the restricted (REML) likelihood of C with the per-location
July climatology removed.  Writes obs_replicates_helmert.txt (n_o x (n_r - 1))
and per-region statistics (anomaly SD) for starting values of the scales.
"""
import argparse
import json
import os

import numpy as np
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))


def trend_contrasts(n):
    """Orthonormal basis K (n x (n-2)) of the orthogonal complement of span{1, t}.

    For y_k = m + b t_k + e_k with a per-location mean m, a per-location
    linear trend b and iid e_k ~ N(0, C), the columns of Y K are iid N(0, C)
    and free of (m, b): their likelihood is the REML likelihood with the
    per-location linear trend removed.  Any such basis gives the same
    likelihood, since only Y K K^T Y^T = Y (I - P) Y^T enters.
    """
    t = np.arange(n) - (n - 1) / 2.0
    X = np.column_stack([np.ones(n), t])
    Q, _ = np.linalg.qr(X, mode="complete")
    return Q[:, 2:]


def helmert(Y):
    n = Y.shape[1]
    Z = np.empty((Y.shape[0], n - 1))
    csum = np.cumsum(Y, axis=1)
    for j in range(1, n):
        Z[:, j - 1] = np.sqrt(j / (j + 1.0)) * (csum[:, j - 1] / j - Y[:, j])
    return Z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(DATA, "era5_B"))
    p.add_argument("--labels", default=os.path.join(DATA, "era5_B/regions/regions_cluster.npz"))
    p.add_argument("--key", default="reg_4x4")
    p.add_argument("--names", nargs="*", default=None)
    p.add_argument("--ref", type=int, default=6, help="0-based reference region for the scale ratios")
    p.add_argument("--meta_out", default="obs_helmert_meta.json")
    p.add_argument("--skip_data", action="store_true", help="do not rewrite obs_replicates_helmert.txt")
    p.add_argument("--trend", action="store_true",
                   help="remove a per-location linear trend too: contrasts orthogonal to {1, t} "
                        "(obs_replicates_detrend.txt, n_r = n - 2)")
    args = p.parse_args()
    Y = np.loadtxt(os.path.join(args.data, "obs_replicates.txt"))
    ll = np.loadtxt(os.path.join(args.data, "obs_lonlat.txt"))
    n = Y.shape[1]
    if args.trend:
        K = trend_contrasts(n)
        t = np.arange(n) - (n - 1) / 2.0
        assert np.allclose(K.T @ K, np.eye(n - 2)) and np.allclose(K.T @ np.ones(n), 0) and np.allclose(K.T @ t, 0)
        Z = Y @ K
        out = "obs_replicates_detrend.txt"
        slope = (Y - Y.mean(axis=1, keepdims=True)) @ t / (t @ t)  # per-location trend (K per year)
        print(f"per-location July trend (C/decade): mean {10 * slope.mean():.3f}, "
              f"quantiles 5/50/95% {np.round(10 * np.percentile(slope, [5, 50, 95]), 3)}")
    else:
        Z = helmert(Y)
        # check: contrasts are orthonormal and remove the mean exactly
        H = helmert(np.eye(n))
        assert np.allclose(H.T @ H, np.eye(n - 1)) and np.allclose(H.sum(axis=0), 0)
        out = "obs_replicates_helmert.txt"
    if not args.skip_data:
        np.savetxt(os.path.join(args.data, out), Z, fmt="%.8e")
        print("wrote", os.path.join(args.data, out), Z.shape)
    lab = np.load(args.labels)
    glon, glat, reg = lab["lon"], lab["lat"], lab[args.key]
    jj = np.rint((ll[:, 0] - glon[0]) / (glon[1] - glon[0])).astype(int)
    ii = np.rint((ll[:, 1] - glat[0]) / (glat[1] - glat[0])).astype(int)
    r_o = reg[ii, jj]
    R = int(r_o.max()) + 1
    names = args.names or [f"region{r + 1}" for r in range(R)]
    sd = np.array([np.sqrt(np.mean(Z[r_o == r] ** 2)) for r in range(R)])
    rho = sd[args.ref] / sd  # rho_r = mu_r / mu_ref with mu ~ 1 / sd
    src = ("contrasts orthogonal to a per-location mean and linear trend" if args.trend else "Helmert contrasts") + \
        " of obs_replicates.txt"
    meta = dict(n_o=int(Z.shape[0]), n_r=int(Z.shape[1]), source=src,
                regions={names[r]: dict(user_index=r + 1, n_obs=int((r_o == r).sum()), anomaly_sd=float(sd[r]),
                                        rho_start=float(rho[r])) for r in range(R)},
                ref=names[args.ref])
    with open(os.path.join(args.data, args.meta_out), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
