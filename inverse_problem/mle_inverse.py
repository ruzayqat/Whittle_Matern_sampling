#!/usr/bin/env python3
"""
Maximum-likelihood estimation of a step-function variable smoothness
s(x) = (s_land, s_water) for the variable-order Whittle-Matern field, from
mean-zero Gaussian replicate observations (e.g. de-trended ERA5 t2m).

Model
-----
The field is mean-zero Gaussian with covariance R(theta) determined by the FE
discretisation of the variable-order operator A(theta).  Restricted to the
observation DoFs P, the covariance is

    Sigma(theta) = P A(theta)^{-1} M A(theta)^{-1} P^T ,

computed by the C++ binary `mpi_main_covariance`, which writes Sigma to a file.
theta = (s_land, s_water) enters through the per-region parsed functions
(user_index {1,3} -> s_land, {2,4} -> s_water).

Given K i.i.d. mean-zero replicates Y (K x N_obs), with an overall variance
scale sigma^2 profiled out in closed form, the profile log-likelihood is

    l(theta) = -K/2 [ log det Sigma_0 + N_obs (1 + log(2 pi)) + N_obs log sigmahat^2 ]
    Sigma_0  = Sigma(theta)/scale_ref     (unit-scaled covariance shape)
    sigmahat^2 = (1/(K N_obs)) sum_k y_k^T Sigma_0^{-1} y_k .

We maximise l over the 2-D theta by evaluating Sigma on a grid (each evaluation
is one solver run) and optionally refining with Nelder-Mead.  Solver outputs are
cached by theta so repeated points are free.

Usage
-----
    python3 mle_inverse.py \
        --solver ../solver/build/source/mpi_main_covariance \
        --mesh   ../solver/resources/gmsh/ma_domain.vtk \
        --obs-dofs obs_dof_indices.txt \
        --replicates obs_replicates.npy \
        --grid 0.45 0.95 11           # s in [0.45,0.95], 11x11 grid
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
  set Precondition type  = constant
  set Print iterations   = false
end

subsection Constant Order Parameters
  set Order = {s_mid}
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
  set Max order = {s_max}
  set Min order = {s_min}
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
  set Leaf size = 64
  set Admissiblility parameter = 1.
  set N interpolation points = 10
end

subsection Fast Multiple Method Settings
  set N interpolation points = 10
  set Number of bodies per each leaf = 64
  set Admissiblility parameter = 1.
end

subsection Covariance Settings
  set Observation dof file = {obs_dofs}
  set Covariance output file = {cov_out}
end
"""


def write_prm(path, s_land, s_water, mesh, obs_dofs, cov_out,
              kappa=1.0, refinements=1):
    s_min = min(s_land, s_water)
    s_max = max(s_land, s_water)
    s_mid = 0.5 * (s_land + s_water)
    with open(path, "w") as f:
        f.write(PRM_TEMPLATE.format(
            s_land=s_land, s_water=s_water, s_min=s_min, s_max=s_max,
            s_mid=s_mid, kappa=kappa, refinements=refinements,
            mesh=os.path.abspath(mesh),
            obs_dofs=os.path.abspath(obs_dofs),
            cov_out=os.path.abspath(cov_out)))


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

    def _key(self, s_land, s_water):
        return hashlib.md5(f"{s_land:.6f}_{s_water:.6f}".encode()).hexdigest()[:10]

    def covariance(self, s_land, s_water):
        key = self._key(s_land, s_water)
        if key in self.cache:
            return self.cache[key]
        prm = os.path.join(self.workdir, f"cov_{key}.prm")
        cov_out = os.path.join(self.workdir, f"cov_{key}.txt")
        write_prm(prm, s_land, s_water, self.mesh, self.obs_dofs, cov_out,
                  kappa=self.kappa, refinements=self.refinements)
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
# Gaussian profile log-likelihood (scale sigma^2 profiled out)
# ----------------------------------------------------------------------------
def profile_loglik(Sigma, Y, jitter=1e-10):
    """
    Sigma : (N,N) covariance shape, Y : (K,N) mean-zero replicates.
    Returns the profile log-likelihood with overall variance profiled out.
    """
    N = Sigma.shape[0]
    K = Y.shape[0]
    S = Sigma + jitter * np.trace(Sigma) / N * np.eye(N)
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        return -np.inf
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    # Solve L z = Y^T  ->  quad = sum ||z||^2 = sum_k y_k^T S^{-1} y_k
    Z = np.linalg.solve(L, Y.T)
    quad = np.sum(Z * Z)
    sigma2 = quad / (K * N)
    return -0.5 * K * (logdet + N * (1.0 + np.log(2.0 * np.pi) + np.log(sigma2)))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solver", required=True, help="mpi_main_covariance binary.")
    p.add_argument("--mesh", required=True, help="ma_domain.vtk mesh.")
    p.add_argument("--obs-dofs", required=True, help="obs_dof_indices.txt.")
    p.add_argument("--replicates", required=True, help="obs_replicates.npy (K x N).")
    p.add_argument("--grid", nargs=3, type=float, metavar=("LO", "HI", "N"),
                   default=[0.45, 0.95, 11],
                   help="Grid of s values: lo hi n (used for both s_land, s_water).")
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--refinements", type=int, default=1)
    p.add_argument("--mpirun", default=None,
                   help="Path to mpirun (omit to run the binary serially).")
    p.add_argument("--run-script", default=None,
                   help="Path to run_covariance.sh (sets MKL/MPI env); "
                        "preferred over --mpirun.")
    p.add_argument("--n-cores", type=int, default=8)
    p.add_argument("--workdir", default="mle_work")
    p.add_argument("--refine", action="store_true",
                   help="Nelder-Mead refinement from the best grid point.")
    args = p.parse_args()

    Y = np.load(args.replicates)
    if Y.ndim == 1:
        Y = Y[None, :]
    print(f"Replicates Y: {Y.shape[0]} x {Y.shape[1]}")

    oracle = CovarianceOracle(args.solver, args.mesh, args.obs_dofs,
                              args.workdir, n_cores=args.n_cores,
                              mpirun=args.mpirun, kappa=args.kappa,
                              refinements=args.refinements,
                              run_script=args.run_script)

    lo, hi, ng = args.grid[0], args.grid[1], int(args.grid[2])
    svals = np.linspace(lo, hi, ng)
    best = (-np.inf, None)
    ll_grid = np.full((ng, ng), -np.inf)
    print("Grid search over (s_land, s_water):")
    for i, sl in enumerate(svals):
        for j, sw in enumerate(svals):
            try:
                Sigma = oracle.covariance(sl, sw)
                ll = profile_loglik(Sigma, Y)
            except subprocess.CalledProcessError as e:
                print(f"  solver failed at ({sl:.3f},{sw:.3f}): {e}")
                continue
            ll_grid[i, j] = ll
            if ll > best[0]:
                best = (ll, (sl, sw))
            print(f"  s_land={sl:.3f} s_water={sw:.3f}  loglik={ll:.4f}")

    np.savetxt(os.path.join(args.workdir, "loglik_grid.txt"), ll_grid)
    print(f"\nBest grid point: s_land={best[1][0]:.4f}, "
          f"s_water={best[1][1]:.4f}  loglik={best[0]:.4f}")

    if args.refine and best[1] is not None:
        from scipy.optimize import minimize

        def negll(theta):
            sl, sw = float(theta[0]), float(theta[1])
            if not (lo <= sl <= hi and lo <= sw <= hi):
                return 1e12
            return -profile_loglik(oracle.covariance(sl, sw), Y)

        res = minimize(negll, np.array(best[1]), method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-3})
        print(f"Refined MLE: s_land={res.x[0]:.4f}, s_water={res.x[1]:.4f}  "
              f"loglik={-res.fun:.4f}")


if __name__ == "__main__":
    main()
