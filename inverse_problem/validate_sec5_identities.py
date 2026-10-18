"""Validate the Section 5 likelihood identities on synthetic small matrices.

Checks, for the observation model  y = D H_o u + eps,  eps ~ N(0, sigma_o^2 I),
with prior  u ~ N(0, A^{-1} M A^{-1})  (A SPD, M lumped-mass diagonal):

  marginal covariance   C = H~ A^{-1} M A^{-1} H~^T + sigma_o^2 I,  H~ = D H_o
  prior precision        Q      = A M^{-1} A
  posterior precision    Q_post = Q + sigma_o^{-2} P,   P = H~^T H~

  (detid)   log det C = n_o log sigma_o^2 + log det Q_post - log det Q
  (woodbury) y^T C^{-1} y = sigma_o^{-2} y^T (y - H~ m_hat),
             m_hat = sigma_o^{-2} Q_post^{-1} H~^T y
  (logdetQ) log det Q = 2 log det A - sum_i log m_i

No solver needed: this de-risks the algebra I will implement in C++.
"""
import numpy as np

rng = np.random.default_rng(0)


def build_case(N, n_o, sigma_o):
    # SPD A
    R = rng.standard_normal((N, N))
    A = R @ R.T + N * np.eye(N)
    # lumped (diagonal) mass, strictly positive
    m = rng.uniform(0.5, 2.0, size=N)
    M = np.diag(m)
    Minv = np.diag(1.0 / m)
    # observation selection H_o: n_o distinct rows of the identity
    obs = rng.choice(N, size=n_o, replace=False)
    H_o = np.zeros((n_o, N))
    H_o[np.arange(n_o), obs] = 1.0
    # D = diag(mu^{-1}), mu positive
    mu = rng.uniform(0.5, 1.5, size=n_o)
    D = np.diag(1.0 / mu)
    Ht = D @ H_o  # H~ = D H_o  (n_o x N)
    y = rng.standard_normal(n_o)
    return A, M, Minv, m, Ht, y, obs


def check(N, n_o, sigma_o):
    A, M, Minv, m, Ht, y, obs = build_case(N, n_o, sigma_o)
    s2 = sigma_o**2
    Ainv = np.linalg.inv(A)

    # ----- direct (reference) -----
    C = Ht @ Ainv @ M @ Ainv @ Ht.T + s2 * np.eye(n_o)
    logdetC_direct = np.linalg.slogdet(C)[1]
    quad_direct = y @ np.linalg.solve(C, y)

    # ----- identity route -----
    Q = A @ Minv @ A
    P = Ht.T @ Ht
    Qpost = Q + P / s2
    logdetC_id = n_o * np.log(s2) + np.linalg.slogdet(Qpost)[1] - np.linalg.slogdet(Q)[1]

    m_hat = np.linalg.solve(Qpost, Ht.T @ y) / s2
    quad_wb = (y @ (y - Ht @ m_hat)) / s2

    # logdet Q via lumped-mass identity
    logdetQ_id = 2 * np.linalg.slogdet(A)[1] - np.sum(np.log(m))
    logdetQ_direct = np.linalg.slogdet(Q)[1]

    e_det = abs(logdetC_direct - logdetC_id)
    e_wb = abs(quad_direct - quad_wb)
    e_q = abs(logdetQ_direct - logdetQ_id)
    print(f"N={N:4d} n_o={n_o:3d} sigma_o={sigma_o:.1e} | "
          f"logdetC err={e_det:.2e} | woodbury err={e_wb:.2e} | logdetQ err={e_q:.2e}")
    tol = 1e-6 * (1 + abs(logdetC_direct) + abs(quad_direct))
    assert e_det < tol, f"detid FAIL {e_det}"
    assert e_wb < tol, f"woodbury FAIL {e_wb}"
    assert e_q < tol, f"logdetQ FAIL {e_q}"


if __name__ == "__main__":
    for N, n_o, s in [(40, 10, 1e-1), (80, 25, 1e-2), (120, 60, 1e-3),
                      (150, 100, 3e-2), (60, 60, 1e-4)]:
        check(N, n_o, s)
    print("ALL SECTION 5 IDENTITIES VERIFIED")
