# Monte Carlo Estimation of Covariance Self-Convergence Error

## Problem

We need to compute the self-convergence error of the covariance matrix $C = A^{-1} M A^{-1}$ between two consecutive mesh refinement levels:

$$e_{\mathcal{I}} = \| \Pi_{\mathcal{I}} M_f (C_f - P C_c P^T) \|_F$$

where:

| Symbol | Meaning |
|--------|---------|
| $A_f, A_c$ | Stiffness matrices on fine/coarse grids (dim $n_f \times n_f$, $n_c \times n_c$) |
| $M_f, M_c$ | Mass matrices (sparse, SPD) |
| $C_f = A_f^{-1} M_f A_f^{-1}$ | Fine-grid covariance |
| $C_c = A_c^{-1} M_c A_c^{-1}$ | Coarse-grid covariance |
| $P \in \mathbb{R}^{n_f \times n_c}$ | Prolongation (mesh embedding) |
| $\Pi_{\mathcal{I}}$ | Diagonal indicator: $1$ on DOF subset $\mathcal{I}$, $0$ elsewhere |
| $\|\cdot\|_F$ | Frobenius norm |

**Four subsets** are used:
- $\mathcal{I}_{\text{global}}$: all interior DOFs ($M_{ii} > 0$)
- $\mathcal{I}_{\text{left}}$: DOFs with $x \le 0$ (region $s = 0.55$)
- $\mathcal{I}_{\text{right}}$: DOFs with $x > 0$ (region $s = 0.9$)
- $\mathcal{I}_{\text{box}}$: DOFs with $|x|, |y| \le 0.5$

## Why the current approach (dense) is expensive

The existing test in `mpi_spde_square_test.cc`:

1. Extracts $A$ column-by-column to a dense matrix on rank 0 — $O(n^2)$ memory
2. Computes $A^{-1}$ via LAPACK `dgetrf` + `dgetri` — $O(n^3)$ flops
3. Forms $C = A^{-1} M A^{-1}$ via dense matrix-matrix multiplies — $O(n^3)$
4. Computes $\Delta = C_f - P C_c P^T$, then $\|M_f \Delta\|_F$

| Level | $n$ (dofs) | Dense storage | LU cost |
|-------|------------|--------------|---------|
| 2 | ~2K | 32 MB | $\ll 1$s |
| 3 | ~8K | 512 MB | ~0.3s |
| 4 | ~33K | 8.7 GB | ~30s |
| 5 | ~130K | infeasible | — |

Level 4+ is impractical. We need a **matrix-free** method.

## Key insight: the error is a trace

The squared Frobenius norm of any matrix $X$ can be written as a trace:

$$\|X\|_F^2 = \sum_{i,j} X_{ij}^2 = \operatorname{tr}(X^T X)$$

For our error with $X = \Pi_{\mathcal{I}} M_f \Delta$:

$$e_{\mathcal{I}}^2 = \operatorname{tr}\big(\Delta^T M_f \Pi_{\mathcal{I}} M_f \Delta\big)$$

where $\Delta = C_f - P C_c P^T$, and we used $\Pi_{\mathcal{I}}^2 = \Pi_{\mathcal{I}}$.

Define $H = \Delta^T M_f \Pi_{\mathcal{I}} M_f \Delta \in \mathbb{R}^{n_f \times n_f}$. Then:

$$e_{\mathcal{I}} = \sqrt{\operatorname{tr}(H)}$$

### Relationship to the $L^2 \times L^2$ norm

For a covariance kernel $k(x,y)$, the $L^2 \times L^2$ (Hilbert–Schmidt) norm is:

$$\|k\|_{L^2\times L^2}^2 = \int_\Omega \!\!\int_\Omega |k(x,y)|^2 \,dx\,dy$$

In the FE basis where the error kernel is $\Delta_h(x,y) = \sum_{i,j} \Delta_{ij}\,\phi_i(x)\phi_j(y)$:

$$\|\Delta_h\|_{L^2\times L^2}^2
= \sum_{i,j,k,l} \Delta_{ij} \Delta_{kl} M_{ik} M_{jl}
= \operatorname{tr}(\Delta^T M_f \Delta M_f)
= \|M_f^{1/2} \Delta M_f^{1/2}\|_F^2$$

The test metric (from `mpi_spde_square_test.cc:1660-1670`) computes:

$$e_{\mathcal{I}}^2 = \|M_f \Delta\|_F^2 = \operatorname{tr}(\Delta^T M_f^2 \Delta)$$

These differ in the placement of the mass matrix:

| | Expression | Matrix form |
|---|---|---|
| Test metric | $\|M_f \Delta\|_F^2$ | $\operatorname{tr}(\Delta^T M_f^2 \Delta)$ |
| $L^2 \!\times\! L^2$ | $\|\Delta_h\|_{L^2\times L^2}^2$ | $\operatorname{tr}(\Delta^T M_f \Delta M_f)$ |

**Convergence rates are unaffected.** For quasi-uniform meshes, $M_f \approx h_f^d I$ (lumped mass), so both scale as $h_f^d \|\Delta\|_F$, and the rate $r = -\log_2(e_{l+1}/e_l)$ cancels the $h_f^d$ prefactor since $h_{l+1}/h_l = 1/2$.

For graded meshes, $M_f$ is not a scalar multiple of the identity, so the absolute error values differ between the two norms. However, both are valid weighted Frobenius norms — they just weight DOFs differently. The test's $M_f$-weighted norm emphasizes regions with larger mass matrix entries (larger elements), which is a physically reasonable choice. The Monte Carlo estimator can target either norm by adjusting the weight matrix applied to $\Delta z_k$.

## Hutchinson trace estimator

For **any** square matrix $H$, the trace can be estimated without forming $H$:

$$\operatorname{tr}(H) \approx \frac{1}{N} \sum_{k=1}^{N} z_k^T H z_k$$

where $z_k \in \mathbb{R}^{n_f}$ are random vectors with $\mathbb{E}[z_k z_k^T] = I$.

**Standard choice**: Rademacher vectors — each entry $z_k(i) \sim \pm 1$ with equal probability.

**Why it works**:
$$\mathbb{E}[z^T H z] = \mathbb{E}\!\left[\sum_{i,j} H_{ij} z_i z_j\right] = \sum_i H_{ii} \underbrace{\mathbb{E}[z_i^2]}_{=1} + \sum_{i \neq j} H_{ij} \underbrace{\mathbb{E}[z_i]}_{=0}\underbrace{\mathbb{E}[z_j]}_{=0} = \operatorname{tr}(H)$$

**Error**: $O(1/\sqrt{N})$ by the Central Limit Theorem. $N = 100$ gives ~10% relative error.

## Monte Carlo algorithm

### Estimator

Plug $H = \Delta^T M_f \Pi_{\mathcal{I}} M_f \Delta$ into one Hutchinson term:

$$z_k^T H z_k = (\Pi_{\mathcal{I}} M_f \Delta z_k)^T (\Pi_{\mathcal{I}} M_f \Delta z_k) = \|\Pi_{\mathcal{I}} M_f \Delta z_k\|^2$$

Therefore:

$$\boxed{e_{\mathcal{I}} \approx \sqrt{\frac{1}{N} \sum_{k=1}^{N} \|\Pi_{\mathcal{I}} \, y_k\|^2}, \qquad y_k = M_f \Delta z_k}$$

### Per-sample computation ($y_k = M_f \Delta z_k$)

Given a Rademacher vector $z \in \mathbb{R}^{n_f}$:

**Step 1 — Apply $C_f$ to $z$** (2 CG solves):
$$\begin{aligned}
\text{Solve } A_f w &= z &&\text{(CG + multigrid)} \\
v &= M_f w &&\text{(sparse mat-vec)} \\
\text{Solve } A_f u_f &= v &&\text{(CG + multigrid)} \\
\Rightarrow u_f &= C_f z
\end{aligned}$$

**Step 2 — Apply $C_c$ to $P^T z$** (restrict + 2 CG solves):
$$\begin{aligned}
z_c &= P^T z &&\text{(restrict\_and\_add)} \\
\text{Solve } A_c w_c &= z_c &&\text{(CG + multigrid)} \\
v_c &= M_c w_c &&\text{(sparse mat-vec)} \\
\text{Solve } A_c u_c &= v_c &&\text{(CG + multigrid)} \\
\Rightarrow u_c &= C_c P^T z
\end{aligned}$$

**Step 3 — Form the residual vector**:
$$y = M_f u_f - M_f (P u_c)$$

Note: $P u_c$ is computed via `prolongate`, and $M_f \cdot (\cdot)$ via sparse mat-vec.

**Step 4 — Accumulate**:
$$\begin{aligned}
e_{\text{global}}^2 &\;\;+\!=\; \|y\|^2 \\
e_{\text{left}}^2 &\;\;+\!=\; \sum_{i: x_i \le 0} y_i^2 \\
e_{\text{right}}^2 &\;\;+\!=\; \sum_{i: x_i > 0} y_i^2 \\
e_{\text{box}}^2 &\;\;+\!=\; \sum_{i: |x_i|,|y_i| \le 0.5} y_i^2
\end{aligned}$$

After $N$ samples, normalize: $e_{\mathcal{I}} \leftarrow \sqrt{e_{\mathcal{I}}^2 / N}$.

### Why $A$ must be symmetric

The operator $A$ comes from a symmetric bilinear form. The discrete matrix satisfies $A^T = A$. Verified in `mpi_variable_order.h:305`: `Tvmult` simply calls `vmult`.

### Cost per sample

| Operation | Count | Cost each |
|-----------|-------|-----------|
| Fine CG solve ($A_f x = b$) | 2 | $O(n_f \log n_f)$ with multigrid |
| Coarse CG solve ($A_c x = b$) | 2 | $O(n_c \log n_c)$ |
| Sparse mat-vec ($M_f v$) | 2 | $O(n_f)$ |
| Sparse mat-vec ($M_c v$) | 1 | $O(n_c)$ |
| Prolongation ($P u_c$) | 1 | $O(n_f)$ |
| Restriction ($P^T z$) | 1 | $O(n_f)$ |

### Total cost comparison

| | Dense (old) | Monte Carlo ($N=100$) |
|---|---|---|
| **Level 3** ($n=8001$) | LU: $O(n^3) \sim 10^{12}$ flops | $200$ CG solves: $O(N n \log n) \sim 10^9$ flops |
| **Level 4** ($n=33$K) | Infeasible ($\sim$9 GB + $10^{14}$ flops) | $200$ CG solves: $O(N n \log n) \sim 5\times 10^9$ flops |
| **Level 5** ($n=130$K) | Impossible | Feasible (~few hours) |
| **Memory** | $O(n^2)$ dense matrices | $O(n)$ vectors only |

## Variance and accuracy

For Rademacher vectors: $\operatorname{Var}(z^T H z) = 2\sum_{i \neq j} H_{ij}^2$, so the relative error is approximately $1/\sqrt{N}$. With $N = 100$, expect ~10% relative error on each $e_{\mathcal{I}}$. This is sufficient for convergence rate estimation (the rate $r = -\log_2(e_{l+1}/e_l)$ averages over level pairs).

## Algorithm summary

```
Input:  fine/coarse operators, transfers, N samples
Output: e_global, e_left, e_right, e_box

for k = 1 to N:
    z = Rademacher(n_fine)

    # Apply C_f to z
    w   = CG_solve(A_f, z)
    v   = M_f * w
    u_f = CG_solve(A_f, v)          # u_f = C_f z

    # Apply C_c to P^T z
    z_c = restrict(P^T, z)
    w_c = CG_solve(A_c, z_c)
    v_c = M_c * w_c
    u_c = CG_solve(A_c, v_c)        # u_c = C_c P^T z

    # Residual
    y = M_f * u_f - M_f * prolongate(P, u_c)

    # Accumulate
    e_global += ||y||^2
    e_left   += sum_{x_i <= 0} y_i^2
    e_right  += sum_{x_i > 0} y_i^2
    e_box    += sum_{|x_i|,|y_i| <= 0.5} y_i^2

e_global = sqrt(e_global / N)
e_left   = sqrt(e_left / N)
e_right  = sqrt(e_right / N)
e_box    = sqrt(e_box / N)
```
