---
title: "Analysis of Lemma 4.8 and Proposition 4.9"
subtitle: "Sampling Multi-Dimensional Gaussian Fields with Spatially Varying Smoothness"
author: "Review notes"
date: "June 2026"
geometry: margin=1in
fontsize: 11pt
---

# Analysis of Lemma 4.8 and Proposition 4.9

## 1. What are $A$ and $A_h$?

The bilinear form
$$A^{s(\cdot)}(u,v) = \iint_{G\times G} (u(x)-u(y))(v(x)-v(y))\gamma(x,y)\,dx\,dy + \int_D \kappa^{2s(x)}uv\,dx$$
where $\gamma(x,y) \sim |x-y|^{-(d+2\beta(x,y))}$ (with $\beta(x,y) = (s(x)+s(y))/2$), defines via Kato--Friedrichs a positive self-adjoint operator $A$ on $L^2(G)$ satisfying
$$A^{s(\cdot)}(u,v) = \langle A^{1/2}u, A^{1/2}v\rangle_{L^2(G)}.$$

This $A$ **is** the variable-order fractional operator $\tilde{A}^{s(\cdot)}$ from equation (2). Its form domain is $V_{\kappa,s} \simeq H^s(G)$.

The discrete operator $A_h: V_h \to V_h$ is defined by
$$\langle A_h u_h, v_h \rangle_{L^2(G)} = A^{s(\cdot)}(u_h, v_h),$$
i.e., the Galerkin projection of $A$ onto the FE space $V_h$.

**Key point:** $A$ and $A_h$ are already fractional-order operators. $A^{-2}$ is the covariance operator. $A^{-1}$ already performs one full smoothing step. The Balakrishnan representation $A^{-\tau} = \frac{\sin(\pi\tau)}{\pi}\int_0^\infty t^{-\tau}(tI+A)^{-1}dt$ applies to this $A$ --- it represents an *additional* fractional power.

---

## 2. Lemma 4.8: What the proof claims vs. what it actually computes

### 2.1 Statement

For the shifted resolvent $u^t = (tI+A)^{-1}g$ and its FEM approximation $u_h^t = (tI+A_h)^{-1}\Pi_h g$, the error $e^t = u^t - u_h^t$ satisfies
$$\|e^t\|_{L^2(G)} \leq C h^{\min(\tilde{r}(s,\vartheta)-\varepsilon', p+1)} (t+\lambda_1)^{-1} \|g\|_{H^\vartheta(G)},$$
where $\tilde{r}(s,\vartheta) = r^*(s,\vartheta) + r_g - 2s$, with $r^* = \min(2s+\vartheta, s+1/2)$ and $r_g = \min(2s, s+1/2)$.

### 2.2 The shifted form: coercivity and continuity

The shifted bilinear form is $A_t(u,v) = t\langle u,v\rangle_{L^2} + A^{s(\cdot)}(u,v)$.

**Coercivity** (w.r.t. $\|\cdot\|_{V_{\kappa,s}}$):
$$A_t(v,v) = t\|v\|_{L^2}^2 + \|v\|_{V_{\kappa,s}}^2 \geq \|v\|_{V_{\kappa,s}}^2. \tag{22}$$
Coercivity constant: $\alpha = 1$. $\checkmark$

**Continuity** (w.r.t. $\|\cdot\|_{V_{\kappa,s}}$):
\begin{align*}
|A_t(u,v)| &\leq t\|u\|_{L^2}\|v\|_{L^2} + \|u\|_{V_{\kappa,s}}\|v\|_{V_{\kappa,s}} \\
&\leq t\lambda_1^{-1}\|u\|_{V_{\kappa,s}}\|v\|_{V_{\kappa,s}} + \|u\|_{V_{\kappa,s}}\|v\|_{V_{\kappa,s}} \\
&= (t\lambda_1^{-1} + 1)\|u\|_{V_{\kappa,s}}\|v\|_{V_{\kappa,s}}. \tag{23}
\end{align*}
where we used $\|u\|_{L^2} \leq \lambda_1^{-1/2}\|u\|_{V_{\kappa,s}}$. Continuity constant: $M_t = t\lambda_1^{-1} + 1$.

**Key observation:** For large $t$, $M_t \sim t\lambda_1^{-1}$, which **grows without bound**.

### 2.3 Cea's lemma (energy norm)

Cea gives $\|e^t\|_{V_{\kappa,s}} \leq \frac{M_t}{\alpha} \inf_{v_h\in V_h} \|u^t - v_h\|_{V_{\kappa,s}}$. Using the Scott--Zhang interpolant $I_h$ and the approximation estimate $\|v - I_h v\|_{H^s} \leq C h^{r^*-s}\|v\|_{H^{r^*}}$ (valid for $s \leq r^* \leq p+1$):

$$\|e^t\|_{V_{\kappa,s}} \leq (t\lambda_1^{-1} + 1) \cdot C h^{r^*-s} \cdot \|u^t\|_{H^{r^*}}. \tag{eq. from lines 857-858}$$

### 2.4 The regularity norm: **HERE IS THE ERROR** (line 864)

The paper states:
$$\|u^t\|_{H^{r^*}} = \|(tI+A)^{-1}g\|_{H^{r^*}} \leq C(t+\lambda_1)^{-1}\|g\|_{H^\vartheta}. \tag{line 864}$$

Let us verify this claim spectrally. Take $\vartheta = 0$, $s \leq 1/2$, so $r^* = 2s$, and consider the $\dot{H}_A^2$ norm (equivalent to $H^{2s}$ by Proposition 4.7):
\begin{align*}
\|u^t\|_{\dot{H}_A^2}^2 &= \sum_{j\geq 1} \lambda_j^2 (t+\lambda_j)^{-2} |\langle g, \phi_j\rangle|^2.
\end{align*}

Define $f(\lambda) = \lambda^2(t+\lambda)^{-2}$. Its derivative is
$$f'(\lambda) = 2\lambda(t+\lambda)^{-2} - 2\lambda^2(t+\lambda)^{-3} = \frac{2\lambda t}{(t+\lambda)^3} \geq 0.$$

So $f(\lambda)$ is **increasing** on $[0,\infty)$ with $\lim_{\lambda\to\infty} f(\lambda) = 1$. Hence $f(\lambda_j) \leq 1$ for all $j$, giving:

$$\boxed{\|u^t\|_{\dot{H}_A^2} \leq \|g\|_{L^2}.}$$

**No $t$-decay whatsoever.** The paper's claim of $(t+\lambda_1)^{-1}$ decay is wrong by a factor that grows unboundedly in $t$.

For $\vartheta > 0$, the same argument with $\lambda_j^{2s+\vartheta}$ in the numerator gives an even weaker situation: $\|u^t\|_{H^{2s+\vartheta}}$ may not be controlled by $\|g\|_{H^\vartheta}$ at all, since the spectral factor $\lambda_j^{2s+\vartheta}(t+\lambda_j)^{-2}$ grows like $\lambda_j^{2s+\vartheta-2}$ for large $\lambda_j$, which may be unbounded when $2s+\vartheta > 2$.

### 2.5 Consequence for the energy error

Substituting the correct bound $\|u^t\|_{H^{r^*}} \leq C\|g\|_{L^2}$ into the Cea estimate:

$$\boxed{\|e^t\|_{V_{\kappa,s}} \leq C h^{r^*-s} \cdot (t\lambda_1^{-1} + 1) \cdot \|g\|_{L^2}.}$$

As $t \to \infty$: this **grows** like $t$. (The paper claims it decays like $(t+\lambda_1)^{-1}$.)

### 2.6 Aubin--Nitsche ($L^2$ error)

Let $w^t = (tI+A)^{-1}\psi$ be the adjoint solution for $\psi \in L^2(G)$. By Galerkin orthogonality:
\begin{align*}
\langle e^t, \psi\rangle &= A_t(e^t, w^t) = A_t(e^t, w^t - v_h) \quad \forall v_h \in V_h \\
&\leq M_t \|e^t\|_{V_{\kappa,s}} \|w^t - I_h w^t\|_{V_{\kappa,s}}.
\end{align*}

The adjoint solution satisfies $\|w^t\|_{H^{r_g}} \leq C\|\psi\|_{L^2}$ (same issue: no $t$-decay for the $H^{r_g}$ norm; only the $L^2$ norm decays). Thus:
$$\|w^t - I_h w^t\|_{H^s} \leq C h^{r_g-s} \|\psi\|_{L^2}.$$

Taking the supremum over $\|\psi\|_{L^2} = 1$ and combining with the energy error:
\begin{align*}
\|e^t\|_{L^2} &= \sup_{\|\psi\|=1} |\langle e^t,\psi\rangle| \\
&\leq M_t \|e^t\|_{V_{\kappa,s}} \cdot C h^{r_g-s} \\
&\leq C h^{r^*+r_g-2s} \cdot (t\lambda_1^{-1} + 1)^2 \cdot \|g\|_{L^2}.
\end{align*}

$$\boxed{\|e^t\|_{L^2} \leq C h^{\tilde{r}} \cdot (t\lambda_1^{-1} + 1)^2 \cdot \|g\|_{L^2}.}$$

As $t \to \infty$: this **grows** like $t^2$, not decays like $(t+\lambda_1)^{-1}$.

### 2.7 Summary of the gap

| Quantity | Paper claims | Proof actually gives | Error factor |
|----------|-------------|---------------------|--------------|
| $\|u^t\|_{H^{r^*}}$ | $\leq C(t+\lambda_1)^{-1}\|g\|$ | $\leq C\|g\|$ | $O(t)$ |
| $\|e^t\|_{V_{\kappa,s}}$ | $\leq C h^{r^*-s}(t+\lambda_1)^{-1}\|g\|$ | $\leq C h^{r^*-s}(t\lambda_1^{-1}+1)\|g\|$ | $O(t^2)$ |
| $\|e^t\|_{L^2}$ | $\leq C h^{\tilde{r}}(t+\lambda_1)^{-1}\|g\|$ | $\leq C h^{\tilde{r}}(t\lambda_1^{-1}+1)^2\|g\|$ | $O(t^3)$ |

---

## 3. Proposition 4.9: The divergence

### 3.1 Statement

For $\tau \in (0,1)$, $\vartheta \geq 0$, and $\varepsilon > 0$:
$$\|A^{-\tau} - A_h^{-\tau}\Pi_h\|_{L(H^\vartheta(G), L^2(G))} \leq C h^{\min(\tilde{r}(s,\vartheta)-\varepsilon, p+1)}.$$
The rate is claimed to be $\tau$-independent.

### 3.2 The proof structure

Using the Balakrishnan representation (5):
$$A^{-\tau}g - A_h^{-\tau}\Pi_h g = \frac{\sin(\pi\tau)}{\pi} \int_0^\infty t^{-\tau}\Big[(tI+A)^{-1}g - (tI+A_h)^{-1}\Pi_h g\Big] dt.$$

The proof inserts Lemma 4.8 pointwise in $t$, pulls out the $h$-factor, and integrates:
$$\int_0^\infty \frac{t^{-\tau}}{t+\lambda_1} dt = \lambda_1^{-\tau}\frac{\pi}{\sin(\pi\tau)}.$$

### 3.3 Why it diverges with the actual proof

Substituting what the proof of Lemma 4.8 **actually yields** ($\|e^t\|_{L^2} \leq C h^{\tilde{r}} (t\lambda_1^{-1}+1)^2 \|g\|$):

\begin{align*}
\|A^{-\tau}g - A_h^{-\tau}\Pi_h g\|_{L^2}
&\leq \frac{\sin(\pi\tau)}{\pi} \int_0^\infty t^{-\tau} \|e^t\|_{L^2} dt \\[4pt]
&\leq C h^{\tilde{r}} \|g\| \cdot \frac{\sin(\pi\tau)}{\pi} \int_0^\infty t^{-\tau} (t\lambda_1^{-1} + 1)^2 dt.
\end{align*}

For large $t$, the integrand behaves as:
$$t^{-\tau} (t\lambda_1^{-1} + 1)^2 = \lambda_1^{-2} t^{2-\tau} + 2\lambda_1^{-1} t^{1-\tau} + t^{-\tau}.$$

The dominant term is $t^{2-\tau}$. The convergence condition:
$$\int^\infty t^{2-\tau} dt < \infty \iff 2-\tau < -1 \iff \tau > 3.$$

But $\tau \in (0,1)$. **The integral diverges for every $\tau \in (0,1)$.**

### 3.4 Visual comparison

```
As t -> infinity:
                      Paper's claim       Actual from proof
                      --------------       -----------------
||u^t||_{H^{r^*}}       ~ 1/t               ~ 1
||e^t||_{V_{k,s}}       ~ 1/t               ~ t
||e^t||_{L^2}           ~ 1/t               ~ t^2

Integral of t^{-tau}||e^t|| dt:  converges for all tau in (0,1)   diverges for all tau in (0,1)
```

---

## 4. Second issue: $\tau$-independence is wrong

Even if the $t$-dependence were fixed to give a convergent integral, Proposition 4.9 claims the $L^2$ convergence rate is **independent of** $\tau$. This contradicts known results for fractional operator approximation.

### 4.1 Spectral evidence

Consider the truncation error (ignoring eigenfunction approximation):
\begin{align*}
\Big\|\sum_{j > n_h} \lambda_j^{-\tau} \langle g,\phi_j\rangle \phi_j\Big\|_{L^2}^2
&= \sum_{j > n_h} \lambda_j^{-2\tau} |\langle g,\phi_j\rangle|^2 \\
&\leq \lambda_{n_h}^{-2\tau} \sum_{j > n_h} |\langle g,\phi_j\rangle|^2 \\
&\leq C h^{4\tau s} \|g\|_{L^2}^2,
\end{align*}
where we used $\lambda_{n_h} \sim n_h^{2s/d} \sim h^{-2s}$ by Weyl's law (4), so $\lambda_{n_h}^{-2\tau} \sim h^{4\tau s}$.

**This gives rate $h^{2\tau s}$, which explicitly depends on $\tau$.**

### 4.2 Comparison with Bonito--Lei--Pasciak (2019)

For the constant-order fractional Laplacian $(-\Delta)^s$ on a bounded domain, the FEM approximation of $u = (-\Delta)^{-s}f$ satisfies:
$$\|u - u_h\|_{L^2} \leq C h^{\min(2s+\sigma, s+1/2, p+1)-\varepsilon} \|f\|_{H^\sigma}.$$

If we replace $(-\Delta)^s$ by $A$ (which has order $2s$) and apply an additional fractional power $\tau$, the total smoothing is $2\tau s$, and the expected rate is:
$$\|A^{-\tau}f - A_h^{-\tau}\Pi_h f\|_{L^2} \leq C h^{\min(2\tau s + \vartheta, s+1/2, p+1)-\varepsilon} \|f\|_{H^\vartheta}.$$

This **explicitly depends on $\tau$**.

### 4.3 Why the Balakrishnan argument misses this

The Balakrishnan integral represents $A^{-\tau}$ as a weighted average of resolvents $(tI+A)^{-1}$ with weight $t^{-\tau}$. The resolvent error has **different $h$-rates in different $t$ regimes**:

| $t$ regime | $(tI+A)^{-1}$ behavior | Effective $h$-rate |
|-----------|------------------------|-------------------|
| $t \to 0$ | $\approx A^{-1}$ (full fractional solve) | $h^{2s}$ |
| $t$ moderate | shifted fractional solve | transitional |
| $t \to \infty$ | $\approx t^{-1}I$ (pure mass matrix) | $h^{p+1}$ |

Using a $t$-uniform $h$-rate (the **worst** rate $h^{\tilde{r}}$ across all $t$) gives a valid but **non-sharp** bound. The $t^{-\tau}$ weight determines which regime dominates the integral:

- $\tau \to 1^-$: $t^{-\tau} \sim t^{-1}$ heavily weights $t \approx 0$ $\to$ rate $\approx h^{2s}$
- $\tau \to 0^+$: $t^{-\tau} \sim 1$ weights all $t$ equally $\to$ dominated by large $t$ $\to$ rate $\approx h^{p+1}$

The true rate interpolates between these extremes, giving $h^{2\tau s}$.

---

## 5. Impact on Theorem 4.1

Theorem 4.1 splits $A^{-2} = A^{-\tau}A^{-\theta}$ with $\theta = d/(4s) + \delta$ and $\tau = 2-\theta$.

### Term I: $\|(A^{-\tau} - A_h^{-\tau}\Pi_h)A_h^{-\theta}\Pi_h\|_{L_2}$

With the corrected $\tau$-dependent rate $h^{\min(2\tau s, s+1/2)}$ for the operator norm, and with $\tau = 2-d/(4s)-\delta$:
$$2\tau s = 4s - d/2 - 2\delta s.$$
So Term I gives $h^{\min(4s-d/2, s+1/2)}$ --- **same as the paper claims**. The $\tau$-dependence cancels because of the specific relationship $\tau = 2-d/(4s)$.

### Term II: $\|A^{-\tau}(A^{-\theta} - A_h^{-\theta}\Pi_h)\|_{L_2}$

This requires the error of $A^{-\theta}$ in a dual norm. With $\theta$-dependent rates, the computation is more involved. But structurally, the $4s-d/2$ rate should still emerge after the HS telescoping.

**Bottom line:** The $4s-d/2$ rate in Theorem 4.1 may survive, but it does so because the splitting $\theta = d/(4s)$ is crafted to make the $\tau$-dependence cancel, not because Proposition 4.9's $\tau$-independence is correct as a general statement.

---

## 6. How to fix Lemma 4.8

The root cause is using the $V_{\kappa,s}$-norm for Cea, which gives the $t$-dependent continuity constant $M_t = t\lambda_1^{-1}+1$. The fix is to use the **graph norm**.

### 6.1 Graph norm approach

Define $\|v\|_t^2 = t\|v\|_{L^2}^2 + \|v\|_{V_{\kappa,s}}^2$. Then:
- **Coercivity:** $A_t(v,v) = \|v\|_t^2$ $\to$ $\alpha = 1$.
- **Continuity:** $|A_t(u,v)| \leq \|u\|_t \|v\|_t$ $\to$ $M = 1$.

Cea gives $\|e^t\|_t \leq \inf_{v_h} \|u^t - v_h\|_t$. This eliminates the spurious $t$-growth in the continuity constant.

### 6.2 Recovering $L^2$ decay

From $\|e^t\|_t$ one extracts $\|e^t\|_{L^2} \leq t^{-1/2}\|e^t\|_t$. The infimum involves:
$$\|u^t - I_h u^t\|_t^2 = t\|u^t - I_h u^t\|_{L^2}^2 + \|u^t - I_h u^t\|_{V_{\kappa,s}}^2.$$

The key is to use the interpolation between the $L^2$ norm (which decays like $1/t$) and the $H^{r^*}$ norm (which is $t$-uniformly bounded). A proper Aubin--Nitsche argument in the graph norm then recovers the full $(t+\lambda_1)^{-1}$ decay.

The details are non-trivial and would fill several pages --- the point here is that the current proof is incorrect and the fix is substantive, not cosmetic.

---

## References

- A. Bonito, W. Lei, and J. E. Pasciak. Numerical approximation of the integral fractional Laplacian. *Numer. Math.*, 142(2):235--278, 2019.
- H. Ruzayqat, W. Lei, D. Bolin, G. Turkiyyah, and O. Knio. Whittle--Matern fields with variable smoothness. arXiv:2602.16581v1, 2026.
- G. Grubb. Fractional Laplacians on domains. *Adv. Math.*, 268:478--528, 2015.
- A. V. Balakrishnan. Fractional powers of closed operators. *Pacific J. Math.*, 10:419--437, 1960.
