import numpy as np
import matplotlib.pyplot as plt

s_left, s_right = 0.75, 0.90
n_levels = "1to5"
prefix = f"sol_conv_s{s_left:.2f}_s{s_right:.2f}_L{n_levels}"

# ---- Reference-based errors (each level vs level 5) ----
ref_levels = np.array([1, 2, 3, 4])
ref_ndofs  = np.array([545, 2113, 8321, 33025])
ref_left   = np.array([0.190147, 0.133299, 0.090927, 0.0564535])
ref_right  = np.array([0.070636, 0.0405957, 0.0227368, 0.0116862])
ref_global = np.array([0.202843, 0.139344, 0.0937266, 0.0576504])

# ---- Consecutive-pair self-convergence ----
self_levels = np.array([2, 3, 4, 5])
self_ndofs  = np.array([2113, 8321, 33025, 131585])
self_left   = np.array([0.157704, 0.11228, 0.0796551, 0.0564535])
self_right  = np.array([0.0618204, 0.0354635, 0.0203404, 0.0116862])
self_global = np.array([0.169388, 0.117747, 0.0822111, 0.0576504])

# Self-convergence rates: r_l = (log(E_l) - log(E_{l+1})) / (0.5 * log(N_{l+1}/N_l))
def self_conv_rates(E, N):
    return (np.log(E[:-1]) - np.log(E[1:])) / (0.5 * np.log(N[1:] / N[:-1]))

sr_left   = self_conv_rates(self_left, self_ndofs)
sr_right  = self_conv_rates(self_right, self_ndofs)
sr_global = self_conv_rates(self_global, self_ndofs)
sr_levels = self_levels[:-1] + 0.5

# Reference-based rates
rr_left   = self_conv_rates(ref_left, ref_ndofs)
rr_right  = self_conv_rates(ref_right, ref_ndofs)
rr_global = self_conv_rates(ref_global, ref_ndofs)
rr_levels = ref_levels[:-1] + 0.5

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# ---- (0,0) Reference-based errors ----
ax = axes[0, 0]
ax.semilogy(ref_levels, ref_global, 'ko-', lw=2, ms=8, label='global')
ax.semilogy(ref_levels, ref_left,   'bs--', lw=1.5, ms=7, label=f'left ($s={s_left}$)')
ax.semilogy(ref_levels, ref_right,  'r^--', lw=1.5, ms=7, label=f'right ($s={s_right}$)')
ax.set_xlabel('Level $\\ell$', fontsize=12)
ax.set_ylabel('$\\sqrt{\\mathbb{E}[\\|u_f - P u_\\ell\\|^2_{M_f}]}$', fontsize=12)
ax.set_title('Reference-based errors (vs level 5)', fontsize=12)
ax.set_xticks(ref_levels)
ax.legend(fontsize=10)
ax.grid(True, which='both', alpha=0.3)

# ---- (0,1) Self-convergence errors ----
ax = axes[0, 1]
ax.semilogy(self_levels, self_global, 'ko-', lw=2, ms=8, label='global')
ax.semilogy(self_levels, self_left,   'bs--', lw=1.5, ms=7, label=f'left ($s={s_left}$)')
ax.semilogy(self_levels, self_right,  'r^--', lw=1.5, ms=7, label=f'right ($s={s_right}$)')
ax.set_xlabel('Level $\\ell$', fontsize=12)
ax.set_ylabel('$E_\\ell = \\sqrt{\\mathbb{E}[\\|u_\\ell - P u_{\\ell-1}\\|^2_{M_\\ell}]}$', fontsize=12)
ax.set_title('Consecutive-pair self-convergence errors', fontsize=12)
ax.set_xticks(self_levels)
ax.legend(fontsize=10)
ax.grid(True, which='both', alpha=0.3)

# ---- (1,0) Reference-based rates ----
ax = axes[1, 0]
ax.plot(rr_levels, rr_global, 'ko-', lw=2, ms=8, label='global')
ax.plot(rr_levels, rr_left,   'bs--', lw=1.5, ms=7, label=f'left ($s={s_left}$)')
ax.plot(rr_levels, rr_right,  'r^--', lw=1.5, ms=7, label=f'right ($s={s_right}$)')
ax.axhline(y=0, color='gray', ls=':', lw=0.8)
ax.set_xlabel('Level pair $\\ell \\to \\ell+1$', fontsize=12)
ax.set_ylabel('$r_\\ell$', fontsize=12)
ax.set_title('Reference-based rates', fontsize=12)
ax.set_xticks(rr_levels)
ax.set_xticklabels([f'{int(l)}\u2192{int(l+1)}' for l in ref_levels[:-1]])
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
for i, rg in enumerate(rr_global):
    ax.annotate(f'{rg:.3f}', (rr_levels[i], rg), textcoords="offset points",
                xytext=(8, 5), fontsize=9, color='black')

# ---- (1,1) Self-convergence rates ----
ax = axes[1, 1]
ax.plot(sr_levels, sr_global, 'ko-', lw=2, ms=8, label='global')
ax.plot(sr_levels, sr_left,   'bs--', lw=1.5, ms=7, label=f'left ($s={s_left}$)')
ax.plot(sr_levels, sr_right,  'r^--', lw=1.5, ms=7, label=f'right ($s={s_right}$)')
# Expected rate lines
ax.axhline(y=2*s_left - 1, color='blue', ls=':', lw=1, alpha=0.6, label=f'$2s_L-d/2 = {2*s_left-1:.1f}$')
ax.axhline(y=2*s_right - 1, color='red', ls=':', lw=1, alpha=0.6, label=f'$2s_R-d/2 = {2*s_right-1:.1f}$')
ax.axhline(y=0, color='gray', ls=':', lw=0.8)
ax.set_xlabel('Level pair $\\ell \\to \\ell+1$', fontsize=12)
ax.set_ylabel('$r_\\ell = \\frac{\\log E_\\ell - \\log E_{\\ell+1}}{\\frac{1}{2}\\log(N_{\\ell+1}/N_\\ell)}$', fontsize=12)
ax.set_title('Self-convergence rates', fontsize=12)
ax.set_xticks(sr_levels)
ax.set_xticklabels([f'{int(l)}\u2192{int(l+1)}' for l in self_levels[:-1]])
ax.legend(fontsize=9, loc='best')
ax.grid(True, alpha=0.3)
for i, (rl, rr, rg) in enumerate(zip(sr_left, sr_right, sr_global)):
    ax.annotate(f'{rg:.3f}', (sr_levels[i], rg), textcoords="offset points",
                xytext=(8, 6), fontsize=9, color='black')
    ax.annotate(f'{rl:.3f}', (sr_levels[i], rl), textcoords="offset points",
                xytext=(8, -14), fontsize=9, color='blue')
    ax.annotate(f'{rr:.3f}', (sr_levels[i], rr), textcoords="offset points",
                xytext=(-40, 6), fontsize=9, color='red')

fig.suptitle(f'Solution convergence  ($s_L={s_left}$, $s_R={s_right}$, levels {n_levels}, 250 samples)',
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(f'{prefix}.pdf', bbox_inches='tight')
plt.savefig(f'{prefix}.png', bbox_inches='tight', dpi=150)
print(f"Saved {prefix}.pdf and {prefix}.png")

# Print rates table
print(f"\nSelf-convergence rates:")
print(f"  {'Pair':<8} {'global':>8} {'left':>8} {'right':>8}")
for i, l in enumerate(self_levels[:-1]):
    print(f"  {int(l)}\u2192{int(l+1):<5} {sr_global[i]:>8.4f} {sr_left[i]:>8.4f} {sr_right[i]:>8.4f}")
print(f"\nExpected: 2s-d/2 = {2*s_left-1:.2f} (left), {2*s_right-1:.2f} (right)")
