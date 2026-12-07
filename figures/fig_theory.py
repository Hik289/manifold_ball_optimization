"""Main-text figure: numerical checks of the separation theorem, the gradient-descent gap and the
Cramer-Rao covariance of memory coordinates (data from theory_sims.py). Measurements are markers,
bounds are lines."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter
from style import setup, COLOR, FULL, panel_label
from paths import results_path, output_path
setup()
D = json.load(open(results_path('theory_sims.json'))); eps = D['eps']
G, E = COLOR['ours'], COLOR['proj']
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.66))
kw_e = dict(ls='none', marker='o', ms=3.6, mfc='white', mec=E, mew=1.0)
kw_g = dict(ls='none', marker='o', ms=3.4, color=G)
kw_leg = dict(fontsize=5.9, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.2)
STEPS = r'Steps to $\varepsilon=0.1$'


def decades(ax, labeled, unlabeled=()):
    """Labeled major ticks at the decades in `labeled`, unlabeled minor ticks at those in `unlabeled`."""
    ax.yaxis.set_major_locator(FixedLocator([10.0 ** k for k in labeled]))
    ax.yaxis.set_minor_locator(FixedLocator([10.0 ** k for k in unlabeled]))
    ax.yaxis.set_minor_formatter(NullFormatter())


# (a) and (b): the top of the y-axis lies about a decade above the data, so the legends stay clear of them.
ax = axes[0]; d = D['sign']; t = np.array(d['tau'], float)
tt = np.logspace(1, np.log10(3e4), 100); ls = 1 - 1 / tt
ax.plot(tt, ls * tt / ((1 + ls) * np.sinh(eps)) - 1, '-', lw=0.9, color=E, label='Lower bound, projected')
ax.plot(tt, np.log(2 * tt) / eps + 1, '-', lw=0.9, color=G, label=r'Upper bound, on $\mu$')
ax.plot(t, d['euclid'], label='Projected, best step', **kw_e)
ax.plot(t, d['ball'], label=r'On $\mu$, step $\varepsilon/2$', **kw_g)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'Teacher timescale $\tau_\star$')
ax.set_ylim(10, 2.5e6); decades(ax, range(1, 7))
ax.set_ylabel(STEPS); panel_label(ax, '(a) Sign descent')
ax.legend(loc='upper left', handlelength=1.4, **kw_leg)

ax = axes[1]; d = D['gd']; t = np.array(d['tau'], float)
tt = np.logspace(np.log10(t[0]), np.log10(t[-1]), 100)
ax.plot(tt, tt ** 3 / 64, '-', lw=0.9, color=E, label='Lower bound, Euclidean')
ax.plot(tt, 7 * tt + 6 * np.log(1 / eps), '-', lw=0.9, color=G, label=r'Upper bound, on $\mu$')
ax.plot(t, d['euclid'], label='Euclidean, best step', **kw_e)
ax.plot(t, d['ball'], label=r'On $\mu$, best step', **kw_g)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'Teacher timescale $\tau_\star$')
ax.set_ylim(1, 3e7); decades(ax, [0, 2, 4, 6], [1, 3, 5, 7])
ax.set_ylabel(STEPS); panel_label(ax, '(b) Gradient descent')
ax.legend(loc='upper left', handlelength=1.4, **kw_leg)

ax = axes[2]; rows = D['fisher']['rows']
tau = np.array([r['tau'] for r in rows]); o = np.argsort(tau)
tt = np.logspace(0, np.log10(tau.max() * 1.3), 200); rho = (tt - 1) / (tt + 1)
ax.plot(tt, np.ones_like(tt), '-', lw=0.9, color=G)
ax.plot(tt, (1 - rho ** 2) ** 2, '-', lw=0.9, color=E)
ax.plot(tau[o], np.array([r['var_mu'] for r in rows])[o], label=r'Memory coordinate $\hat\mu_i$', **kw_g)
ax.plot(tau[o], np.array([r['var_rho'] for r in rows])[o], label=r'Correlation $\hat\rho_i$', **kw_e)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'Timescale $\tilde\tau_i$')
ax.set_ylim(3e-8, 8); ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
ax.set_ylabel(r'$T\times$ variance'); panel_label(ax, '(c) Estimating a memory')
ax.legend(loc='lower left', handlelength=1.0, **kw_leg)
fig.tight_layout(w_pad=0.9)
fig.savefig(output_path('fig_theory.pdf')); fig.savefig(output_path('fig_theory.png'), dpi=200)
print('saved')
