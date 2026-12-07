"""Appendix figure: scalar sign descent in Euclidean vs memory coordinates (Theorem on exponential separation)."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, MPL_NAME, COL, panel_label
from paths import output_path
setup()
def dl(lam, ls):  # derivative of the scalar teacher loss (B=C=1)
    return 2 * lam / (1 - lam ** 2) ** 2 - 2 * ls / (1 - lam * ls) ** 2
def run_euclid(ls, eta, eps, cap=1 - 1e-12, kmax=10 ** 7):
    lam = 0.0; target = np.log((1 + ls) / (1 - ls)); first = None
    for k in range(kmax):
        lam = min(max(lam - eta * np.sign(dl(lam, ls)), -cap), cap)
        ok = abs(np.log((1 + lam) / (1 - lam)) - target) <= eps
        if ok and first is None: first = k + 1
        if not ok: first = None
        if first is not None and k + 1 - first > 50: return first
    return None
def run_ball(ls, eta, eps, kmax=10 ** 6):
    mu = 0.0; mus = np.arctanh(ls); first = None
    for k in range(kmax):
        lam = np.tanh(mu); g = (1 - lam ** 2) * dl(lam, ls)
        mu = mu - eta * np.sign(g)
        ok = abs(2 * mu - 2 * mus) <= eps
        if ok and first is None: first = k + 1
        if not ok: first = None
        if first is not None and k + 1 - first > 50: return first
    return None

def steps_closed(x_star, lo, hi, etas):
    """Sign descent x_{k+1}=x_k-eta*sign(x_k-x_star) from 0 on a unimodal loss: the iterates climb by eta and
    then alternate between a=floor(x_star/eta)*eta and a+eta. Returns the fewest steps after which every
    iterate stays in [lo, hi], minimized over the step sizes in etas."""
    best = None
    for eta in etas:
        a = np.floor(x_star / eta) * eta; b = a + eta
        if a < lo or b > hi: continue
        k = int(np.ceil(lo / eta))
        if best is None or k < best: best = k
    return best
eps = 0.1
taus = np.array([10, 30, 100, 300, 1000, 3000, 10000, 30000])
E, Bl = [], []
etas = np.logspace(-9, 0, 20000)
for t in taus:
    ls = 1 - 1 / t; target = np.log((1 + ls) / (1 - ls))
    lo, hi = np.tanh((target - eps) / 2), np.tanh((target + eps) / 2)
    E.append(steps_closed(ls, lo, hi, etas))
    mus = np.arctanh(ls)
    Bl.append(steps_closed(mus, mus - eps / 2, mus + eps / 2, [eps / 2]))
    print(t, E[-1], Bl[-1], flush=True)
# check the closed form against direct simulation for small tau
for t in [10, 30, 100]:
    ls = 1 - 1 / t
    print('sim check', t, run_ball(ls, eps / 2, eps), Bl[list(taus).index(t)])
fig, ax = plt.subplots(figsize=(COL, 1.7))
ax.plot(taus, E, marker='o', ms=3, color=COLOR['proj'], label='Projected sign descent, best step')
ax.plot(taus, Bl, marker='o', ms=3, color=COLOR['ours'], lw=1.5, label=r'Sign descent on $\mu$, step $\varepsilon/2$')
ax.plot(taus, (1 - 1 / taus) * taus / ((2 - 1 / taus) * np.sinh(eps)) - 1, ls='--', lw=0.8, color='#999999', label=r'$\lambda_\star\tau_\star/((1+\lambda_\star)\sinh\varepsilon)-1$')
ax.plot(taus, np.log(2 * taus) / eps + 1, ls=':', lw=0.9, color='#4a9a5f', label=r'$\log(2\tau_\star)/\varepsilon+1$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'Teacher timescale $\tau_\star$'); ax.set_ylabel('Steps until the band holds')
ax.legend(fontsize=6.2, loc='upper left')
fig.tight_layout(); fig.savefig(output_path('fig_separation.pdf')); fig.savefig(output_path('fig_separation.png'), dpi=200)
