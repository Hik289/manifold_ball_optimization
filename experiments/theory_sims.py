"""Numerical checks of three theorems (no training): sign-descent separation, the gradient-descent gap,
and the Cramer-Rao covariance of memory coordinates (Fisher's z for canonical correlations).
Writes results/theory_sims.json, which figures/fig_theory.py plots."""
import json, os, numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'theory_sims.json')

EPS = 0.1                      # band |log tau~ - log tau~*| <= EPS, i.e. |mu - mu*| <= EPS/2

def dl(lam, ls):               # derivative of the stationary scalar teacher loss
    return 2 * lam / (1 - lam ** 2) ** 2 - 2 * ls / (1 - lam * ls) ** 2

def steps_closed(x_star, lo, hi, etas):
    """Sign descent from 0 on a unimodal loss: climbs by eta, then alternates between
    a=floor(x*/eta)*eta and a+eta. Fewest steps after which all iterates stay in [lo,hi]."""
    best = None
    for eta in etas:
        a = np.floor(x_star / eta) * eta; b = a + eta
        if a < lo or b > hi: continue
        k = int(np.ceil(lo / eta))
        best = k if best is None else min(best, k)
    return best

def gd_steps(grad, x0, lo, hi, etas, kmax):
    """Constant-step gradient descent for every step size in etas at once; returns, per step size, the
    first step after which the iterate stays in [lo,hi] up to kmax (None if never or if it diverged)."""
    x = np.full(len(etas), x0, float); first = np.full(len(etas), -1); alive = np.ones(len(etas), bool)
    for k in range(1, kmax + 1):
        g = grad(x)
        x = np.where(alive, x - etas * g, x)
        alive &= np.isfinite(x) & (np.abs(x) < 50)
        inb = (x >= lo) & (x <= hi) & alive
        first = np.where(inb & (first < 0), k, first)
        first = np.where(~inb, -1, first)
    return [int(f) if f > 0 else None for f in first]

out = {'eps': EPS}
# (a) sign descent. Projected sign descent from 0 climbs by eta to a=floor(l*/eta)*eta and then alternates
# between a and a+eta, so with lo<=a and a+eta<=hi it is accurate from step ceil(lo/eta) on. For n=floor(l*/eta)
# the admissible steps form an interval; the largest one is optimal. This gives the exact best step size.
def best_projected(ls, lo, hi, nmax=10 ** 7):
    best = None
    n0 = max(1, int(np.floor(lo / (hi - lo))) - 2)
    for n in range(n0, n0 + 4000):
        left = max(lo / n, ls / (n + 1)); right = min(hi / (n + 1), ls / n)
        if left > right: continue
        eta = right * (1 - 1e-12)     # strictly inside: l*/eta is not an integer and rounding cannot leave the band
        if eta <= ls / (n + 1) or eta < lo / n: continue
        k = int(np.ceil(lo / eta))
        best = (k, eta) if best is None or k < best[0] else best
    return best
taus = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
E, B, LB = [], [], []
for t in taus:
    ls = 1 - 1 / t; ms = np.arctanh(ls)
    lo, hi = np.tanh(ms - EPS / 2), np.tanh(ms + EPS / 2)
    k, eta = best_projected(ls, lo, hi)
    # direct simulation check of the optimal step
    lam, first = 0.0, None
    for j in range(1, k + 200):
        g = dl(lam, ls); lam = lam - eta * np.sign(g)
        inb = lo <= lam <= hi
        first = (j if first is None else first) if inb else None
    assert first == k, (t, first, k)
    E.append(k); LB.append(ls * t / ((1 + ls) * np.sinh(EPS)) - 1)
    B.append(steps_closed(ms, ms - EPS / 2, ms + EPS / 2, [EPS / 2]))
out['sign'] = dict(tau=taus, euclid=E, ball=B, lower=LB)
print('sign', E, B, [round(x, 1) for x in LB], flush=True)

# (b) constant-step gradient descent, best step size of a grid, Euclidean on lambda and Riemannian on mu
taus_gd = [5, 10, 20, 40, 80, 160]
GE, GR = [], []
for t in taus_gd:
    ls = 1 - 1 / t; ms = np.arctanh(ls); tgt = 2 * ms
    lo_l, hi_l = np.tanh((tgt - EPS) / 2), np.tanh((tgt + EPS) / 2)
    l2 = 2 * (1 + ls ** 2) / (1 - ls ** 2) ** 3          # l''(lambda*)
    m2 = 2 * (1 + ls ** 2) / (1 - ls ** 2)               # bar l''(mu*)
    ge = gd_steps(lambda x: dl(np.clip(x, -1 + 1e-15, 1 - 1e-15), ls), 0.0, lo_l, hi_l,
                  np.logspace(-1.5, 0.4, 60) / l2, kmax=int(5 * t ** 3 / 64 + 5000))
    gr = gd_steps(lambda m: (1 - np.tanh(m) ** 2) * dl(np.tanh(m), ls), 0.0, ms - EPS / 2, ms + EPS / 2,
                  np.logspace(-1.5, 0.4, 60) / m2, kmax=int(60 * t + 2000))
    GE.append(min([g for g in ge if g] or [None])); GR.append(min([g for g in gr if g] or [None]))
    print('gd', t, GE[-1], GR[-1], flush=True)
out['gd'] = dict(tau=taus_gd, euclid=GE, ball=GR)

# (c) Fisher's z: sampling variance of canonical correlations and of their memory coordinates
rng = np.random.default_rng(0)
T, R = 2000, 3000
mu0s = np.linspace(0.35, 4.6, 8)       # top memory coordinate; the others are mu0/2 and mu0/4
rows = []
for mu0 in mu0s:
    mus = np.array([mu0, mu0 / 2, mu0 / 4]); rho = np.tanh(mus); p = len(rho)
    S = np.block([[np.eye(p), np.diag(rho)], [np.diag(rho), np.eye(p)]]); L = np.linalg.cholesky(S)
    est = np.empty((R, p))
    for r in range(R):
        Z = rng.standard_normal((T, 2 * p)) @ L.T
        C = Z.T @ Z / T
        def isqrt(A):
            w, V = np.linalg.eigh(A); return (V / np.sqrt(w)) @ V.T
        Wh = isqrt(C[:p, :p]) @ C[:p, p:] @ isqrt(C[p:, p:])
        est[r] = np.linalg.svd(Wh, compute_uv=False)
    for i in range(p):
        rows.append(dict(rho=float(rho[i]), tau=float((1 + rho[i]) / (1 - rho[i])),
                         var_rho=float(T * est[:, i].var()), var_mu=float(T * np.arctanh(est[:, i]).var())))
        print('fisher', round(rows[-1]['tau'], 2), round(rows[-1]['var_mu'], 3), rows[-1]['var_rho'], flush=True)
out['fisher'] = dict(T=T, R=R, rows=rows)
json.dump(out, open(OUT, 'w'), indent=1)
