"""Numerical checks of the main-text results (no training). Writes results/theory_checks.json and the LaTeX rows
of the appendix table of numerical checks (figures/out/tables/checks_rows.tex).

Every check uses the implementation in src/mbopt in double precision."""
import json, sys, math, os, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from mbopt.ball import svd_parts, exp0, mobius_add, mobius_chart, distance  # noqa: E402
from mbopt.optim import CorrelationAdam  # noqa: E402

torch.set_default_dtype(torch.float64)
gen = torch.Generator().manual_seed(0)
R = 400                                   # random draws per check


def rand_orth(k):
    q, r = torch.linalg.qr(torch.randn(k, k, generator=gen))
    return q * torch.sign(torch.diagonal(r))


def rand_ball(m, n, mu_max):
    """A point of the ball with random singular vectors and memory coordinates in [0, mu_max]."""
    p = min(m, n)
    mu = mu_max * torch.rand(p, generator=gen)
    U = rand_orth(m)[:, :p]; V = rand_orth(n)[:, :p]
    return (U * torch.tanh(mu)) @ V.T


def mu_of(W):
    return torch.atanh(torch.linalg.svdvals(W).clamp(max=1 - 1e-15))


def g_norm2(W, X):
    """Invariant metric g_W(X, X) = tr(P^{-1} X Q^{-1} X^T)."""
    m, n = W.shape
    P = torch.eye(m) - W @ W.T; Q = torch.eye(n) - W.T @ W
    return torch.trace(torch.linalg.solve(P, X) @ torch.linalg.solve(Q, X.T))


def theta(A, B, X):
    """Moebius frame Theta_{A->B}(X) = P_B^{1/2} P_A^{-1/2} X Q_A^{-1/2} Q_B^{1/2}."""
    pa, pb = svd_parts(A), svd_parts(B)
    return pb['Ph'] @ pa['Pih'] @ X @ pa['Qih'] @ pb['Qh']


out = {}
shapes = [(8, 8), (16, 8), (8, 16), (32, 32)]

# Theorem 4.1: exact geodesic step, d(W, W (+) Exp_0(-eta u)) = eta ||u||_F, and the chart recovers the step
err_len, err_chart, max_norm = 0.0, 0.0, 0.0
for k in range(R):
    m, n = shapes[k % 4]
    W = rand_ball(m, n, 5.0)
    u = torch.randn(m, n, generator=gen); L = 10 ** (4 * torch.rand(1, generator=gen).item() - 3)   # length in [1e-3, 10]
    u = u / torch.linalg.norm(u) * L
    Z, _ = exp0(-u)
    W1 = mobius_add(W, Z, svd_parts(W))
    err_len = max(err_len, abs(distance(W, W1).item() - L) / L)
    err_chart = max(err_chart, (torch.linalg.norm(mobius_chart(W, W1, svd_parts(W)) - Z) / torch.linalg.norm(Z)).item())
    max_norm = max(max_norm, torch.linalg.matrix_norm(W1, 2).item())
out['step'] = dict(rel_err_length=err_len, rel_err_chart=err_chart, max_norm=max_norm)

# Proposition 4.2: the frame is an isometry, composes, and commutes with rotations
e_iso = e_comp = e_eq = 0.0
for k in range(R):
    m, n = shapes[k % 4]
    A, B, C = rand_ball(m, n, 4.0), rand_ball(m, n, 4.0), rand_ball(m, n, 4.0)
    X = torch.randn(m, n, generator=gen)
    e_iso = max(e_iso, abs(g_norm2(B, theta(A, B, X)) / g_norm2(A, X) - 1).item())
    e_comp = max(e_comp, (torch.linalg.norm(theta(B, C, theta(A, B, X)) - theta(A, C, X)) / torch.linalg.norm(theta(A, C, X))).item())
    U, V = rand_orth(m), rand_orth(n)
    lhs = theta(U @ A @ V.T, U @ B @ V.T, U @ X @ V.T); rhs = U @ theta(A, B, X) @ V.T
    e_eq = max(e_eq, (torch.linalg.norm(lhs - rhs) / torch.linalg.norm(rhs)).item())
out['frame'] = dict(isometry=e_iso, composition=e_comp, equivariance=e_eq)

# Theorem 4.4 and Corollary 4.6: memory coordinates are 1-Lipschitz; one step changes log timescales by <= 2 eta ||u||
ratio_max, ratio_flat_min, step_ratio, step_ratio_tau = 0.0, 1.0, 0.0, 0.0
log_tau = lambda M: torch.log1p(torch.exp(2 * mu_of(M))) - math.log(2)   # log tau_i = -log(1 - tanh mu_i)
for k in range(R):
    m, n = shapes[k % 4]
    A, B = rand_ball(m, n, 6.0), rand_ball(m, n, 6.0)
    ratio_max = max(ratio_max, (torch.linalg.norm(mu_of(A) - mu_of(B)) / distance(A, B)).item())
    # two points of one maximal flat with the same ordering: equality
    p = min(m, n); U = rand_orth(m)[:, :p]; V = rand_orth(n)[:, :p]
    x = torch.sort(5 * torch.rand(p, generator=gen), descending=True).values
    y = torch.sort(5 * torch.rand(p, generator=gen), descending=True).values
    Af, Bf = (U * torch.tanh(x)) @ V.T, (U * torch.tanh(y)) @ V.T
    ratio_flat_min = min(ratio_flat_min, (torch.linalg.norm(mu_of(Af) - mu_of(Bf)) / distance(Af, Bf)).item())
    W = rand_ball(m, n, 6.0); u = torch.randn(m, n, generator=gen)
    L = 10 ** (3 * torch.rand(1, generator=gen).item() - 3); u = u / torch.linalg.norm(u) * L
    W1 = mobius_add(W, exp0(-u)[0], svd_parts(W))
    step_ratio = max(step_ratio, (torch.max(torch.abs(2 * mu_of(W1) - 2 * mu_of(W))) / (2 * L)).item())
    step_ratio_tau = max(step_ratio_tau, (torch.max(torch.abs(log_tau(W1) - log_tau(W))) / (2 * L)).item())
out['memory'] = dict(lipschitz_max_ratio=ratio_max, flat_min_ratio=ratio_flat_min, step_max_ratio=step_ratio,
                     step_max_ratio_tau=step_ratio_tau)

# Proposition 4.3: on a rotation-invariant loss the method is scalar-moment Adam on signed memory coordinates
m, n, p, T, lr = 6, 4, 4, 300, 0.05
O1, O2 = rand_orth(m), rand_orth(n)
x = torch.tensor([0.3, -0.8, 1.5, 0.1])
D = torch.zeros(m, n); D[:p, :p] = torch.diag(torch.tanh(x))
Wp = torch.nn.Parameter(O1 @ D @ O2.T)
opt = CorrelationAdam([Wp], lr=lr, transport=False, second='scalar', compute_device=torch.device('cpu'), mu_max=None)
a_t = 0.8
f = lambda W: ((torch.linalg.svdvals(W) ** 2 - a_t) ** 2).sum()
xs = x.clone(); mm = torch.zeros(p); vv = torch.tensor(0.0); b1, b2, eps = 0.9, 0.999, 1e-8
dev_sv, dev_form = 0.0, 0.0
for t in range(1, T + 1):
    opt.zero_grad(); f(Wp).backward(); opt.step()
    xg = xs.clone().requires_grad_(True)
    ((torch.tanh(xg) ** 2 - a_t) ** 2).sum().backward()
    g = xg.grad
    mm = b1 * mm + (1 - b1) * g; vv = b2 * vv + (1 - b2) * (g * g).sum() / (m * n)
    xs = xs - lr * (mm / (1 - b1 ** t)) / (torch.sqrt(vv / (1 - b2 ** t)) + eps)
    W = Wp.detach()
    s_w = torch.sort(torch.linalg.svdvals(W), descending=True).values
    s_x = torch.sort(torch.abs(torch.tanh(xs)), descending=True).values
    dev_sv = max(dev_sv, torch.max(torch.abs(s_w - s_x)).item())
    D = torch.zeros(m, n); D[:p, :p] = torch.diag(torch.tanh(xs))
    dev_form = max(dev_form, (torch.linalg.norm(O1.T @ W @ O2 - D)).item())
out['reduction'] = dict(steps=T, max_singular_value_gap=dev_sv, max_form_gap=dev_form)

# Proposition 4.13: Picard iterations of an implicit layer against the bound log(d0/eps)/log(1/(a rho tanh r)).
# Worst case: identity activation (1-Lipschitz, phi(0)=0), a weight with one singular value tanh(r) (so that
# ||W||_2 = tanh d(0,W)), and an input aligned with the top eigenvector of the propagation matrix.
nv, nfeat = 60, 8
Adj = (torch.rand(nv, nv, generator=gen) < 0.08).double(); Adj = torch.triu(Adj, 1); Adj = Adj + Adj.T + torch.eye(nv)
dinv = torch.diag(Adj.sum(1) ** -0.5); Ahat = dinv @ Adj @ dinv
ev, evec = torch.linalg.eigh(Ahat); a = ev[-1].item(); w = evec[:, -1]
solver = []
for r in [0.5, 1.0, 2.0, 3.0, 4.0]:
    v = rand_orth(nfeat)[:, 0]
    W = math.tanh(r) * torch.outer(v, v)           # one singular value tanh(r), so ||W||_2 = tanh d(0, W)
    Bm = torch.outer(v, w)                          # input aligned with v and with the top eigenvector of Ahat
    Xs = torch.linalg.solve(torch.eye(nfeat * nv) - torch.kron(Ahat.T.contiguous(), W), Bm.T.reshape(-1)).reshape(nv, nfeat).T
    X = torch.zeros(nfeat, nv); d0 = torch.linalg.norm(X - Xs).item(); eps_s = 1e-8 * d0; k = 0
    while torch.linalg.norm(X - Xs).item() > eps_s:
        X = W @ X @ Ahat + Bm; k += 1
    bound = math.ceil(math.log(d0 / eps_s) / math.log(1 / (a * math.tanh(r))))
    solver.append(dict(radius=r, measured=k, bound=bound))
out['solver'] = dict(a=a, rows=solver)

# Theorem 4.7: from the simulation of Figure 2c
sims = json.load(open(os.path.join(ROOT, 'results', 'theory_sims.json')))
vm = [r['var_mu'] for r in sims['fisher']['rows']]
out['fisher'] = dict(min=min(vm), max=max(vm), n=len(vm))

json.dump(out, open(os.path.join(ROOT, 'results', 'theory_checks.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))


def sci(x):
    if x == 0: return '$0$'
    e = int(math.floor(math.log10(abs(x)))); c = x / 10 ** e
    return f'${c:.1f}{{\\cdot}}10^{{{e}}}$'


def one_minus(x):
    # a value just below one, written as 1 - (gap) so that it needs no long decimal
    g = 1 - x; e = int(math.floor(math.log10(g))); c = g / 10 ** e
    return f'$1-{c:.1f}{{\\cdot}}10^{{{e}}}$'


rows = [
    (r'Thm.~\ref{thm:main-step}', r'$|d(\hat W_t,\hat W_{t+1})-\eta_t\fnorm{u_t}|/(\eta_t\fnorm{u_t})$, steps of length $10^{-3}$ to $10$', r'$0$', sci(out['step']['rel_err_length'])),
    (r'Thm.~\ref{thm:main-step}', r'$\fnorm{\varphi_{\hat W_t}(\hat W_{t+1})-Z_t}/\fnorm{Z_t}$', r'$0$', sci(out['step']['rel_err_chart'])),
    (r'Prop.~\ref{prop:main-frame}', r'$|g_B(\Theta_{A\to B}X,\Theta_{A\to B}X)/g_A(X,X)-1|$', r'$0$', sci(out['frame']['isometry'])),
    (r'Prop.~\ref{prop:main-frame}', r'relative error of $\Theta_{B\to C}\circ\Theta_{A\to B}=\Theta_{A\to C}$', r'$0$', sci(out['frame']['composition'])),
    (r'Prop.~\ref{prop:main-frame}', r'relative error of rotation equivariance', r'$0$', sci(out['frame']['equivariance'])),
    (r'Prop.~\ref{prop:main-reduction}', r'largest gap between $\sigma(\hat W_t)$ and $|\tanh x_t|$ over $300$ steps', r'$0$', sci(out['reduction']['max_singular_value_gap'])),
    (r'Thm.~\ref{thm:main-lipschitz}', r'largest ratio $\norm{\mu(A)-\mu(B)}_2/d(A,B)$', r'$\le1$', f"${out['memory']['lipschitz_max_ratio']:.2f}$"),
    (r'Thm.~\ref{thm:main-lipschitz}', r'smallest ratio for two points of one maximal flat', r'$=1$', one_minus(out['memory']['flat_min_ratio'])),
    (r'Cor.~\ref{cor:main-stable}', r'largest $\opnorm{\hat W_{t+1}}$ after steps of length up to $10$', r'$<1$', one_minus(out['step']['max_norm'])),
    (r'Cor.~\ref{cor:main-memory}', r'largest $\max_i|\Delta\log\tilde\tau_i|/(2\eta_t\fnorm{u_t})$', r'$\le1$', f"${out['memory']['step_max_ratio']:.2f}$"),
    (r'Cor.~\ref{cor:main-memory}', r'largest $\max_i|\Delta\log\tau_i|/(2\eta_t\fnorm{u_t})$', r'$\le1$', f"${out['memory']['step_max_ratio_tau']:.2f}$"),
    (r'Thm.~\ref{thm:main-fisher}', r'$M\,\mathrm{Var}(\hat\mu_i)$ over $24$ canonical correlations (Figure~\ref{fig:theory}c)', r'$1$', f"${out['fisher']['min']:.2f}$ to ${out['fisher']['max']:.2f}$"),
]
for s in out['solver']['rows']:
    rows.append((r'Prop.~\ref{prop:main-solver}', f"Picard steps to accuracy $10^{{-8}}\\delta_0$, worst-case layer at radius $r={s['radius']:g}$", f"$\\le{s['bound']}$", f"${s['measured']}$"))
lines = []
for i, (res, q, pred, meas) in enumerate(rows):
    z = r'\rowcolor{zebrabg}' if i % 2 else r'\rowcolor{otherbg}'
    lines.append(f'{z}{res} & {q} & {pred} & {meas}\\\\')
TABLES = os.path.join(ROOT, 'figures', 'out', 'tables')
os.makedirs(TABLES, exist_ok=True)
open(os.path.join(TABLES, 'checks_rows.tex'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
