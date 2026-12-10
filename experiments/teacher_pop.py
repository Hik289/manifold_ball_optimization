"""Population teacher-student problem for a stable linear recurrence (exact loss via Stein equations).
Methods: proj (projected Adam), sn (spectral normalization), chart (fixed exponential chart), ours_noT
(CorrelationAdam as in the paper), ours (parallel-transport variant), ours_elem (transport + entrywise second
moment), rgd (Riemannian heavy ball), egd (projected heavy ball), adam_free (unconstrained Adam).
L(W) = E||C(h(W) - h(W*))||^2 in stationarity with white input:  h_{t+1} = W h_t + B x_t.
Cross-covariance S_{A,B} = sum_k A^k B B^T (B^k)^T solves S = A S B'^T + BB^T."""
import torch, math, json, sys, time
from mbopt import CorrelationAdam, BallRSGD, exp_chart, log0, project_spectral, spectral_soft
torch.set_default_dtype(torch.float64)

def stein(A, Bm, M):
    # solve S = A S Bm^T + M  via vec: (I - Bm kron A) vec S = vec M  (column-major)
    n = A.shape[0]
    K = torch.eye(n * n) - torch.kron(Bm.contiguous(), A.contiguous())
    s = torch.linalg.solve(K, M.T.reshape(-1))
    return s.reshape(n, n).T

def make_teacher(n, tau_max, kind='normal', gen=None):
    tau = torch.logspace(0.3, math.log10(tau_max), n)
    lam = 1 - 1 / tau
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen))
    if kind == 'normal': return (Q * lam) @ Q.T
    if kind == 'rotation':  # normal with complex eigenvalues: 2x2 rotation blocks
        W = torch.zeros(n, n)
        for i in range(0, n, 2):
            r = lam[i]; th = 2 * math.pi / (4 + 2 * i)
            W[i:i+2, i:i+2] = r * torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        return Q @ W @ Q.T
    Q2, _ = torch.linalg.qr(torch.randn(n, n, generator=gen))
    return (Q * lam) @ Q2.T

def loss_fn(W, Wt, Bm, Cm):
    M = Bm @ Bm.T
    S_ww = stein(W, W, M); S_wt = stein(W, Wt, M); S_tt = stein(Wt, Wt, M)
    D = S_ww - S_wt - S_wt.T + S_tt
    return torch.trace(Cm @ D @ Cm.T) / torch.trace(Cm @ S_tt @ Cm.T)   # relative error

def run(method, lr, Wt, Bm, Cm, steps, target=None, n=None):
    n = Wt.shape[0]
    g = torch.Generator().manual_seed(3)
    W0 = 0.5 * torch.linalg.qr(torch.randn(n, n, generator=g))[0]
    if method == 'chart':
        V = torch.nn.Parameter(log0(W0)); opt = torch.optim.Adam([V], lr=lr); getW = lambda: exp_chart(V)
    else:
        P = torch.nn.Parameter(W0.clone()); getW = lambda: P
        if method in ('adam', 'proj'): opt = torch.optim.Adam([P], lr=lr)
        elif method == 'sn': 
            getW = lambda: spectral_soft(P, 1 - 1e-6); opt = torch.optim.Adam([P], lr=lr)
        elif method == 'ours': opt = CorrelationAdam([P], lr=lr, transport=True)          # parallel-transport variant
        elif method == 'ours_elem': opt = CorrelationAdam([P], lr=lr, second='elem', transport=True)
        elif method == 'rgd': opt = BallRSGD([P], lr=lr, momentum=0.9)
        elif method == 'egd': opt = torch.optim.SGD([P], lr=lr, momentum=0.9)
        elif method == 'ours_noT': opt = CorrelationAdam([P], lr=lr, transport=False)   # CorrelationAdam (the paper)
        elif method == 'adam_free': opt = torch.optim.Adam([P], lr=lr)
    hist = []; hit = None
    for k in range(steps):
        opt.zero_grad()
        W = getW()
        if torch.linalg.matrix_norm(W.detach(), 2) >= 1:
            hist.append(float('nan')); break
        l = loss_fn(W, Wt, Bm, Cm); l.backward(); opt.step()
        if method in ('proj', 'egd'): project_spectral(P, 1 - 1e-6)
        hist.append(l.item())
        if target is not None and hit is None and l.item() < target: hit = k
    return hist, hit

if __name__ == '__main__':
    n = int(sys.argv[1]); kind = sys.argv[2]; tau_max = float(sys.argv[3]); steps = int(sys.argv[4]); out = sys.argv[5]
    g = torch.Generator().manual_seed(11)
    Wt = make_teacher(n, tau_max, kind, g)
    Bm = torch.eye(n); Cm = torch.eye(n)
    res = {}
    for method in ['proj', 'sn', 'chart', 'ours', 'ours_elem']:
        for lr in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
            t0 = time.time()
            h, hit = run(method, lr, Wt, Bm, Cm, steps, target=1e-3)
            fin = min([x for x in h[-20:] if x == x] or [float('nan')])
            res[f'{method}_{lr}'] = dict(final=fin, hit=hit, hist=h[::10])
            print(f'{kind} tau={tau_max:g} {method:9s} lr={lr:.0e} final={fin:.3e} hit1e-3={hit} ({time.time()-t0:.0f}s)', flush=True)
    json.dump(res, open(out, 'w'))
