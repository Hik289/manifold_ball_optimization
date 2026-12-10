"""Output-error identification of classic DaISy systems with a stable linear state-space model.
h_{t+1} = W h_t + B u_t,  y_t = C h_t + D u_t + c,  W a strict contraction. Free-run simulation from zero state;
loss = simulation MSE on the training segment. One full-sequence gradient step per epoch."""
import argparse, json, os, time, math
import numpy as np
import torch
import torch.nn as nn
from mbopt import CorrelationAdam, project_spectral, spectral_soft, exp_chart, log0, orthogonal_exp

SPECS = {  # name: (input columns, output columns)
    'exchanger': ([1], [2]), 'evaporator': ([0, 1, 2], [3, 4, 5]), 'steamgen': ([1, 2, 3, 4], [5, 6, 7, 8]),
    'cstr': ([1], [2, 3]), 'winding': ([0, 1, 2, 3, 4], [5, 6]), 'glassfurnace': ([1, 2, 3], [4, 5, 6, 7, 8, 9]),
    'CD_player_arm': ([0, 1], [2, 3]), 'flutter': ([0], [1]), 'robot_arm': ([0], [1]), 'dryer': ([0], [1]),
    'ballbeam': ([0], [1]), 'thermic_res_wall': ([0, 1], [2]), 'heating_system': ([1], [2]), 'pHdata': ([1, 2], [3]),
}
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--method', required=True)
ap.add_argument('--lr', type=float, required=True)
ap.add_argument('--lr_other', type=float, default=3e-3)
ap.add_argument('--hidden', type=int, default=16)
ap.add_argument('--epochs', type=int, default=2000)
ap.add_argument('--burn', type=int, default=50)
ap.add_argument('--init_scale', type=float, default=0.5)
ap.add_argument('--cap', type=float, default=1 - 1e-6)
ap.add_argument('--eval_every', type=int, default=10)
ap.add_argument('--out', required=True)
ap.add_argument('--root', default='data/daisy')
ap.add_argument('--threads', type=int, default=1)
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.set_default_dtype(torch.float64)

raw = np.loadtxt(os.path.join(args.root, args.data + '.dat'))
ic, oc = SPECS[args.data]
U = raw[:, ic]; Y = raw[:, oc]
T = raw.shape[0]; t1, t2 = int(0.6 * T), int(0.8 * T)
mu_u, sd_u = U[:t1].mean(0), U[:t1].std(0) + 1e-8
mu_y, sd_y = Y[:t1].mean(0), Y[:t1].std(0) + 1e-8
U = torch.tensor((U - mu_u) / sd_u); Y = torch.tensor((Y - mu_y) / sd_y)
q, p, n = U.shape[1], Y.shape[1], args.hidden

def powers(W, K):
    """[W^0, ..., W^{K-1}] computed in O(sqrt K) sequential products."""
    c = int(math.ceil(math.sqrt(K)))
    small = [torch.eye(n)]
    for _ in range(c - 1): small.append(small[-1] @ W)
    small = torch.stack(small)                      # c x n x n
    Wc = small[-1] @ W
    big = [torch.eye(n)]
    for _ in range(int(math.ceil(K / c)) - 1): big.append(big[-1] @ Wc)
    big = torch.stack(big)                          # d x n x n
    allp = torch.einsum('jab,ibc->jiac', big, small).reshape(-1, n, n)
    return allp[:K]

class SSM(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        Q, R = torch.linalg.qr(torch.randn(n, n, generator=g)); Q = Q * torch.sign(torch.diagonal(R))
        W0 = args.init_scale * Q
        m = args.method
        if m == 'chart': self.V = nn.Parameter(log0(W0))
        elif m == 'orth':
            import scipy.linalg
            self.S = nn.Parameter(0.5 * torch.tensor(np.real(scipy.linalg.logm(Q.numpy()))))
        else: self.Wr = nn.Parameter(W0.clone())
        self.B = nn.Parameter(torch.randn(n, q, generator=g) / math.sqrt(q))
        self.C = nn.Parameter(torch.randn(p, n, generator=g) / math.sqrt(n))
        self.D = nn.Parameter(torch.zeros(p, q)); self.c = nn.Parameter(torch.zeros(p))
    def W(self):
        m = args.method
        if m == 'chart': return exp_chart(self.V)
        if m == 'orth': return orthogonal_exp(self.S)
        if m == 'sn': return spectral_soft(self.Wr, args.cap)
        return self.Wr
    def forward(self, Uin):
        Tn = Uin.shape[0]
        Pw = powers(self.W(), Tn)                                   # Tn x n x n
        G = torch.einsum('pa,kab,bq->kpq', self.C, Pw, self.B)      # impulse response C W^k B
        L = 1 << int(math.ceil(math.log2(2 * Tn)))
        Gf = torch.fft.rfft(G, n=L, dim=0)                          # Lf x p x q
        Uf = torch.fft.rfft(Uin, n=L, dim=0)                        # Lf x q
        Yc = torch.fft.irfft(torch.einsum('fpq,fq->fp', Gf, Uf), n=L, dim=0)[:Tn]
        Yc = torch.cat([torch.zeros(1, p), Yc[:-1]], 0)             # y_t uses u_{<t}
        return Yc + Uin @ self.D.T + self.c

model = SSM()
rec = [model.V] if args.method == 'chart' else ([model.S] if args.method == 'orth' else [model.Wr])
oth = [model.B, model.C, model.D, model.c]
m = args.method
if m in ('ours', 'ours_noT', 'ours_elem'):
    opt_rec = CorrelationAdam(rec, lr=args.lr, second='elem' if m == 'ours_elem' else 'scalar', transport=(m != 'ours_noT'))
else:
    opt_rec = torch.optim.Adam(rec, lr=args.lr)
opt_oth = torch.optim.Adam(oth, lr=args.lr_other)

def fit(yhat, y):
    return float(100 * (1 - torch.linalg.norm(yhat - y) / torch.linalg.norm(y - y.mean(0))))

log, best = [], dict(val=float('inf'))
t0 = time.time(); bad = False
for ep in range(1, args.epochs + 1):
    yhat = model(U[:t1])
    loss = ((yhat[args.burn:] - Y[args.burn:t1]) ** 2).mean()
    if not torch.isfinite(loss): bad = True; break
    opt_rec.zero_grad(); opt_oth.zero_grad(); loss.backward()
    opt_rec.step(); opt_oth.step()
    if m == 'proj': project_spectral(rec[0], args.cap)
    if ep % args.eval_every == 0 or ep == 1 or ep == args.epochs:
        with torch.no_grad():
            W = model.W()
            s = torch.linalg.svdvals(W); rho = torch.linalg.eigvals(W).abs().max().item()
            if s.max() >= 1 and m != 'orth':
                bad = True if not torch.isfinite(loss) else bad
            yall = model(U)
            vm = ((yall[t1:t2] - Y[t1:t2]) ** 2).mean().item(); tm = ((yall[t2:] - Y[t2:]) ** 2).mean().item()
            r = dict(epoch=ep, train=loss.item(), val=vm, test=tm, val_fit=fit(yall[t1:t2], Y[t1:t2]),
                     test_fit=fit(yall[t2:], Y[t2:]), smax=s.max().item(), rho=rho, time=time.time() - t0)
            log.append(r)
            if np.isfinite(vm) and vm < best['val']:
                best = dict(val=vm, epoch=ep, test=tm, test_fit=r['test_fit'], val_fit=r['val_fit'], smax=r['smax'], rho=rho)
json.dump(dict(args=vars(args), best=best, log=log, diverged=bad, done=True), open(args.out, 'w'))
print('DONE', args.data, m, args.lr, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()}, 'diverged' if bad else '', f'{time.time()-t0:.0f}s', flush=True)
