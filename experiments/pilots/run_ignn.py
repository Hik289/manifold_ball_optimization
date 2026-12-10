"""Implicit graph neural networks (IGNN-style) with a contractive recurrent weight.

X = relu(W X A + Omega U)  with ||W||_2 < kappa and ||A||_2 = 1 (symmetric normalization),
so the fixed point exists, is unique, and is reached by simple iteration.
"""
import argparse, json, os, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mbopt import CorrelationAdam, project_spectral, spectral_soft, exp_chart, log0, radius0

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)  # cora citeseer pubmed chains_<len>
ap.add_argument('--method', required=True)
ap.add_argument('--lr', type=float, required=True)
ap.add_argument('--lr_other', type=float, default=None)
ap.add_argument('--hidden', type=int, default=128)
ap.add_argument('--kappa', type=float, default=0.95)
ap.add_argument('--epochs', type=int, default=2000)
ap.add_argument('--dropout', type=float, default=0.5)
ap.add_argument('--wd', type=float, default=5e-4)
ap.add_argument('--max_iter', type=int, default=300)
ap.add_argument('--tol', type=float, default=3e-6)
ap.add_argument('--init_scale', type=float, default=0.5)
ap.add_argument('--eval_every', type=int, default=5)
ap.add_argument('--out', required=True)
ap.add_argument('--device', default='cuda')
ap.add_argument('--root', default='data/planetoid')
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--label_rate', type=float, default=0.0)  # 0 = public split
args = ap.parse_args()
torch.set_num_threads(args.threads)
dev = torch.device(args.device)
lr_other = args.lr_other if args.lr_other is not None else args.lr

# ------------------------------------------------------------- data
def sym_norm_adj(edge_index, n):
    ei = torch.cat([edge_index, torch.arange(n).repeat(2, 1)], 1)
    ei = torch.unique(torch.cat([ei, ei.flip(0)], 1), dim=1)
    w = torch.ones(ei.shape[1])
    deg = torch.zeros(n).scatter_add_(0, ei[0], w)
    dinv = deg.pow(-0.5)
    vals = dinv[ei[0]] * w * dinv[ei[1]]
    return torch.sparse_coo_tensor(ei, vals, (n, n)).coalesce()

if args.data.startswith('chains'):
    L = int(args.data.split('_')[1])
    g = torch.Generator().manual_seed(20261206)
    n_chain_per_class, ncls, fdim = 20, 2, 100
    feats, labels, edges = [], [], []
    node = 0
    for c in range(ncls):
        for k in range(n_chain_per_class):
            for j in range(L):
                f = torch.zeros(fdim)
                if j == 0: f[c] = 1.0
                feats.append(f); labels.append(c)
                if j > 0: edges.append((node - 1, node))
                node += 1
    x = torch.stack(feats); y = torch.tensor(labels)
    ei = torch.tensor(edges).T
    n = x.shape[0]
    perm = torch.randperm(n, generator=g)
    ntr, nva = int(0.05 * n), int(0.10 * n)
    train_mask = torch.zeros(n, dtype=torch.bool); train_mask[perm[:ntr]] = True
    val_mask = torch.zeros(n, dtype=torch.bool); val_mask[perm[ntr:ntr + nva]] = True
    test_mask = torch.zeros(n, dtype=torch.bool); test_mask[perm[ntr + nva:]] = True
    ncls_ = ncls
else:
    from torch_geometric.datasets import Planetoid
    name = {'cora': 'Cora', 'citeseer': 'CiteSeer', 'pubmed': 'PubMed'}[args.data]
    ds = Planetoid(args.root, name)
    d = ds[0]
    x = d.x; x = x / x.sum(1, keepdim=True).clamp(min=1)
    y = d.y; ei = d.edge_index; n = x.shape[0]
    train_mask, val_mask, test_mask = d.train_mask, d.val_mask, d.test_mask
    ncls_ = int(y.max()) + 1
    if args.label_rate > 0:
        gs = torch.Generator().manual_seed(20261206)
        cand = torch.nonzero(~test_mask).flatten()
        cand = cand[torch.randperm(cand.numel(), generator=gs)]
        ntr = max(ncls_, int(round(args.label_rate * n)))
        train_mask = torch.zeros(n, dtype=torch.bool); train_mask[cand[:ntr]] = True
        val_mask = torch.zeros(n, dtype=torch.bool); val_mask[cand[ntr:ntr + 500]] = True

A = sym_norm_adj(ei, n).to(dev)
x, y = x.to(dev), y.to(dev)
train_mask, val_mask, test_mask = train_mask.to(dev), val_mask.to(dev), test_mask.to(dev)

def spmm_right(X):  # X A  with X: h x n, A symmetric
    return torch.sparse.mm(A, X.T).T

class Implicit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W, B):
        X = torch.zeros_like(B)
        it_used = args.max_iter
        for k in range(args.max_iter):
            Xn = F.relu(W @ spmm_right(X) + B)
            err = (Xn - X).norm() / (Xn.norm() + 1e-12)
            X = Xn
            if err < args.tol:
                it_used = k + 1; break
        Zs = W @ spmm_right(X) + B
        D = (Zs > 0).to(X.dtype)
        ctx.save_for_backward(W, X, D)
        Implicit.fwd_iters = it_used
        return X

    @staticmethod
    def backward(ctx, G):
        W, X, D = ctx.saved_tensors
        U = G.clone()
        for k in range(args.max_iter):
            Un = W.T @ spmm_right(D * U) + G
            err = (Un - U).norm() / (Un.norm() + 1e-12)
            U = Un
            if err < args.tol: break
        Ut = D * U
        gW = Ut @ spmm_right(X).T
        return gW, Ut

class IGNN(nn.Module):
    def __init__(self, fin, ncls):
        super().__init__()
        H = args.hidden
        self.Omega = nn.Linear(fin, H, bias=False)
        self.out = nn.Linear(H, ncls)
        gi = torch.Generator().manual_seed(7)
        q, r = torch.linalg.qr(torch.randn(H, H, generator=gi, dtype=torch.float64))
        Q = q * torch.sign(torch.diagonal(r))
        W0 = args.init_scale * args.kappa * Q
        m = args.method
        if m == 'chart':
            self.V = nn.Parameter(log0(W0 / args.kappa).float())
        else:
            self.Wr = nn.Parameter(W0.float())

    def W(self):
        m = args.method
        if m == 'chart': return args.kappa * exp_chart(self.V.cpu()).to(self.V.device)
        if m == 'sn': return spectral_soft(self.Wr.cpu().double(), args.kappa * (1 - 1e-4)).float().to(self.Wr.device)
        return self.Wr

    def forward(self, x):
        xin = F.dropout(x, args.dropout, self.training)
        B = self.Omega(xin).T  # H x n
        X = Implicit.apply(self.W(), B)
        h = F.dropout(X.T, args.dropout, self.training)
        return self.out(h)

@torch.no_grad()
def proj_linf_rows(p, kappa):
    """IGNN projection: each row onto the l1 ball of radius kappa (=> ||W||_inf <= kappa)."""
    W = p.detach()
    a = W.abs()
    rs = a.sum(1)
    need = rs > kappa
    if need.any():
        rows = a[need]
        srt, _ = torch.sort(rows, dim=1, descending=True)
        cs = srt.cumsum(1)
        k = torch.arange(1, rows.shape[1] + 1, device=W.device, dtype=W.dtype)
        cond = srt - (cs - kappa) / k > 0
        rho = cond.float().cumsum(1).argmax(1)  # last index where cond true
        theta = (cs.gather(1, rho[:, None]) - kappa) / (rho[:, None] + 1).to(W.dtype)
        newrows = torch.sign(W[need]) * torch.clamp(rows - theta, min=0)
        W[need] = newrows
        p.copy_(W)

model = IGNN(x.shape[1], ncls_).to(dev)
rec = [p for n_, p in model.named_parameters() if n_ in ('Wr', 'V')]
oth = [p for n_, p in model.named_parameters() if n_ not in ('Wr', 'V')]
m = args.method
if m in ('ours', 'ours_noT', 'ours_elem'):
    opt_rec = CorrelationAdam(rec, lr=args.lr, radius=args.kappa, second='elem' if m == 'ours_elem' else 'scalar',
                         transport=(m != 'ours_noT'), compute_device=torch.device('cpu'))
else:
    opt_rec = torch.optim.Adam(rec, lr=args.lr)
opt_oth = torch.optim.Adam(oth, lr=lr_other, weight_decay=args.wd)

@torch.no_grad()
def evaluate():
    model.eval()
    out = model(x)
    pred = out.argmax(1)
    res = {}
    for nm, mk in (('train', train_mask), ('val', val_mask), ('test', test_mask)):
        res[nm + '_acc'] = (pred[mk] == y[mk]).float().mean().item()
        res[nm + '_loss'] = F.cross_entropy(out[mk], y[mk]).item()
    return res

@torch.no_grad()
def wstats():
    W = model.W().detach().double().cpu() / args.kappa
    s = torch.linalg.svdvals(W)
    return dict(smax=s.max().item() * args.kappa, smean=s.mean().item() * args.kappa,
                radius=radius0(W).item() if s.max() < 1 else float('inf'), iters=Implicit.fwd_iters)

log, best = [], dict(val_acc=-1, val_loss=1e9)
t0 = time.time()
for ep in range(1, args.epochs + 1):
    model.train()
    out = model(x)
    loss = F.cross_entropy(out[train_mask], y[train_mask])
    opt_rec.zero_grad(set_to_none=True); opt_oth.zero_grad(set_to_none=True)
    loss.backward()
    opt_rec.step(); opt_oth.step()
    if m == 'proj':
        for p in rec: project_spectral(p, args.kappa * (1 - 1e-4))
    elif m == 'ignn':
        for p in rec: proj_linf_rows(p, args.kappa)
    if ep % args.eval_every == 0 or ep == 1 or ep == args.epochs:
        r = evaluate(); r.update(epoch=ep, train_loss_step=loss.item(), time=time.time() - t0, **wstats())
        log.append(r)
        if (r['val_acc'] > best['val_acc']) or (r['val_acc'] == best['val_acc'] and r['val_loss'] < best['val_loss']):
            best = dict(val_acc=r['val_acc'], val_loss=r['val_loss'], epoch=ep, test_acc=r['test_acc'], test_loss=r['test_loss'])
        if ep % (args.eval_every * 40) == 0 or ep == args.epochs:
            json.dump(dict(args=vars(args), best=best, log=log), open(args.out, 'w'))
            print(f"ep {ep} loss {loss.item():.4f} val {r['val_acc']:.4f} test {r['test_acc']:.4f} smax {r['smax']:.4f} it {r['iters']} t {time.time()-t0:.0f}s", flush=True)
json.dump(dict(args=vars(args), best=best, log=log, done=True), open(args.out, 'w'))
print('DONE', best, flush=True)
