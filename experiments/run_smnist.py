"""Pixel-by-pixel (permuted) MNIST with one dense linear recurrent layer h_{t+1} = W h_t + B x_t,
||W||_2 < 1, final state -> MLP classifier. The final state is computed exactly as sum_k W^k B x_{T-1-k}."""
import argparse, json, os, time, math
import torch, torch.nn as nn, torch.nn.functional as F
from mbopt import CorrelationAdam, project_spectral, spectral_soft, exp_chart, log0, orthogonal_exp

ap = argparse.ArgumentParser()
ap.add_argument('--task', default='psmnist', choices=['smnist', 'psmnist', 'sfmnist', 'psfmnist', 'scifar'])
ap.add_argument('--method', required=True); ap.add_argument('--lr', type=float, required=True)
ap.add_argument('--lr_other', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
ap.add_argument('--hidden', type=int, default=128); ap.add_argument('--epochs', type=int, default=2000)
ap.add_argument('--ntrain', type=int, default=10000); ap.add_argument('--nval', type=int, default=2000)
ap.add_argument('--batch', type=int, default=250); ap.add_argument('--init_scale', type=float, default=0.9)
ap.add_argument('--cap', type=float, default=1 - 1e-6); ap.add_argument('--eval_every', type=int, default=5)
ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda')
ap.add_argument('--root', default='data'); ap.add_argument('--threads', type=int, default=1)
args = ap.parse_args(); torch.set_num_threads(args.threads); dev = torch.device(args.device)

import torchvision
din = 1
if args.task in ('smnist', 'psmnist', 'sfmnist', 'psfmnist'):
    DS = torchvision.datasets.MNIST if 'mnist' in args.task and 'fmnist' not in args.task else torchvision.datasets.FashionMNIST
    sub = 'mnist' if DS is torchvision.datasets.MNIST else 'fmnist'
    tr = DS(os.path.join(args.root, sub), train=True, download=True)
    te = DS(os.path.join(args.root, sub), train=False, download=True)
    Xtr = tr.data.reshape(-1, 784).float() / 255.; Xte = te.data.reshape(-1, 784).float() / 255.
    ytr, yte = tr.targets, te.targets
    mu, sd = Xtr.mean(), Xtr.std(); Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    Xtr, Xte = Xtr[..., None], Xte[..., None]
    T = 784
else:
    tr = torchvision.datasets.CIFAR10(os.path.join(args.root, 'cifar10'), train=True, download=True)
    te = torchvision.datasets.CIFAR10(os.path.join(args.root, 'cifar10'), train=False, download=True)
    Xtr = torch.tensor(tr.data).float().reshape(-1, 1024, 3) / 255.; Xte = torch.tensor(te.data).float().reshape(-1, 1024, 3) / 255.
    ytr, yte = torch.tensor(tr.targets), torch.tensor(te.targets)
    mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)); Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    T, din = 1024, 3
g = torch.Generator().manual_seed(1234)
if args.task.startswith('ps'):
    pi = torch.randperm(T, generator=g); Xtr = Xtr[:, pi]; Xte = Xte[:, pi]
idx = torch.randperm(Xtr.shape[0], generator=g)
tri, vai = idx[:args.ntrain], idx[args.ntrain:args.ntrain + args.nval]
data = {'train': (Xtr[tri], ytr[tri]), 'val': (Xtr[vai], ytr[vai]), 'test': (Xte, yte)}
data = {k: (v[0].to(dev), v[1].to(dev)) for k, v in data.items()}
n = args.hidden

def powers(W, K):
    c = int(math.ceil(math.sqrt(K)))
    small = [torch.eye(n, device=W.device, dtype=W.dtype)]
    for _ in range(c - 1): small.append(small[-1] @ W)
    small = torch.stack(small); Wc = small[-1] @ W
    big = [torch.eye(n, device=W.device, dtype=W.dtype)]
    for _ in range(int(math.ceil(K / c)) - 1): big.append(big[-1] @ Wc)
    big = torch.stack(big)
    return torch.einsum('jab,ibc->jiac', big, small).reshape(-1, n, n)[:K]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        gi = torch.Generator().manual_seed(7)
        Q, R = torch.linalg.qr(torch.randn(n, n, generator=gi, dtype=torch.float64)); Q = Q * torch.sign(torch.diagonal(R))
        W0 = args.init_scale * Q; m = args.method
        if m in ('chart', 'chart_cap'): self.V = nn.Parameter(log0(W0).float())
        elif m == 'orth':
            import scipy.linalg, numpy as np
            self.S = nn.Parameter(0.5 * torch.tensor(np.real(scipy.linalg.logm(Q.numpy()))).float())
        else: self.Wr = nn.Parameter(W0.float())
        self.B = nn.Parameter(torch.randn(n, din, generator=gi) / math.sqrt(n * din))
        self.norm = nn.LayerNorm(n)
        self.head = nn.Sequential(nn.Linear(n, 256), nn.GELU(), nn.Linear(256, 10))
    def W(self):
        m = args.method
        if m in ('chart', 'chart_cap'): return exp_chart(self.V.cpu()).to(self.V.device)
        if m == 'orth': return orthogonal_exp(self.S)
        if m == 'sn': return spectral_soft(self.Wr.cpu().double(), args.cap).float().to(self.Wr.device)
        return self.Wr
    def forward(self, x):                      # x: batch x T
        Wp = powers(self.W(), T)               # T x n x n, Wp[k] = W^k
        u = x.flip(1) @ self.B.T               # u[:, k] = B x_{T-1-k}
        h = torch.einsum('kij,bkj->bi', Wp, u)
        return self.head(self.norm(h))

model = Net().to(dev)
rec = [p for nm, p in model.named_parameters() if nm in ('Wr', 'V', 'S')]
oth = [p for nm, p in model.named_parameters() if nm not in ('Wr', 'V', 'S')]
m = args.method
if m in ('ours', 'ours_noT', 'ours_elem'):
    opt_rec = CorrelationAdam(rec, lr=args.lr, second='elem' if m == 'ours_elem' else 'scalar', transport=(m != 'ours_noT'),
                         compute_device=torch.device('cpu'))
else:
    opt_rec = torch.optim.Adam(rec, lr=args.lr)
opt_oth = torch.optim.AdamW(oth, lr=args.lr_other, weight_decay=args.wd)

@torch.no_grad()
def evaluate(split):
    model.eval(); X, Y = data[split]; c = 0; l = 0.
    for i in range(0, X.shape[0], 500):
        o = model(X[i:i + 500]); c += (o.argmax(1) == Y[i:i + 500]).sum().item(); l += F.cross_entropy(o, Y[i:i + 500], reduction="sum").item()
    model.train(); return c / X.shape[0], l / X.shape[0]

log, best = [], dict(val=-1); t0 = time.time(); gs = torch.Generator().manual_seed(99)
Xt, Yt = data['train']
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(Xt.shape[0], generator=gs).to(dev); tot = 0.
    for i in range(0, Xt.shape[0], args.batch):
        b = perm[i:i + args.batch]
        loss = F.cross_entropy(model(Xt[b]), Yt[b])
        opt_rec.zero_grad(set_to_none=True); opt_oth.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_rec.step(); opt_oth.step()
        if m == 'proj':
            for p in rec: project_spectral(p, args.cap)
        if m == 'chart_cap':   # same cap as CorrelationAdam: memory coordinates mu_i(W) = sigma_i(V) <= 7
            with torch.no_grad():
                for p in rec:
                    U_, s_, Vh_ = torch.linalg.svd(p.detach().double().cpu(), full_matrices=False)
                    if s_.max() > 7.0: p.copy_(((U_ * s_.clamp(max=7.0)) @ Vh_).to(p.dtype).to(p.device))
        tot += loss.item() * b.numel()
    if ep % args.eval_every == 0 or ep == 1 or ep == args.epochs:
        va, vl = evaluate('val'); ta, tl = evaluate('test')
        with torch.no_grad():
            s = torch.linalg.svdvals(model.W().detach().double().cpu())
        r = dict(epoch=ep, train=tot / Xt.shape[0], val_acc=va, val_loss=vl, test_acc=ta, test_loss=tl,
                 smax=s.max().item(), s10=s[min(9, n - 1)].item(), smed=s.median().item(), time=time.time() - t0)
        log.append(r)
        if va > best['val']:
            best = dict(val=va, epoch=ep, test_acc=ta, test_loss=tl, val_loss=vl, svals=[float(x) for x in s])
        if ep % (args.eval_every * 10) == 0 or ep == args.epochs:
            json.dump(dict(args=vars(args), best=best, log=log), open(args.out, 'w'))
            print(f"ep {ep} train {tot/Xt.shape[0]:.4f} val {va:.4f} test {ta:.4f} smax {r['smax']:.5f} smed {r['smed']:.4f} t {time.time()-t0:.0f}s", flush=True)
with torch.no_grad():
    s_final = [float(x) for x in torch.linalg.svdvals(model.W().detach().double().cpu())]
json.dump(dict(args=vars(args), best=best, log=log, svals_final=s_final, done=True), open(args.out, 'w'))
print('DONE', best, flush=True)
