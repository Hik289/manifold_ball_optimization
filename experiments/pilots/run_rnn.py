"""Contractive recurrent networks on long-memory tasks (copy, adding, (p)sMNIST)."""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mbopt import (CorrelationAdam, BallRSGD, project_spectral, spectral_soft, exp_chart,
                   orthogonal_exp, log0, radius0)

ap = argparse.ArgumentParser()
ap.add_argument('--task', required=True, choices=['copy', 'adding', 'smnist', 'pmnist'])
ap.add_argument('--T', type=int, default=100)
ap.add_argument('--method', required=True)
ap.add_argument('--lr', type=float, required=True)
ap.add_argument('--lr_other', type=float, default=1e-3)
ap.add_argument('--hidden', type=int, default=128)
ap.add_argument('--epochs', type=int, default=2000)
ap.add_argument('--ntrain', type=int, default=2560)
ap.add_argument('--nval', type=int, default=1024)
ap.add_argument('--ntest', type=int, default=2048)
ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--clip', type=float, default=1.0)
ap.add_argument('--init_scale', type=float, default=0.9)
ap.add_argument('--cap', type=float, default=1 - 1e-4)
ap.add_argument('--eval_every', type=int, default=10)
ap.add_argument('--out', required=True)
ap.add_argument('--device', default='cuda')
ap.add_argument('--data_root', default='data')
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--cell', default='linear', choices=['linear', 'tanh'])
ap.add_argument('--readout', type=int, default=256)
args = ap.parse_args()
torch.set_num_threads(args.threads)
dev = torch.device(args.device)
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

# ------------------------------------------------------------------ data
def gen_copy(n, T, g):
    L = T + 20
    sym = torch.randint(1, 9, (n, 10), generator=g)
    x = torch.zeros(n, L, dtype=torch.long)
    x[:, :10] = sym
    x[:, T + 9] = 9
    y = torch.zeros(n, L, dtype=torch.long)
    y[:, -10:] = sym
    return F.one_hot(x, 10).float(), y

def gen_adding(n, T, g):
    vals = torch.rand(n, T, generator=g)
    mark = torch.zeros(n, T)
    i1 = torch.randint(0, T // 2, (n,), generator=g)
    i2 = torch.randint(T // 2, T, (n,), generator=g)
    mark[torch.arange(n), i1] = 1
    mark[torch.arange(n), i2] = 1
    x = torch.stack([vals, mark], -1)
    y = (vals * mark).sum(1, keepdim=True)
    return x, y

def load_mnist(perm):
    import torchvision
    root = os.path.join(args.data_root, 'mnist')
    tr = torchvision.datasets.MNIST(root, train=True, download=True)
    te = torchvision.datasets.MNIST(root, train=False, download=True)
    Xtr = tr.data.reshape(-1, 784).float() / 255.
    Xte = te.data.reshape(-1, 784).float() / 255.
    mu, sd = Xtr.mean(), Xtr.std()
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    g = torch.Generator().manual_seed(1234)
    if perm:
        pi = torch.randperm(784, generator=g)
        Xtr = Xtr[:, pi]; Xte = Xte[:, pi]
    idx = torch.randperm(Xtr.shape[0], generator=g)
    tri, vai = idx[:args.ntrain], idx[args.ntrain:args.ntrain + args.nval]
    return (Xtr[tri, :, None], tr.targets[tri]), (Xtr[vai, :, None], tr.targets[vai]), \
           (Xte[:args.ntest, :, None], te.targets[:args.ntest])

g = torch.Generator().manual_seed(20261206)
if args.task == 'copy':
    gen = lambda n: gen_copy(n, args.T, g)
    train, val, test = gen(args.ntrain), gen(args.nval), gen(args.ntest)
    din, dout, per_step = 10, 9, True
elif args.task == 'adding':
    gen = lambda n: gen_adding(n, args.T, g)
    train, val, test = gen(args.ntrain), gen(args.nval), gen(args.ntest)
    din, dout, per_step = 2, 1, False
else:
    train, val, test = load_mnist(args.task == 'pmnist')
    din, dout, per_step = 1, 10, False

# ------------------------------------------------------------------ model
def rand_orth(n, gen):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))

class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        H = args.hidden
        gi = torch.Generator().manual_seed(7)
        Q = rand_orth(H, gi)
        W0 = (args.init_scale * Q)
        self.inp = nn.Linear(din, H)
        if args.cell == 'linear':
            self.out = nn.Sequential(nn.Linear(H + din, args.readout), nn.GELU(), nn.Linear(args.readout, dout))
        else:
            self.out = nn.Linear(H, dout)
        m = args.method
        if m in ('chart',):
            self.V = nn.Parameter(log0(W0).float())
        elif m == 'orth':
            # skew S with expm(S - S^T) = Q (use matrix log of orthogonal Q via Schur is costly; use Cayley-free init)
            A = torch.from_numpy(np.real(__import__('scipy.linalg', fromlist=['logm']).logm(Q.numpy()))).float()
            self.S = nn.Parameter(0.5 * A)
        else:
            self.Wr = nn.Parameter(W0.float())

    def W(self):
        m = args.method
        if m == 'chart': return exp_chart(self.V.cpu()).to(self.V.device)
        if m == 'orth': return orthogonal_exp(self.S)
        if m == 'sn': return spectral_soft(self.Wr.cpu().double(), args.cap).float().to(self.Wr.device)
        return self.Wr

    def forward(self, x):
        W = self.W()
        u = self.inp(x)
        h = torch.zeros(x.shape[0], args.hidden, device=x.device)
        hs = []
        lin = args.cell == 'linear'
        for t in range(x.shape[1]):
            h = (u[:, t] + h @ W.mT) if lin else torch.tanh(u[:, t] + h @ W.mT)
            if per_step: hs.append(h)
        if per_step:
            Hs = torch.stack(hs, 1)
            return self.out(torch.cat([Hs, x], -1) if lin else Hs)
        return self.out(torch.cat([h, x[:, -1]], -1) if lin else h)

model = RNN().to(dev)
rec = [p for n_, p in model.named_parameters() if n_ in ('Wr', 'V', 'S')]
oth = [p for n_, p in model.named_parameters() if n_ not in ('Wr', 'V', 'S')]
m = args.method
if m in ('ours', 'ours_elem', 'ours_noT'):
    opt_rec = CorrelationAdam(rec, lr=args.lr, radius=1.0,
                         second='elem' if m == 'ours_elem' else 'scalar',
                         transport=(m != 'ours_noT'), compute_device=torch.device('cpu'))
elif m == 'rsgd':
    opt_rec = BallRSGD(rec, lr=args.lr, momentum=0.9)
else:
    opt_rec = torch.optim.Adam(rec, lr=args.lr)
opt_oth = torch.optim.Adam(oth, lr=args.lr_other)

def loss_and_metric(out, y):
    if args.task == 'copy':
        l = F.cross_entropy(out.reshape(-1, dout), y.reshape(-1))
        acc = (out[:, -10:].argmax(-1) == y[:, -10:]).float().mean()
        return l, acc
    if args.task == 'adding':
        l = F.mse_loss(out, y)
        return l, l
    l = F.cross_entropy(out, y)
    return l, (out.argmax(-1) == y).float().mean()

@torch.no_grad()
def evaluate(data):
    X, Y = data
    tl, tm, n = 0., 0., 0
    for i in range(0, X.shape[0], 512):
        xb, yb = X[i:i + 512].to(dev), Y[i:i + 512].to(dev)
        out = model(xb)
        l, met = loss_and_metric(out, yb)
        tl += l.item() * xb.shape[0]; tm += met.item() * xb.shape[0]; n += xb.shape[0]
    return tl / n, tm / n

@torch.no_grad()
def wstats():
    W = model.W().detach().double().cpu()
    s = torch.linalg.svdvals(W)
    ev = torch.linalg.eigvals(W).abs()
    return dict(smax=s.max().item(), smean=s.mean().item(), rho=ev.max().item(),
                radius=radius0(W.clamp(-1, 1) if s.max() < 1 else W / (s.max() + 1e-9) * 0.999999).item(),
                tau_max=(1 / (1 - min(s.max().item(), 1 - 1e-12))))

Xtr, Ytr = train
N = Xtr.shape[0]
log = []
t0 = time.time()
best = dict(val=float('inf'))
gshuf = torch.Generator().manual_seed(99)
for ep in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(N, generator=gshuf)
    tot, cnt, bad = 0., 0, False
    for i in range(0, N, args.batch):
        idx = perm[i:i + args.batch]
        xb, yb = Xtr[idx].to(dev), Ytr[idx].to(dev)
        out = model(xb)
        l, _ = loss_and_metric(out, yb)
        if not torch.isfinite(l):
            bad = True; break
        opt_rec.zero_grad(set_to_none=True); opt_oth.zero_grad(set_to_none=True)
        l.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.clip)
        opt_rec.step(); opt_oth.step()
        if m == 'proj':
            for p in rec: project_spectral(p, args.cap)
        tot += l.item() * xb.shape[0]; cnt += xb.shape[0]
    if bad:
        log.append(dict(epoch=ep, diverged=True)); break
    if ep % args.eval_every == 0 or ep == 1 or ep == args.epochs:
        vl, vm = evaluate(val)
        tl, tm = evaluate(test)
        rec_ = dict(epoch=ep, train=tot / cnt, val_loss=vl, val_metric=vm, test_loss=tl,
                    test_metric=tm, time=time.time() - t0, **wstats())
        log.append(rec_)
        key = vl
        if key < best['val']:
            best = dict(val=vl, epoch=ep, test_loss=tl, test_metric=tm, val_metric=vm)
        if ep % (args.eval_every * 10) == 0 or ep == args.epochs:
            json.dump(dict(args=vars(args), best=best, log=log), open(args.out, 'w'))
            print(f"ep {ep} train {tot/cnt:.4g} val {vl:.4g} test {tl:.4g}/{tm:.4g} smax {rec_['smax']:.5f} t {time.time()-t0:.0f}s", flush=True)
json.dump(dict(args=vars(args), best=best, log=log, done=True), open(args.out, 'w'))
print('DONE', best, flush=True)
