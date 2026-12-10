"""Dense linear state-space encoders with a contractive transition matrix:
(1) multivariate long-horizon forecasting on ETT, (2) teacher-student system identification."""
import argparse, json, os, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mbopt import CorrelationAdam, project_spectral, spectral_soft, exp_chart, log0, radius0, orthogonal_exp

ap = argparse.ArgumentParser()
ap.add_argument('--task', required=True)            # ett_ETTh1, sysid_normal, sysid_nonnormal
ap.add_argument('--method', required=True)
ap.add_argument('--lr', type=float, required=True)
ap.add_argument('--lr_other', type=float, default=1e-3)
ap.add_argument('--hidden', type=int, default=64)
ap.add_argument('--epochs', type=int, default=2000)
ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--lookback', type=int, default=336)
ap.add_argument('--horizon', type=int, default=96)
ap.add_argument('--init_scale', type=float, default=0.5)
ap.add_argument('--cap', type=float, default=1 - 1e-4)
ap.add_argument('--clip', type=float, default=1.0)
ap.add_argument('--eval_every', type=int, default=10)
ap.add_argument('--max_train_batches', type=int, default=0)
ap.add_argument('--out', required=True)
ap.add_argument('--device', default='cuda')
ap.add_argument('--data_root', default='data')
ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--head', default='linear', choices=['linear', 'mlp'])
ap.add_argument('--revin', type=int, default=1)
ap.add_argument('--wd', type=float, default=0.0)
args = ap.parse_args()
torch.set_num_threads(args.threads)
dev = torch.device(args.device)

# ------------------------------------------------------------------ data
if args.task.startswith('ett_'):
    import pandas as pd
    name = args.task.split('_')[1]
    df = pd.read_csv(os.path.join(args.data_root, 'ett', name + '.csv'))
    data = df.values[:, 1:].astype(np.float32)
    if name.startswith('ETTh'):
        b = [0, 12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    else:
        b = [0, 12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    tr = data[b[0]:b[1]]
    mu, sd = tr.mean(0), tr.std(0) + 1e-8
    data = (data - mu) / sd
    L, H = args.lookback, args.horizon
    def windows(lo, hi):
        lo = max(lo - L, 0)
        seg = torch.from_numpy(data[lo:hi])
        idx = torch.arange(0, seg.shape[0] - L - H + 1)
        return seg, idx
    splits = {'train': windows(b[0], b[1]), 'val': windows(b[1], b[2]), 'test': windows(b[2], b[3])}
    din = dout = data.shape[1]
    def get_batch(split, idx):
        seg, _ = splits[split]
        x = torch.stack([seg[i:i + L] for i in idx.tolist()])
        y = torch.stack([seg[i + L:i + L + H] for i in idx.tolist()])
        return x, y
    ntr = splits['train'][1].numel()
else:
    # teacher-student identification of a stable linear system with long memories
    g = torch.Generator().manual_seed(20261206)
    n_t = 32; din = dout = 4; T_seq = 512
    tau = torch.logspace(0.3, 3.0, n_t, dtype=torch.float64)
    lam = 1 - 1 / tau
    Q, _ = torch.linalg.qr(torch.randn(n_t, n_t, generator=g, dtype=torch.float64))
    if args.task == 'sysid_normal':
        Wt = (Q * lam) @ Q.T
    else:
        Q2, _ = torch.linalg.qr(torch.randn(n_t, n_t, generator=g, dtype=torch.float64))
        Wt = (Q * lam) @ Q2.T
    Bt = torch.randn(n_t, din, generator=g, dtype=torch.float64) / math.sqrt(din)
    Ct = torch.randn(dout, n_t, generator=g, dtype=torch.float64) / math.sqrt(n_t)
    def simulate(n):
        x = torch.randn(n, T_seq, din, generator=g, dtype=torch.float64)
        h = torch.zeros(n, n_t, dtype=torch.float64); ys = []
        for t in range(T_seq):
            h = h @ Wt.T + x[:, t] @ Bt.T
            ys.append(h @ Ct.T)
        y = torch.stack(ys, 1)
        y = y + 0.05 * torch.randn(y.shape, generator=g, dtype=torch.float64)
        return x.float(), y.float()
    Xtr, Ytr = simulate(1024); Xva, Yva = simulate(256); Xte, Yte = simulate(512)
    splits = {'train': (Xtr, Ytr), 'val': (Xva, Yva), 'test': (Xte, Yte)}
    ntr = Xtr.shape[0]
    def get_batch(split, idx):
        X, Y = splits[split]
        return X[idx], Y[idx]

# ------------------------------------------------------------------ model
class SSM(nn.Module):
    def __init__(self):
        super().__init__()
        Hd = args.hidden
        gi = torch.Generator().manual_seed(7)
        q, r = torch.linalg.qr(torch.randn(Hd, Hd, generator=gi, dtype=torch.float64))
        W0 = args.init_scale * (q * torch.sign(torch.diagonal(r)))
        self.inp = nn.Linear(din, Hd)
        m = args.method
        if m == 'chart': self.V = nn.Parameter(log0(W0).float())
        elif m == 'orth':
            import scipy.linalg
            self.S = nn.Parameter(0.5 * torch.from_numpy(np.real(scipy.linalg.logm((q * torch.sign(torch.diagonal(r))).numpy()))).float())
        else: self.Wr = nn.Parameter(W0.float())
        if args.task.startswith('ett_'):
            if args.head == 'mlp':
                self.head = nn.Sequential(nn.Linear(Hd + din, 256), nn.GELU(), nn.Linear(256, args.horizon * dout))
            else:
                self.head = nn.Linear(Hd + din, args.horizon * dout)
        else:
            self.head = nn.Linear(Hd, dout)

    def W(self):
        m = args.method
        if m == 'chart': return exp_chart(self.V.cpu()).to(self.V.device)
        if m == 'orth': return orthogonal_exp(self.S)
        if m == 'sn': return spectral_soft(self.Wr.cpu().double(), args.cap).float().to(self.Wr.device)
        return self.Wr

    def forward(self, x):
        W = self.W(); u = self.inp(x)
        h = torch.zeros(x.shape[0], args.hidden, device=x.device)
        if args.task.startswith('ett_'):
            for t in range(x.shape[1]):
                h = u[:, t] + h @ W.mT
            out = self.head(torch.cat([h, x[:, -1]], -1))
            return out.view(x.shape[0], args.horizon, dout)
        hs = []
        for t in range(x.shape[1]):
            h = u[:, t] + h @ W.mT
            hs.append(h)
        return self.head(torch.stack(hs, 1))

class RevIN(nn.Module):
    def __init__(self, core):
        super().__init__(); self.core = core
    def W(self): return self.core.W()
    def forward(self, x):
        if not (args.task.startswith('ett_') and args.revin):
            return self.core(x)
        mu = x.mean(1, keepdim=True); sd = x.std(1, keepdim=True) + 1e-5
        return self.core((x - mu) / sd) * sd + mu

model = RevIN(SSM()).to(dev)
rec = [p for n_, p in model.named_parameters() if n_.split('.')[-1] in ('Wr', 'V', 'S')]
oth = [p for n_, p in model.named_parameters() if n_.split('.')[-1] not in ('Wr', 'V', 'S')]
m = args.method
if m in ('ours', 'ours_elem', 'ours_noT'):
    opt_rec = CorrelationAdam(rec, lr=args.lr, radius=1.0, second='elem' if m == 'ours_elem' else 'scalar',
                         transport=(m != 'ours_noT'), compute_device=torch.device('cpu'))
else:
    opt_rec = torch.optim.Adam(rec, lr=args.lr)
opt_oth = torch.optim.AdamW(oth, lr=args.lr_other, weight_decay=args.wd)

def loss_fn(out, y):
    if args.task.startswith('sysid'):
        return F.mse_loss(out[:, 64:], y[:, 64:])
    return F.mse_loss(out, y)

@torch.no_grad()
def evaluate(split):
    model.eval()
    if args.task.startswith('ett_'):
        idx_all = splits[split][1]
    else:
        idx_all = torch.arange(splits[split][0].shape[0])
    tot, mae, n = 0., 0., 0
    for i in range(0, idx_all.numel(), 512):
        idx = idx_all[i:i + 512]
        x, y = get_batch(split, idx)
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        if args.task.startswith('sysid'):
            out, y = out[:, 64:], y[:, 64:]
        tot += F.mse_loss(out, y, reduction='sum').item(); mae += (out - y).abs().sum().item(); n += y.numel()
    model.train()
    return tot / n, mae / n

@torch.no_grad()
def wstats():
    W = model.W().detach().double().cpu()
    s = torch.linalg.svdvals(W); ev = torch.linalg.eigvals(W).abs()
    return dict(smax=s.max().item(), smean=s.mean().item(), rho=ev.max().item(),
                mu_mean=torch.atanh(s.clamp(max=1 - 1e-12)).mean().item())

log, best = [], dict(val=float('inf'))
t0 = time.time()
gsh = torch.Generator().manual_seed(99)
for ep in range(1, args.epochs + 1):
    model.train()
    if args.task.startswith('ett_'):
        order = splits['train'][1][torch.randperm(ntr, generator=gsh)]
    else:
        order = torch.randperm(ntr, generator=gsh)
    nb = 0; tot = 0.; cnt = 0
    for i in range(0, order.numel(), args.batch):
        idx = order[i:i + args.batch]
        x, y = get_batch('train', idx)
        x, y = x.to(dev), y.to(dev)
        out = model(x); l = loss_fn(out, y)
        opt_rec.zero_grad(set_to_none=True); opt_oth.zero_grad(set_to_none=True)
        l.backward()
        if args.clip > 0: torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.clip)
        opt_rec.step(); opt_oth.step()
        if m == 'proj':
            for p in rec: project_spectral(p, args.cap)
        tot += l.item() * idx.numel(); cnt += idx.numel(); nb += 1
        if args.max_train_batches and nb >= args.max_train_batches: break
    if ep % args.eval_every == 0 or ep == 1 or ep == args.epochs:
        vm, va = evaluate('val'); tm, ta = evaluate('test')
        r = dict(epoch=ep, train=tot / cnt, val_mse=vm, val_mae=va, test_mse=tm, test_mae=ta, time=time.time() - t0, **wstats())
        log.append(r)
        if vm < best['val']:
            best = dict(val=vm, epoch=ep, test_mse=tm, test_mae=ta, val_mae=va)
        if ep % (args.eval_every * 10) == 0 or ep == args.epochs:
            json.dump(dict(args=vars(args), best=best, log=log), open(args.out, 'w'))
            print(f"ep {ep} train {tot/cnt:.4g} val {vm:.4g} test {tm:.4g}/{ta:.4g} smax {r['smax']:.5f} t {time.time()-t0:.0f}s", flush=True)
json.dump(dict(args=vars(args), best=best, log=log, done=True), open(args.out, 'w'))
print('DONE', best, flush=True)
