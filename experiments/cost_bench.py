"""Per-step time of the weight update for every compared method, on one CPU thread, against the size n of an
n x n recurrent weight. Writes results/cost_bench.json."""
import json, os, sys, time
import torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from mbopt.optim import CorrelationAdam, project_spectral, spectral_soft, exp_chart  # noqa: E402
torch.set_num_threads(1)
torch.manual_seed(0)

def bench(fn, reps):
    for _ in range(3): fn()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return 1e3 * (time.perf_counter() - t0) / reps

out = {}
for n in [64, 128, 256, 512]:
    reps = 200 if n <= 128 else (40 if n == 256 else 10)
    q, _ = torch.linalg.qr(torch.randn(n, n)); W0 = 0.9 * q
    res = {}
    # unconstrained Adam on W
    p = torch.nn.Parameter(W0.clone().float()); opt = torch.optim.Adam([p], lr=1e-3)
    def f_adam():
        p.grad = torch.randn_like(p); opt.step()
    res['adam'] = bench(f_adam, reps)
    # projected Adam: Adam step, then clip the singular values
    p2 = torch.nn.Parameter(W0.clone().float()); opt2 = torch.optim.Adam([p2], lr=1e-3)
    def f_proj():
        p2.grad = torch.randn_like(p2); opt2.step(); project_spectral(p2, 1 - 1e-6)
    res['proj'] = bench(f_proj, reps)
    # spectral normalization: Adam step on V plus the map V -> V min(1, c / sigma_1(V)) used by the model
    p3 = torch.nn.Parameter(W0.clone().float()); opt3 = torch.optim.Adam([p3], lr=1e-3)
    def f_sn():
        p3.grad = torch.randn_like(p3); opt3.step(); spectral_soft(p3.detach().double(), 1 - 1e-6)
    res['sn'] = bench(f_sn, reps)
    # fixed exponential chart: Adam step on V plus the map V -> Exp_0(V) and its backward pass
    p4 = torch.nn.Parameter(W0.clone().float() * 0.5); opt4 = torch.optim.Adam([p4], lr=1e-3)
    def f_chart():
        W = exp_chart(p4); W.backward(torch.randn_like(W)); opt4.step(); opt4.zero_grad()
    res['chart'] = bench(f_chart, reps)
    # CorrelationAdam: chart gradient, moments, exact geodesic step, Moebius addition (two SVDs), float64 on the CPU
    p5 = torch.nn.Parameter(W0.clone().float()); opt5 = CorrelationAdam([p5], lr=1e-2, transport=False, compute_device=torch.device('cpu'))
    def f_ours():
        p5.grad = 1e-2 * torch.randn_like(p5); opt5.step()
    res['ours'] = bench(f_ours, reps)
    out[n] = res
    print(n, {k: round(v, 3) for k, v in res.items()}, flush=True)
json.dump(out, open(os.path.join(ROOT, 'results', 'cost_bench.json'), 'w'), indent=1)
