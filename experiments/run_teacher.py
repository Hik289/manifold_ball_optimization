"""Exact population teacher-student identification of a stable linear recurrence (one configuration)."""
import argparse, json, time, math, torch
from teacher_pop import make_teacher, loss_fn, run
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument('--kind', required=True); ap.add_argument('--tau', type=float, required=True)
ap.add_argument('--method', required=True); ap.add_argument('--lr', type=float, required=True)
ap.add_argument('--n', type=int, default=16); ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--out', required=True); ap.add_argument('--threads', type=int, default=1)
a = ap.parse_args(); torch.set_num_threads(a.threads)
g = torch.Generator().manual_seed(11)
Wt = make_teacher(a.n, a.tau, a.kind, g)
t0 = time.time()
hist, hit = run(a.method, a.lr, Wt, torch.eye(a.n), torch.eye(a.n), a.steps, target=1e-3)
hits = {}
for thr in [1e-1, 1e-2, 1e-3, 1e-4]:
    hits[str(thr)] = next((k for k, x in enumerate(hist) if x == x and x < thr), None)
fin = min([x for x in hist[-20:] if x == x] or [float('nan')])
json.dump(dict(args=vars(a), final=fin, hits=hits, hist=hist[::5], time=time.time() - t0), open(a.out, 'w'))
print('DONE', a.kind, a.tau, a.method, a.lr, fin, hits, flush=True)
