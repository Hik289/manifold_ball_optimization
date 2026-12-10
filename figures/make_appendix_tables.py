"""Rows of the appendix tables: every teacher result behind Figure 3, every sequence run behind Table 2, and the
per-step cost of the update. Writes figures/out/tables/{teacher_rows,runs_rows,chartcap_rows,cost_rows}.tex."""
import glob, json, math, os
from paths import results_path, TABLES

OUT = TABLES


def sci(x):
    """Same rule as Table 3: two significant digits as a decimal from 0.01 on, a one-digit mantissa below."""
    if x != x: return 'n/a'
    if x >= 0.01:
        d = max(0, 1 - int(math.floor(math.log10(x))))
        return f'${x:.{d}f}$'
    e = int(math.floor(math.log10(x))); c = round(x / 10 ** e)
    if c >= 10: c, e = 1, e + 1
    return f'$10^{{{e}}}$' if c == 1 else f'${c}{{\\cdot}}10^{{{e}}}$'


def tau_tex(t):
    e = int(math.floor(math.log10(t))); c = round(t / 10 ** e)
    return f'${int(t)}$' if t < 100 else (f'$10^{{{e}}}$' if c == 1 else f'${c}{{\\cdot}}10^{{{e}}}$')


# ---- teachers: best final relative error over the step-size grid, per method, timescale and mode type
best = {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    fin = abs(r['final']) if r['final'] == r['final'] else 1.0
    k = (a['kind'], float(a['tau']), a['method'])
    if k not in best or fin < best[k]: best[k] = fin
taus = sorted(set(k[1] for k in best if k[0] in ('normal', 'rotation')))
meth = ['proj', 'sn', 'chart', 'ours_noT']
rows = []
for i, t in enumerate(taus):
    cells = []
    for kind in ['normal', 'rotation']:
        vals = [min(best.get((kind, t, m), 1.0), 1.0) for m in meth]
        lo = min(vals)
        for m, v in zip(meth, vals):
            s = sci(v)
            if v == lo and m == 'ours_noT': s = '\\cellcolor{oursbg}' + s.replace('$', '$\\mathbf{', 1)[:-1] + '}$'
            elif m == 'ours_noT': s = '\\cellcolor{oursbg}' + s
            cells.append(s)
    z = '\\rowcolor{zebrabg}' if i % 2 else '\\rowcolor{otherbg}'
    rows.append(f'{z}{tau_tex(t)} & ' + ' & '.join(cells) + '\\\\')
open(os.path.join(OUT, 'teacher_rows.tex'), 'w').write('\n'.join(rows) + '\n')

# ---- sequence benchmarks: every run behind Table 2
BENCH = [('seq', 'smnist', 'sMNIST'), ('seq', 'psmnist', 'pMNIST'), ('seq', 'psfmnist', 'pFMNIST'),
         ('seq', 'scifar', 'sCIFAR'), ('ucr', 'UWaveGestureLibraryAll', 'UWave')]
NAMES = [('adam', 'Unconstrained Adam'), ('proj', 'Projected Adam'), ('sn', 'Spectral normalization'),
         ('chart', 'Fixed exponential chart'), ('ours_noT', '\\our{}')]


def runs(group, task, method):
    out = []
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f))
        if 'val' not in r['best']: continue
        lr = r['args']['lr']; log = r['log']
        out.append(dict(lr=lr, val=100 * r['best']['val'], test=100 * r['best']['test_acc'], epoch=r['best']['epoch'],
                        hours=log[-1]['time'] / 3600, last=log[-1]['epoch'], done=r.get('done', False)))
    return [o for o in out if o['done']] or ([dict(running=True)] if out else [])


def lr_tex(lr):
    e = int(math.floor(math.log10(lr) + 1e-9)); c = lr / 10 ** e
    return f'$10^{{{e}}}$' if abs(c - 1) < 1e-9 else f'${c:g}{{\\cdot}}10^{{{e}}}$'


rows = []
for g, task, label in BENCH:
    block = []
    for m, name in NAMES:
        rs = runs(g, task, m)
        pre = '\\rowcolor{oursbg}' if m == 'ours_noT' else '\\rowcolor{otherbg}'
        if rs and rs[0].get('running'):
            block.append(f'{pre} & {name} & \\multicolumn{{5}}{{c}}{{\\emph{{running}}}}\\\\'); continue
        if not rs:
            log = results_path(g, f'{task}_{m}_1e-3.log')
            # the run stopped when the SVD at an evaluation met non-finite weights, before its first JSON dump at
            # epoch 100 (10 x eval_every); figures/make_app_replicates.py checks this for every such log
            if os.path.exists(log) and 'non-finite' in open(log).read():
                block.append(f'{pre} & {name} & $10^{{-3}}$ & \\multicolumn{{4}}{{c}}{{\\emph{{non-finite weights within 100 epochs}}}}\\\\')
            else:
                block.append(f'{pre} & {name} & \\multicolumn{{5}}{{c}}{{\\emph{{running}}}}\\\\')
            continue
        b = max(rs, key=lambda r: r['val'])
        other = sorted((r for r in rs if r is not b), key=lambda r: r['lr'])
        lr = lr_tex(b['lr']) + (' (' + ', '.join(lr_tex(r['lr']) for r in other) + ')' if other else '')
        block.append(f'{pre} & {name} & {lr} & ${b["epoch"]}$ & ${b["val"]:.2f}$ & ${b["test"]:.2f}$ & ${b["hours"]:.1f}$\\\\')
    # benchmark name on the last row of the block, spanning upwards, so row colors do not cover it
    block[-1] = block[-1].replace(' & ', f' \\multirow{{-{len(NAMES)}}}{{*}}{{{label}}} & ', 1)
    rows += block + ['\\midrule']
rows = rows[:-1]
open(os.path.join(OUT, 'runs_rows.tex'), 'w').write('\n'.join(rows) + '\n')

# ---- control: fixed chart with the cap of CorrelationAdam
CAP = [('seq', 'smnist', 'sMNIST', '1e-2'), ('seq', 'psmnist', 'pMNIST', '1e-2'), ('seq', 'psfmnist', 'pFMNIST', '1e-2'),
       ('ucr', 'UWaveGestureLibraryAll', 'UWave', '1e-3')]
rows = []
for i, (g, task, label, lr) in enumerate(CAP):
    def test_of(method, lr_=None):
        rs = runs(g, task, method)
        if not rs or rs[0].get('running'): return None
        if lr_ is not None:
            rs = [r for r in rs if abs(r['lr'] - float(lr_)) < 1e-12] or rs
        return max(rs, key=lambda r: r['val'])['test']
    a, c, o = test_of('chart', lr), test_of('chart_cap'), test_of('ours_noT')
    fmt = lambda v: '\\emph{running}' if v is None else f'${v:.2f}$'
    z = '\\rowcolor{zebrabg}' if i % 2 else '\\rowcolor{otherbg}'
    rows.append(f'{z}{label} & {lr_tex(float(lr))} & {fmt(a)} & {fmt(c)} & \\cellcolor{{oursbg}}{fmt(o)}\\\\')
    if None not in (a, c, o):
        print(f'cap control {label}: uncapped - capped {a - c:.2f}, ours - capped {o - c:.2f}')
open(os.path.join(OUT, 'chartcap_rows.tex'), 'w').write('\n'.join(rows) + '\n')

# ---- per-step cost of the weight update, in milliseconds to two significant digits
def sig2(x):
    d = max(0, 1 - int(math.floor(math.log10(x))))
    return f'{x:.{d}f}'


cost = json.load(open(results_path('cost_bench.json')))
rows = []
for i, (m, name) in enumerate([('adam', 'Unconstrained Adam'), ('proj', 'Projected Adam'), ('sn', 'Spectral normalization'),
                               ('chart', 'Fixed exponential chart'), ('ours', '\\our{}')]):
    pre = '\\rowcolor{oursbg}' if m == 'ours' else ('\\rowcolor{zebrabg}' if i % 2 else '\\rowcolor{otherbg}')
    rows.append(f'{pre}{name} & ' + ' & '.join(f'${sig2(cost[n][m])}$' for n in ['64', '128', '256', '512']) + '\\\\')
open(os.path.join(OUT, 'cost_rows.tex'), 'w').write('\n'.join(rows) + '\n')

