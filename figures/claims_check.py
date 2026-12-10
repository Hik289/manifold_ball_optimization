"""Check the data-dependent sentences of Section 5 against the final results."""
import glob, json, os
import numpy as np
from paths import results_path

BENCH = [('seq', 'smnist', 'sMNIST'), ('seq', 'psmnist', 'pMNIST'), ('seq', 'psfmnist', 'pFMNIST'),
         ('seq', 'scifar', 'sCIFAR'), ('ucr', 'UWaveGestureLibraryAll', 'UWave')]
METHODS = ['adam', 'proj', 'sn', 'chart', 'ours_noT']


def runs(g, t, m):
    out = []
    for f in glob.glob(results_path(g, f'{t}_{m}_[0-9]*.json')):
        r = json.load(open(f))
        if r.get('done') and 'val' in r['best']: out.append(r)
    return out


def best(g, t, m):
    rs = runs(g, t, m)
    return max(rs, key=lambda r: r['best']['val']) if rs else None


def smooth(y, k=9):
    y = np.asarray(y, float); return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])


ok = True
for g, t, name in BENCH:
    rs = {m: best(g, t, m) for m in METHODS}
    if rs['ours_noT'] is None:
        print(f'{name}: CorrelationAdam run not finished'); ok = False; continue
    acc = {m: (round(100 * r['best']['test_acc'], 2) if r else None) for m, r in rs.items()}
    bl = max(v for m, v in acc.items() if m != 'ours_noT' and v is not None)
    red = 100 * ((100 - bl) - (100 - acc['ours_noT'])) / (100 - bl)
    missing = [m for m in METHODS if acc[m] is None]
    print(f'{name}: ours {acc["ours_noT"]:.2f} best baseline {bl:.2f} reduction {red:.1f}%  missing {missing}')
    if acc['ours_noT'] <= bl: print('   !! ours is not the most accurate'); ok = False
    if red <= 3: print('   !! reduction not above 3%'); ok = False
    # the gap to projected Adam and spectral normalization after epoch 100 on the smoothed validation curves
    o = rs['ours_noT']; eo = np.array([x['epoch'] for x in o['log']]); vo = smooth([x['val_acc'] for x in o['log']])
    for m in ['proj', 'sn']:
        r = rs[m]
        if r is None: continue
        em = np.array([x['epoch'] for x in r['log']]); vm = smooth([x['val_acc'] for x in r['log']])
        common = np.intersect1d(eo[eo >= 100], em)
        a = vo[np.isin(eo, common)]; b = vm[np.isin(em, common)]
        frac = float(np.mean(a > b)) if len(common) else float('nan')
        print(f'   gap to {m} after epoch 100: ours ahead at {100 * frac:.0f}% of evaluations')
        if frac < 1: ok = False
    # capped chart control
    cap = runs(g, t, 'chart_cap')
    if cap:
        c = max(cap, key=lambda r: r['best']['val'])
        print(f'   capped chart {100 * c["best"]["test_acc"]:.2f} (uncapped {acc["chart"]})')
# speed and end of training (Section 5.2): epochs until each run first reaches the best validation accuracy of the
# best baseline (by Table 2), and the mean test accuracy over the last ten evaluations (the last 100 epochs)
first_o, first_b, margins = [], [], []
for g, t, name in BENCH:
    rs = {m: best(g, t, m) for m in METHODS}
    acc = {m: round(100 * r['best']['test_acc'], 2) for m, r in rs.items() if r}
    bb = max((m for m in acc if m != 'ours_noT'), key=lambda m: acc[m])
    target = max(x['val_acc'] for x in rs[bb]['log'])
    first_o.append(next(x['epoch'] for x in rs['ours_noT']['log'] if x['val_acc'] >= target))
    first_b.append(next(x['epoch'] for x in rs[bb]['log'] if x['val_acc'] >= target))
    last = {m: 100 * np.mean([x['test_acc'] for x in r['log'][-10:]]) for m, r in rs.items() if r}
    margins.append(last['ours_noT'] - max(v for m, v in last.items() if m != 'ours_noT'))
print(f'speed: ours reaches the best baseline\'s best validation accuracy after {first_o} epochs, that baseline after {first_b}')
print(f'last 100 epochs: ours ahead by {["%.2f" % v for v in margins]} points')
if (min(first_o), max(first_o), min(first_b), max(first_b)) != (10, 160, 40, 1760): ok = False; print('   !! speed range changed')
if min(margins) <= 0 or round(min(margins), 2) != 0.35 or round(max(margins)) != 16: ok = False; print('   !! margins changed')
# teachers (Section 5.1): step-size grid for real modes at tau = 1e3 (Figure 3c), and the cost exponent
# of CorrelationAdam beyond tau = 300 (Figure 3d)
import math
sweep, hits = {}, {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    if a['kind'] != 'normal': continue
    sweep[(float(a['tau']), a['method'], a['lr'])] = abs(r['final']) if math.isfinite(r['final']) else math.inf
    h = r['hits'].get('0.001')
    if h is not None:
        k = (float(a['tau']), a['method']); hits[k] = min(hits.get(k, h), h)
ours = [v for (t, m, lr), v in sweep.items() if t == 1000.0 and m == 'ours_noT']
base = [v for (t, m, lr), v in sweep.items() if t == 1000.0 and m in ('proj', 'sn', 'chart')]
print(f'tau=1e3 step-size grid: ours at most {max(ours):.2e}, baselines at least {min(base):.3f}')
if len(ours) != 5 or max(ours) > 1.05e-3 or min(base) <= 0.05: ok = False; print('   !! step-size claim changed')
ts = [300.0, 1000.0, 3000.0, 10000.0]
slope = np.polyfit(np.log([t for t in ts]), np.log([hits[(t, 'ours_noT')] for t in ts]), 1)[0]
print(f'steps to 1e-3 beyond tau=300 grow like tau^{slope:.2f}')
if not 0.7 <= slope <= 0.9: ok = False; print('   !! cost exponent changed')
print('ALL CLAIMS HOLD' if ok else 'SOME CLAIMS FAIL')
