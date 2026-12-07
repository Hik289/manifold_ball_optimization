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
        print(f'{name}: MobiusAdam run not finished'); ok = False; continue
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
print('ALL CLAIMS HOLD' if ok else 'SOME CLAIMS FAIL')
