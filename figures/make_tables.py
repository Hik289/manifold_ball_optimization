"""Results table (LaTeX rows) from the raw JSON results; each method uses its better step size by validation."""
import json, os, glob
from paths import results_path
SEQ = [('psmnist', 'pMNIST'), ('smnist', 'sMNIST'), ('psfmnist', 'pFMNIST'), ('scifar', 'sCIFAR')]
UCR = [('FordA', 'FordA'), ('UWaveGestureLibraryAll', 'UWave'), ('HandOutlines', 'Hands'), ('StarLightCurves', 'StarLight'), ('MixedShapesRegularTrain', 'Shapes')]
METHODS = [('adam', 'Unconstrained Adam'), ('proj', 'Projected Adam'), ('sn', 'Spectral normalization'),
           ('chart', 'Fixed exponential chart'), ('ours_noT', '\\ours{} (ours)')]
def best_run(group, task, method):
    best = None
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f)); b = r['best']
        if 'test_acc' not in b: continue
        cand = (b['val'], 100 * b['test_acc'], r.get('done', False), r['args']['lr'], b['epoch'], r['log'][-1]['epoch'])
        if best is None or cand[0] > best[0]: best = cand
    return best
def collect():
    out = {}
    for g, tasks in (('seq', SEQ), ('ucr', UCR)):
        for t, name in tasks:
            for m, _ in METHODS:
                out[(t, m)] = best_run(g, t, m)
    return out
if __name__ == '__main__':
    res = collect()
    for g, tasks in (('seq', SEQ), ('ucr', UCR)):
        for t, name in tasks:
            row = []
            for m, _ in METHODS:
                v = res[(t, m)]
                row.append('   -    ' if v is None else f"{v[1]:5.2f}{'' if v[2] else '*'}(lr{v[3]:.0e},e{v[4]}/{v[5]})")
            base = [res[(t, m)][1] for m, _ in METHODS[:-1] if res[(t, m)]]
            o = res[(t, 'ours_noT')]
            gain = '' if (o is None or not base) else f'  gain {o[1]-max(base):+.2f}'
            print(f'{name:9s}', ' | '.join(row), gain)
