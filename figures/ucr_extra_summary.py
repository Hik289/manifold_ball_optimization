"""Summary of the three further UCR series of the Limitations appendix: for every method, the finished run with the
best validation accuracy and its test accuracy; the best baseline; and whether CorrelationAdam is ahead."""
import glob, json, os
from paths import results_path
METHODS = ['proj', 'sn', 'chart', 'ours_noT']
for task in ['FordA', 'StarLightCurves', 'MixedShapesRegularTrain']:
    best = {}
    for m in METHODS:
        rs = [json.load(open(f)) for f in glob.glob(results_path('ucr', f'{task}_{m}_[0-9]*.json'))]
        rs = [r for r in rs if r.get('done') and 'val' in r['best']]
        if rs:
            r = max(rs, key=lambda r: r['best']['val']); best[m] = (round(100 * r['best']['test_acc'], 2), r['args']['lr'], round(100 * r['best']['val'], 2))
    bl = max((v for k, v in best.items() if k != 'ours_noT'), key=lambda v: v[0])
    bm = [k for k, v in best.items() if k != 'ours_noT' and v == bl][0]
    o = best.get('ours_noT')
    print(f'{task}: ours {o} | best baseline {bm} {bl} | ' + ', '.join(f'{k} {v[0]} (lr {v[1]:g}, val {v[2]})' for k, v in best.items()))
