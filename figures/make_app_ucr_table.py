"""Rows of the appendix table on the three further UCR series (FordA, StarLightCurves, MixedShapesRegularTrain), with
the setup of UWave. Each method at the step size with the best validation accuracy among its finished runs (the rule of
Table 2, make_results_tex.best_run); validation and test accuracy (%) at the epoch with the best validation accuracy.
HandOutlines is left out: its runs stopped at 400 or fewer of the 2000 epochs. These series are no longer reported in
the paper: the script only prints the rows and the numbers (it writes no file)."""
import glob, json, math, os
from fractions import Fraction
from paths import results_path

SERIES = [('FordA', 'FordA'), ('StarLightCurves', 'StarLightCurves'),
          ('MixedShapesRegularTrain', '\\shortstack[l]{MixedShapes\\\\RegularTrain}')]
NAMES = [('adam', 'Unconstrained Adam'), ('proj', 'Projected Adam'), ('sn', 'Spectral normalization'),
         ('chart', 'Fixed exponential chart'), ('ours_noT', '\\our{}')]
PRINT = {'adam': 'Unconstrained Adam', 'proj': 'Projected Adam', 'sn': 'Spectral normalization',
         'chart': 'Fixed exponential chart', 'ours_noT': 'CorrelationAdam'}


def runs(task, method):
    """All runs of a method on a series; finished ones are those with done=True (2000 epochs)."""
    return [json.load(open(f)) for f in glob.glob(results_path('ucr', f'{task}_{method}_[0-9]*.json'))]


def best_run(task, method):
    """Table 2 rule: among finished runs, the highest best validation accuracy (first one on a tie)."""
    best = None
    for r in runs(task, method):
        if 'test_acc' not in r['best'] or not r.get('done', False): continue
        if best is None or r['best']['val'] > best['best']['val']: best = r
    return best


def diverged(task, method):
    """The run stopped because its weights became non-finite (LinAlgError in the SVD of an evaluation) by epoch 100:
    the log prints a progress line after the evaluations of epochs 100, 200, ... and has none."""
    f = results_path('ucr', f'{task}_{method}_1e-3.log')
    if not os.path.exists(f): return False
    t = open(f).read()
    return 'non-finite' in t and not any(line.startswith('ep ') for line in t.splitlines())


def lr_tex(lr):
    e = int(math.floor(math.log10(lr) + 1e-9)); c = lr / 10 ** e
    return f'$10^{{{e}}}$' if abs(c - 1) < 1e-9 else f'${c:g}{{\\cdot}}10^{{{e}}}$'


def split_size(task, key):
    """Number of series of a split, read off the logged accuracies (correct/size): the least common denominator."""
    vals = [x[key] for m, _ in NAMES for r in runs(task, m) for x in r['log']]
    fr = [Fraction(v).limit_denominator(20000) for v in vals]
    d = math.lcm(*(f.denominator for f in fr))
    assert all(abs(v * d - round(v * d)) < 1e-6 for v in vals)
    return d


rows, summary = [], {}
for task, label in SERIES:
    # HandOutlines-style unfinished runs would be skipped by best_run; make sure none of these series has one
    assert all(r.get('done') for m, _ in NAMES for r in runs(task, m)), task
    sel = {m: best_run(task, m) for m, _ in NAMES}
    acc = {m: (round(100 * r['best']['val'], 2), round(100 * r['best']['test_acc'], 2)) for m, r in sel.items() if r}
    top_test = max(v[1] for v in acc.values())
    block = []
    for m, name in NAMES:
        pre = '\\rowcolor{oursbg}' if m == 'ours_noT' else '\\rowcolor{otherbg}'
        r = sel[m]
        if r is None:
            assert diverged(task, m) and not runs(task, m), (task, m)
            block.append(f'{pre} & {name} & $10^{{-3}}$ & \\multicolumn{{3}}{{c}}{{\\emph{{non-finite weights within 100 epochs}}}}\\\\')
            continue
        others = sorted(x['args']['lr'] for x in runs(task, m) if x['args']['lr'] != r['args']['lr'] and x.get('done'))
        lr = lr_tex(r['args']['lr']) + (' (' + ', '.join(lr_tex(x) for x in others) + ')' if others else '')
        v, t = acc[m]
        ts = f'${t:.2f}$' if abs(t - top_test) > 1e-9 else f'$\\mathbf{{{t:.2f}}}$'
        block.append(f'{pre} & {name} & {lr} & ${r["best"]["epoch"]}$ & ${v:.2f}$ & {ts}\\\\')
    block[-1] = block[-1].replace(' & ', f' \\multirow{{-{len(NAMES)}}}{{*}}{{{label}}} & ', 1)
    rows += block + ['\\midrule']
    summary[task] = (sel, acc)
rows = rows[:-1]
print('table rows (not written to any file):'); print('\n'.join(rows)); print()

# ---- numbers quoted in the text and caption
for task, (sel, acc) in summary.items():
    nv, nt = split_size(task, 'val_acc'), split_size(task, 'test_acc')
    print(f'== {task}: validation series {nv} (one series = {100 / nv:.2f} points), test series {nt}')
    for m, _ in NAMES:
        if sel[m] is None:
            print(f'   {PRINT[m]:24s} no run file; log: non-finite weights within the first 100 epochs: {diverged(task, m)}'); continue
        r = sel[m]; v, t = acc[m]
        assert r['args']['epochs'] == 2000 and r['log'][-1]['epoch'] == 2000
        print(f'   {PRINT[m]:24s} lr {r["args"]["lr"]:g}  epoch {r["best"]["epoch"]:4d}  val {v:.2f}  test {t:.2f}  '
              f'val-test {v - t:+.2f}  (runs: {", ".join("%g" % x["args"]["lr"] for x in runs(task, m))})')
    ranked_v = sorted(acc, key=lambda m: -acc[m][0]); ranked_t = sorted(acc, key=lambda m: -acc[m][1])
    o = acc['ours_noT']; bt = ranked_t[0]; bv = ranked_v[0]
    print(f'   highest validation: {PRINT[bv]} {acc[bv][0]:.2f}; highest test: {PRINT[bt]} {acc[bt][1]:.2f}')
    print(f'   CorrelationAdam: rank {ranked_v.index("ours_noT") + 1} of {len(acc)} on validation, '
          f'rank {ranked_t.index("ours_noT") + 1} of {len(acc)} on test; test minus best test {o[1] - acc[bt][1]:+.2f}; '
          f'validation minus best other validation {o[0] - max(acc[m][0] for m in acc if m != "ours_noT"):+.2f} '
          f'({(sel["ours_noT"]["best"]["val"] - max(sel[m]["best"]["val"] for m in acc if m != "ours_noT")) * nv:+.2f} '
          f'series)')
    gaps = {m: acc[m][0] - acc[m][1] for m in acc}
    print(f'   validation minus test: CorrelationAdam {gaps["ours_noT"]:+.2f}; baselines '
          f'{min(gaps[m] for m in acc if m != "ours_noT"):+.2f} to {max(gaps[m] for m in acc if m != "ours_noT"):+.2f}')
# check of the rule against the settings table (UWave: 717/179/3582 training/validation/test series)
print(f'== check UWave: validation series {split_size("UWaveGestureLibraryAll", "val_acc")}, '
      f'test series {split_size("UWaveGestureLibraryAll", "test_acc")}')
