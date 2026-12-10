"""Appendix table: epochs and wall-clock time to a common validation target on the five benchmarks of Table 2.

Target: the best validation accuracy of the best baseline of Table 2 on that benchmark (the baseline with the highest
test accuracy, rounded to the two printed decimals, at its selected epoch; the fixed exponential chart on all five).
Runs: the runs of Table 2 (finished runs only, the step size with the highest best validation accuracy, as in
make_results_tex.py). For the run of that baseline and of CorrelationAdam (data key ours_noT): the first evaluated epoch
at which the validation accuracy reaches the target (raw evaluations at epoch 1 and every ten epochs, no smoothing),
the wall-clock minutes at that evaluation (field 'time' of the log: seconds from the start of the training loop to the
end of that evaluation, earlier evaluations included), the ratios of the two (speed-up), and the same first epochs for
99% of the target. Writes the table rows to figures/out/tables/appx_speed_rows.tex (in the paper they sit inline in
the table, because an \\input at the start of a row breaks \\rowcolor) and prints every number of the table, caption
and text: what the runs do after the first passage, the total run times of runs that do the same work (the timing
caveat), and the check of the timing and speed sentences of the results appendix and of Section 5.
Reads the results folder only."""
import glob, json, math, os, re
import numpy as np
from paths import ROOT, RESULTS, TABLES

RAW = RESULTS
OUT = os.path.join(TABLES, 'appx_speed_rows.tex')
BENCH = [('seq', 'smnist', 'sMNIST'), ('seq', 'psmnist', 'pMNIST'), ('seq', 'psfmnist', 'pFMNIST'),
         ('seq', 'scifar', 'sCIFAR'), ('ucr', 'UWaveGestureLibraryAll', 'UWave')]
BASELINES = ['adam', 'proj', 'sn', 'chart']
OURS = 'ours_noT'                 # CorrelationAdam; 'ours' and 'ours_elem' are the variants with parallel transport
PRINT = {'adam': 'Unconstrained Adam', 'proj': 'Projected Adam', 'sn': 'Spectral normalization',
         'chart': 'Fixed exponential chart', 'chart_cap': 'Fixed chart, capped', 'ours_noT': 'CorrelationAdam',
         'ours': 'Parallel transport', 'ours_elem': 'Transport + entrywise moment'}
FRAC2 = 0.99                      # second, less favourable target: 99% of the best validation accuracy of the baseline
EPS = 1e-9                        # accuracies are multiples of 1/2000 (pixel tasks) or 1/179 (UWave): no rounding issue
MNIST = ['sMNIST', 'pMNIST', 'pFMNIST']


def load(path):
    return json.load(open(path))


def finished(g, t, m):
    """All finished (done) runs of a method on a benchmark, sorted by file name."""
    out = []
    for f in sorted(glob.glob(os.path.join(RAW, g, f'{t}_{m}_[0-9]*.json'))):
        r = load(f)
        if r.get('done') and 'val' in r['best']:
            r['file'] = os.path.basename(f); out.append(r)
    return out


def table2_run(g, t, m):
    """Run of Table 2: the finished run with the highest best validation accuracy over the step sizes."""
    rs = finished(g, t, m)
    if not rs: return None
    top = max(r['best']['val'] for r in rs)
    assert sum(abs(r['best']['val'] - top) < EPS for r in rs) == 1, f'tie between step sizes: {t} {m}'
    r = next(r for r in rs if abs(r['best']['val'] - top) < EPS)
    # the stored best is the highest logged validation accuracy at its earliest epoch (the code updates on va > best)
    va = [x['val_acc'] for x in r['log']]
    assert abs(max(va) - r['best']['val']) < EPS
    assert r['best']['epoch'] == next(x['epoch'] for x in r['log'] if abs(x['val_acc'] - max(va)) < EPS)
    return r


def diverged(g, t, m):
    f = os.path.join(RAW, g, f'{t}_{m}_1e-3.log')
    return os.path.exists(f) and 'non-finite' in open(f).read()


def first(r, target):
    """First logged evaluation whose validation accuracy reaches the target (None if never)."""
    return next((x for x in r['log'] if x['val_acc'] >= target - EPS), None)


def minutes(x): return x['time'] / 60


def total_min(r): return r['log'][-1]['time'] / 60


def lr_tex(lr):
    e = int(math.floor(math.log10(lr) + 1e-9)); c = lr / 10 ** e
    return f'10\\tneg{{{-e}}}' if abs(c - 1) < 1e-9 else f'{c:g}$\\cdot$10\\tneg{{{-e}}}'


def bold(s, b): return f'\\textbf{{{s}}}' if b else s


def rng(vals, fmt):
    """'a to b' with the format of the text (a format string or a function), or a single value."""
    f = fmt.format if isinstance(fmt, str) else fmt
    lo, hi = f(min(vals)), f(max(vals))
    return lo if lo == hi else f'{lo} to {hi}'


def sig2(x):
    """Ratios to two significant digits: 58.7 -> 59, 4.0 -> 4.0, 0.974 -> 0.97."""
    d = max(0, 1 - int(math.floor(math.log10(x))))
    return f'{x:.{d}f}'


def fmt_min(x):
    """Minutes to two significant digits, or to whole minutes from 100 on (three digits)."""
    return f'{x:.0f}' if x >= 100 else sig2(x)


# ------------------------------------------------------------------------------------------------ the runs of Table 2
print('== runs of Table 2 (finished runs, highest best validation accuracy over step sizes)')
R = {}
for g, t, name in BENCH:
    for m in BASELINES + [OURS]:
        r = table2_run(g, t, m)
        R[(name, m)] = r
        if r is None:
            print(f'  {name:<8}{PRINT[m]:<26}no finished run' + (' (diverged: log ends in non-finite values)'
                                                                if diverged(g, t, m) else ''))
        else:
            print(f'  {name:<8}{PRINT[m]:<26}lr {r["args"]["lr"]:<6g} best val {100 * r["best"]["val"]:.2f} at epoch '
                  f'{r["best"]["epoch"]:>4}, test {100 * r["best"]["test_acc"]:.2f}, total {total_min(r):.1f} min '
                  f'({len(r["log"])} evaluations, last epoch {r["log"][-1]["epoch"]})')

# ---------------------------------------------------------------------------------- best baseline and common target
print('\n== best baseline of Table 2 (by the printed test accuracy) and by best validation accuracy')
B, TGT = {}, {}
for g, t, name in BENCH:
    test = {m: round(100 * R[(name, m)]['best']['test_acc'], 2) for m in BASELINES if R[(name, m)]}
    val = {m: R[(name, m)]['best']['val'] for m in BASELINES if R[(name, m)]}
    bt = max(test, key=test.get); bv = max(val, key=val.get)
    assert sorted(test.values())[-1] > sorted(test.values())[-2], f'tie for the best baseline on {name}'
    B[name] = bt; TGT[name] = R[(name, bt)]['best']['val']
    print(f'  {name:<8}by test: {PRINT[bt]} ({test[bt]:.2f}; next {sorted(test.values())[-2]:.2f}); '
          f'by validation: {PRINT[bv]} ({100 * val[bv]:.2f}; next {100 * sorted(val.values())[-2]:.2f})'
          f'   target {100 * TGT[name]:.4f}% -> printed {100 * TGT[name]:.2f}')
chart_all = all(B[n] == 'chart' for _, _, n in BENCH)
print(f'  the best baseline is the fixed chart on all five benchmarks (test and validation): {chart_all}')
assert chart_all, 'the text and caption say that the fixed chart is the best baseline everywhere'

# --------------------------------------------------------------------------------------- first passages and speed-ups
print('\n== first evaluation reaching the target (raw evaluations, epoch 1 and every 10 epochs; minutes = time / 60)')
S = {}
for g, t, name in BENCH:
    rb, ro = R[(name, B[name])], R[(name, OURS)]
    row = {}
    for key, frac in [('full', 1.0), ('p99', FRAC2)]:
        tg = frac * TGT[name]
        xb, xo = first(rb, tg), first(ro, tg)
        assert xb is not None and xo is not None
        row[key] = dict(target=tg, eb=xb['epoch'], mb=minutes(xb), eo=xo['epoch'], mo=minutes(xo),
                        se=xb['epoch'] / xo['epoch'], st=minutes(xb) / minutes(xo))
    # for the baseline, the first passage at the full target is its selected epoch (earliest epoch of its best)
    assert row['full']['eb'] == rb['best']['epoch']
    S[name] = row
    f, p = row['full'], row['p99']
    print(f'  {name:<8}target {100 * f["target"]:.2f}: chart epoch {f["eb"]:>4} ({f["mb"]:.1f} min), CorrelationAdam '
          f'epoch {f["eo"]:>3} ({f["mo"]:.1f} min); speed-up {f["se"]:.1f} in epochs, {f["st"]:.1f} in time')
    print(f'  {"":<8}99% of target = {100 * p["target"]:.2f}: chart epoch {p["eb"]:>4} ({p["mb"]:.1f} min), '
          f'CorrelationAdam epoch {p["eo"]:>3} ({p["mo"]:.1f} min); speed-up {p["se"]:.1f} in epochs, {p["st"]:.1f} in time')

# no other baseline reaches either target
print('\n== do the other baselines reach the target or 99% of it? (their best validation accuracy)')
others_reach = False
no_run = []                       # (benchmark, method) without a finished run: nothing was saved, so nothing to compare
for g, t, name in BENCH:
    for m in BASELINES:
        r = R[(name, m)]
        if m == B[name]: continue
        if r is None:
            lf = os.path.join(RAW, g, f'{t}_{m}_1e-3.log')
            lt = open(lf).read() if os.path.exists(lf) else ''
            n_ev = len(re.findall(r'^ep \d+ ', lt, re.M))     # evaluation lines are printed (and the JSON first saved)
            crash = re.search(r'^\s+(s = torch\.linalg\.svdvals.*)$', lt, re.M)   # at epoch 100, after the evaluation
            print(f'  {name:<8}{PRINT[m]:<26}no JSON; log ends in non-finite values: {diverged(g, t, m)}; evaluation lines '
                  f'in the log: {n_ev}; crash at the in-loop evaluation ({crash.group(1) if crash else None}), i.e. within '
                  f'100 epochs and before any evaluation was saved')
            assert diverged(g, t, m) and n_ev == 0 and crash, 'non-finite within 100 epochs, nothing saved'
            no_run.append((name, m)); continue
        a, b = r['best']['val'] >= TGT[name] - EPS, r['best']['val'] >= FRAC2 * TGT[name] - EPS
        others_reach |= a or b
        print(f'  {name:<8}{PRINT[m]:<26}best {100 * r["best"]["val"]:.2f}: reaches target {a}, reaches 99% {b}')
print(f'  some other baseline reaches a target: {others_reach}')
assert not others_reach, 'the text says that no other baseline reaches the target or 99% of it'
adam_has = [n for _, _, n in BENCH if R[(n, 'adam')] is not None]
print(f'  without a finished run: {no_run}; unconstrained Adam has a finished run on {adam_has}')
assert {m for _, m in no_run} == {'adam'}, 'the text says that only unconstrained Adam lacks runs'

# ----------------------------------------------------------------------------------------------------- table rows
rows = []
for i, (g, t, name) in enumerate(BENCH):
    f, p = S[name]['full'], S[name]['p99']
    O = '\\cellcolor{oursbg}'
    cells = [name, f'{100 * f["target"]:.2f}',
             bold(f'{f["eb"]}', f['eb'] < f['eo']), bold(fmt_min(f['mb']), f['mb'] < f['mo']),
             O + bold(f'{f["eo"]}', f['eo'] < f['eb']), O + bold(fmt_min(f['mo']), f['mo'] < f['mb']),
             sig2(f['se']), sig2(f['st'])]
    z = '\\rowcolor{zebrabg}' if i % 2 else '\\rowcolor{otherbg}'
    rows.append(f'{z}' + ' & '.join(cells) + '\\\\')
open(OUT, 'w').write('\n'.join(rows) + '\n')
print('\n== rows written to', os.path.relpath(OUT, ROOT))
print('\n'.join(rows))

# ------------------------------------------------------------------------------------------ numbers of the text
print('\n== numbers quoted in the text')
F = {n: S[n]['full'] for _, _, n in BENCH}
P = {n: S[n]['p99'] for _, _, n in BENCH}
Q = {}                                    # label -> string exactly as it appears in the appendix text
Q['text: unconstrained Adam with a run'] = f'neither does unconstrained Adam on {" and ".join(adam_has)}'
Q['speed-up in epochs, sMNIST/pMNIST/pFMNIST'] = rng([F[n]['se'] for n in MNIST], sig2)
Q['speed-up in epochs, sCIFAR and UWave'] = f'{sig2(F["sCIFAR"]["se"])} and {sig2(F["UWave"]["se"])}'
Q['CorrelationAdam epochs, all five'] = f'after {rng([F[n]["eo"] for _, _, n in BENCH], "{}")} epochs'
Q['chart epochs, all five'] = f'after {rng([F[n]["eb"] for _, _, n in BENCH], "{}")} epochs'
ep_c = [x['epoch'] for x in R[('sCIFAR', OURS)]['log']]
print(f'  sCIFAR: CorrelationAdam reaches the target at epoch {F["sCIFAR"]["eo"]}, its evaluation number '
      f'{ep_c.index(F["sCIFAR"]["eo"]) + 1} (epochs {ep_c[:3]}...): first evaluation after epoch 1: '
      f'{ep_c.index(F["sCIFAR"]["eo"]) == 1}; validation accuracy there '
      f'{100 * first(R[("sCIFAR", OURS)], TGT["sCIFAR"])["val_acc"]:.2f} against the target {100 * TGT["sCIFAR"]:.2f}')
Q['speed-up at 99%, pMNIST and pFMNIST'] = f'{sig2(P["pMNIST"]["se"])} and {sig2(P["pFMNIST"]["se"])}'
unchanged = [n for _, _, n in BENCH if (P[n]['eb'], P[n]['eo']) == (F[n]['eb'], F[n]['eo'])]
print(f'  benchmarks whose two first passages do not change at 99% of the target: {unchanged}')
assert unchanged == ['sMNIST', 'sCIFAR', 'UWave'], 'the text says that no first passage changes on the other three'
print(f'  at 99%: CorrelationAdam epochs on pMNIST and pFMNIST {P["pMNIST"]["eo"]} and {P["pFMNIST"]["eo"]} '
      f'(full target {F["pMNIST"]["eo"]} and {F["pFMNIST"]["eo"]})')
print(f'  speed-ups in epochs over all five: {rng([F[n]["se"] for _, _, n in BENCH], "{:.1f}")}; '
      f'at 99%: {rng([P[n]["se"] for _, _, n in BENCH], "{:.1f}")}; at 99% on the MNIST benchmarks: '
      f'{rng([P[n]["se"] for n in MNIST], "{:.1f}")}')
print(f'  main text (Section 5): CorrelationAdam after {rng([F[n]["eo"] for _, _, n in BENCH], "{}")} epochs, '
      f'the baseline after {rng([F[n]["eb"] for _, _, n in BENCH], "{}")} epochs')
print('  epochs in the order of Table 2: CorrelationAdam ' + ', '.join(str(F[n]['eo']) for _, _, n in BENCH) +
      '; chart ' + ', '.join(str(F[n]['eb']) for _, _, n in BENCH))

# after the first passage: is CorrelationAdam still at or above the target at the later evaluations?
print('\n== CorrelationAdam after its first passage (evaluations after the first-passage evaluation)')
for g, t, name in BENCH:
    L = R[(name, OURS)]['log']; e0 = F[name]['eo']
    later = [x for x in L if x['epoch'] > e0]
    up = [x for x in later if x['val_acc'] >= TGT[name] - EPS]
    below = [x['epoch'] for x in later if x['val_acc'] < TGT[name] - EPS]
    print(f'  {name:<8}{len(up)} of {len(later)} later evaluations at or above the target ({100 * len(up) / len(later):.1f}%); '
          f'below at epochs {below[:6]}{" ..." if len(below) > 6 else ""}; validation accuracy at epoch '
          f'{L[-1]["epoch"]}: {100 * L[-1]["val_acc"]:.2f} (target {100 * TGT[name]:.2f})')
    if name in ('sMNIST', 'sCIFAR'):
        Q[f'later evaluations at or above, {name}'] = 'every later evaluation' if len(up) == len(later) else '??'
    if name == 'UWave':
        Q['share of later evaluations at or above, UWave'] = f'{100 * len(up) / len(later):.1f}\\%'
# pMNIST: split at the jump of the training loss (epoch >= 100, loss up more than a hundredfold; as claims_check.py)
L = R[('pMNIST', OURS)]['log']
jump = next(b['epoch'] for a, b in zip(L, L[1:]) if b['train'] > 100 * a['train'] and a['epoch'] >= 100)
pre = [x for x in L if F['pMNIST']['eo'] < x['epoch'] < jump]; post = [x for x in L if x['epoch'] >= jump]
npre = sum(x['val_acc'] >= TGT['pMNIST'] - EPS for x in pre); npost = sum(x['val_acc'] >= TGT['pMNIST'] - EPS for x in post)
print(f'  pMNIST: jump of the training loss at epoch {jump}; at or above the target at {npre} of the {len(pre)} later '
      f'evaluations before it and at {npost} of the {len(post)} from it on')
Q['pMNIST from the jump on'] = f'{npost} of the {len(post)} evaluations from the jump of its training loss at epoch {jump} on'
# pFMNIST: the stretch after the first passage until the first evaluation below the target, and the rest
L = R[('pFMNIST', OURS)]['log']; e0 = F['pFMNIST']['eo']
b0 = next(x['epoch'] for x in L if x['epoch'] > e0 and x['val_acc'] < TGT['pFMNIST'] - EPS)
pre = [x for x in L if e0 < x['epoch'] < b0]; post = [x for x in L if x['epoch'] >= b0]
npost = sum(x['val_acc'] >= TGT['pFMNIST'] - EPS for x in post)
print(f'  pFMNIST: at or above the target at all {len(pre)} later evaluations up to epoch {pre[-1]["epoch"]}, first '
      f'below at epoch {b0}, then at {npost} of the {len(post)} evaluations from epoch {b0} on')
Q['pFMNIST after'] = f'{npost} of the {len(post)} after epoch {pre[-1]["epoch"]}'
Q['final validation accuracy, pMNIST and pFMNIST'] = (f'{100 * R[("pMNIST", OURS)]["log"][-1]["val_acc"]:.2f}\\% and '
                                                      f'{100 * R[("pFMNIST", OURS)]["log"][-1]["val_acc"]:.2f}\\%')
print('  for comparison, the fixed chart after its first passage (it can only tie its own maximum): ' +
      ', '.join(f'{n} {sum(abs(x["val_acc"] - TGT[n]) < EPS for x in R[(n, "chart")]["log"] if x["epoch"] > F[n]["eb"])} '
                f'of {sum(x["epoch"] > F[n]["eb"] for x in R[(n, "chart")]["log"])}' for _, _, n in BENCH))

# -------------------------------------------------------------- timing: total time of runs that do the same work
print('\n== total wall-clock minutes of every finished run on the five benchmarks (shared server)')
TOT = {}
for g, t, name in BENCH:
    rs = []
    for f in sorted(glob.glob(os.path.join(RAW, g, f'{t}_*.json'))):
        r = load(f)
        if not r.get('done'): continue
        TOT[(name, r['args']['method'], r['args']['lr'])] = total_min(r)
        rs.append(f'{r["args"]["method"]} {r["args"]["lr"]:g}: {total_min(r):.1f}')
    print(f'  {name:<8}' + '; '.join(rs))
a, b = TOT[('UWave', 'chart', 1e-3)], TOT[('UWave', 'chart_cap', 1e-3)]
cap = load(os.path.join(RAW, 'ucr', 'UWaveGestureLibraryAll_chart_cap_1e-3.json'))
mu = max(math.atanh(x['smax']) for x in cap['log'])
print(f'  UWave at 1e-3: fixed chart {a:.1f} min, capped chart {b:.1f} min, ratio {a / b:.2f} (the capped run also computes '
      f'an SVD of V at every step to check the cap; its largest memory coordinate artanh(smax) at the evaluations is at '
      f'most {mu:.2f} < 7, so the cap does not act at any evaluation)')
assert mu < 7
spread = {}
for g, t, name in BENCH:
    ts = {lr: TOT[(name, 'chart', lr)] for lr in [1e-3, 3e-3, 1e-2]}
    spread[name] = max(ts.values()) / min(ts.values())
    print(f'  {name:<8}fixed chart at 1e-3, 3e-3, 1e-2 (same work per step): ' +
          ', '.join(f'{v:.1f}' for v in ts.values()) + f' min; longest / shortest {spread[name]:.2f}')
Q['spread of the three chart runs'] = f'took {rng(list(spread.values()), sig2)} times as long as the shortest'
v1, v2 = TOT[('pMNIST', 'ours', 1e-2)], TOT[('pMNIST', 'ours_elem', 1e-2)]
print(f'  pMNIST variants of CorrelationAdam at 1e-2 that differ only in the second moment: parallel transport {v1:.1f} min, '
      f'transport + entrywise moment {v2:.1f} min, ratio {max(v1, v2) / min(v1, v2):.3f}')
for name in ['sMNIST', 'pMNIST', 'pFMNIST']:
    print(f'  {name:<8}fixed chart vs capped chart at 1e-2 (the cap acts; capped run adds an SVD per step): '
          f'{TOT[(name, "chart", 1e-2)]:.1f} vs {TOT[(name, "chart_cap", 1e-2)]:.1f} min, ratio '
          f'{TOT[(name, "chart_cap", 1e-2)] / TOT[(name, "chart", 1e-2)]:.2f}')
for nm, r in [('fixed chart', load(os.path.join(RAW, 'ucr', 'UWaveGestureLibraryAll_chart_1e-3.json'))), ('capped chart', cap)]:
    ep = np.array([x['epoch'] for x in r['log']]); tt = np.array([x['time'] for x in r['log']])
    d = np.diff(tt)[1:] / np.diff(ep)[1:]              # ten-epoch intervals (the first interval is epochs 2-10)
    print(f'  UWave {nm} at 1e-3: seconds per epoch over ten-epoch intervals {d.min():.2f} to {d.max():.2f} '
          f'(median {np.median(d):.2f})')

# ---------------------------------------------------------------- the timing sentence of the results appendix
print('\n== the appendix text: "a run of 2000 epochs of CorrelationAdam took 0.97 to 1.2 times as long as the '
      'reported run of the fixed chart"')
rat = {n: total_min(R[(n, OURS)]) / total_min(R[(n, 'chart')]) for _, _, n in BENCH}
print('  CorrelationAdam / reported chart run: ' + ', '.join(f'{n} {v:.2f}' for n, v in rat.items()) +
      f'  -> range {rng(list(rat.values()), sig2)}')
Q['CorrelationAdam / reported chart run'] = f'took {rng(list(rat.values()), sig2)} times as long as the reported run'
allr = {(n, lr): total_min(R[(n, OURS)]) / TOT[(n, 'chart', lr)] for _, _, n in BENCH for lr in [1e-3, 3e-3, 1e-2]}
print(f'  CorrelationAdam / each of the 15 chart runs: range {rng(list(allr.values()), "{:.2f}")} '
      f'(lowest {min(allr, key=allr.get)}, highest {max(allr, key=allr.get)})')
print(f'  main text (Section 5) "after 10 to 160 epochs, where that baseline needs 40 to 1760": right: '
      f'{rng([F[n]["eo"] for _, _, n in BENCH], "{}") == "10 to 160" and rng([F[n]["eb"] for _, _, n in BENCH], "{}") == "40 to 1760"}')

# ------------------------------------------------------------ the appendix quotes exactly these strings
print('\n== strings quoted in the caption and text of the appendix')
for k, v in Q.items():
    print(f'  {k:<54}{v}')
