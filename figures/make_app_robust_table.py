"""Appendix: how Table 2 depends on the checkpoint rule, and the protocol that selects its entries.

For the run of every method and benchmark reported in Table 2 (the finished 2000-epoch run with the highest best
validation accuracy over its step sizes, the rule of make_results_tex.py) the test accuracy (%) under
  (a) the epoch with the best validation accuracy, the earliest on ties (the rule of the training scripts
      experiments/run_smnist.py and run_ucr.py, which replace their stored best only if va > best['val']; Table 2),
  (b) the epoch with the lowest validation loss (the earliest on ties),
  (c) the last epoch, 2000,
  (d) the mean over the last ten evaluations, epochs 1910..2000 (the last 100 epochs),
  (e) the epoch with the best validation accuracy, the LATEST on ties (not in the table; quoted in the text).
The run of each method is the one of Table 2 under every rule; only the epoch changes. The test set enters no choice.

Accuracies are exact fractions correct/size (the split sizes are read off the logged accuracies) and are rounded half
up to two decimals in percent; margins and error reductions are computed from the rounded values, as in Table 2
(make_results_tex.py). Rule (a) must reproduce Table 2 exactly, as make_results_tex.py writes it from the same results
(figures/out/tables/results_table_rows.tex and results_table_cols.tex; checked below).

Writes the rows of the two tables to figures/out/tables/appx_robust_rows.tex (tab:app-robust) and
appx_robust_chart_rows.tex (tab:app-chart-runs); in the paper they sit inline in the tables, because an \\input inside a
tabular breaks \\rowcolor. Prints every number used in the text and captions. Reads the results folder only; changes
nothing there."""
import glob, json, math, os, re, subprocess, sys
from fractions import Fraction
from paths import HERE, ROOT, RESULTS, TABLES

RAW = RESULTS
OUT = {'robust': os.path.join(TABLES, 'appx_robust_rows.tex'),
       'chart': os.path.join(TABLES, 'appx_robust_chart_rows.tex')}
# Table 2 as make_results_tex.py writes it from the same results (run here, so that the two always agree in their input)
subprocess.run([sys.executable, os.path.join(HERE, 'make_results_tex.py')], check=True, stdout=subprocess.DEVNULL)
T2_ROWS = os.path.join(TABLES, 'results_table_rows.tex')
T2_COLS = os.path.join(TABLES, 'results_table_cols.tex')

BENCH = [('seq', 'smnist', 'sMNIST'), ('seq', 'psmnist', 'pMNIST'), ('seq', 'psfmnist', 'pFMNIST'),
         ('seq', 'scifar', 'sCIFAR'), ('ucr', 'UWaveGestureLibraryAll', 'UWave')]
OURS = 'ours_noT'                                    # data key of CorrelationAdam
BASE = ['adam', 'proj', 'sn', 'chart']               # the baselines of Table 2
METHODS = BASE + [OURS]
NAME = {'adam': 'Unconstrained Adam', 'proj': 'Projected Adam', 'sn': 'Spectral normalization',
        'chart': 'Fixed exponential chart', OURS: 'CorrelationAdam'}
T2_NAME = {'adam': 'Unconstrained Adam', 'proj': 'Projected Adam', 'sn': 'Spectral normalization',
           'chart': 'Fixed exponential chart', OURS: '\\our{} (ours)'}         # row labels of Table 2
LETTER = {'adam': 'A', 'proj': 'P', 'sn': 'S', 'chart': 'C'}
RULES = ['a', 'b', 'c', 'd']
RULE = {'a': 'best validation accuracy, earliest tie', 'b': 'lowest validation loss', 'c': 'last epoch (2000)',
        'd': 'mean of the last ten evaluations (epochs 1910-2000, i.e. the last 100 epochs)',
        'e': 'best validation accuracy, latest tie'}
EPOCHS = [1] + list(range(10, 2001, 10))             # the evaluations of every 2000-epoch run
HALF = Fraction(1, 2)


def r2(q):
    """A percentage (Fraction) rounded half up to two decimals, as an exact Fraction."""
    return Fraction(math.floor(q * 100 + HALF), 100)


def f2(q):
    return f'{float(q):.2f}'                         # q is a multiple of 1/100: exact digits


def r0(q):
    return math.floor(q + HALF)


def lr_tex(lr):
    """Step size in text mode: 10\\tneg{3}, 3$\\cdot$10\\tneg{3}."""
    e = int(math.floor(math.log10(lr) + 1e-9)); c = lr / 10 ** e
    return f'10\\tneg{{{-e}}}' if abs(c - 1) < 1e-9 else f'{c:g}$\\cdot$10\\tneg{{{-e}}}'


def lr_txt(lr):
    return f'{lr:g}'


# ---------------------------------------------------------------- all runs on disk (seq and ucr), finished or not
runs = []
for g in ['seq', 'ucr']:
    for f in sorted(glob.glob(os.path.join(RAW, g, '*.json'))):
        r = json.load(open(f)); a = r['args']
        runs.append(dict(group=g, task=a['task'], method=a['method'], lr=a['lr'], done=bool(r.get('done')), r=r,
                         file=os.path.relpath(f, ROOT)))


def split_size(task, key):
    """Size of a split: the least common denominator of every logged accuracy of the task (correct/size)."""
    vals = [x[key] for d in runs if d['task'] == task for x in d['r']['log']]
    den = math.lcm(*(Fraction(v).limit_denominator(100000).denominator for v in vals))
    assert all(abs(v * den - round(v * den)) < 1e-6 for v in vals), (task, key)
    return den


SIZE = {t: dict(val=split_size(t, 'val_acc'), test=split_size(t, 'test_acc')) for _, t, _ in BENCH}
TASK_OF = {lab: t for _, t, lab in BENCH}


def analyse(d):
    """Exact accuracies of a finished run and its test accuracy (%) under every rule."""
    r, t = d['r'], d['task']
    L = r['log']; ep = [x['epoch'] for x in L]
    assert ep == EPOCHS, (d['file'], len(ep))
    nv, nt = SIZE[t]['val'], SIZE[t]['test']
    va = [Fraction(round(x['val_acc'] * nv), nv) * 100 for x in L]
    te = [Fraction(round(x['test_acc'] * nt), nt) * 100 for x in L]
    vl = [x['val_loss'] for x in L]
    top = max(va); ties = [i for i, v in enumerate(va) if v == top]
    lo = min(vl); ib = min(i for i, v in enumerate(vl) if v == lo)
    # the stored best of the training script is the earliest evaluation with the highest validation accuracy
    assert r['best']['epoch'] == ep[ties[0]] and abs(r['best']['test_acc'] * 100 - float(te[ties[0]])) < 1e-9, d['file']
    exact = dict(a=te[ties[0]], b=te[ib], c=te[-1], d=sum(te[-10:]) / 10, e=te[ties[-1]])
    return dict(exact=exact, val={k: r2(v) for k, v in exact.items()},
                epoch=dict(a=ep[ties[0]], b=ep[ib], c=ep[-1], e=ep[ties[-1]]),
                best_val=top, ties=[ep[i] for i in ties], tie_tests=[te[i] for i in ties], nb_lossties=vl.count(lo))


for d in runs:
    if d['done'] and d['task'] in SIZE: d.update(analyse(d))        # the five benchmarks of Table 2


def finished(task, method):
    return sorted((d for d in runs if d['task'] == task and d['method'] == method and d['done']), key=lambda d: d['lr'])


def reported(task, method):
    """Table 2: among the finished runs of a method, the highest best validation accuracy (no ties occur)."""
    rs = finished(task, method)
    if not rs: return None
    top = max(d['best_val'] for d in rs)
    assert sum(d['best_val'] == top for d in rs) == 1, (task, method)
    return next(d for d in rs if d['best_val'] == top)


def diverged(group, task, method):
    """No JSON because the run stopped with non-finite weights (LinAlgError in the SVD of an evaluation) before the
    first dump at epoch 100: the log names the error and has no progress line ('ep 100 ...')."""
    f = os.path.join(RAW, group, f'{task}_{method}_1e-3.log')
    if not os.path.exists(f): return False
    t = open(f).read()
    return 'non-finite' in t and not any(line.startswith('ep ') for line in t.splitlines())


REP = {}
for g, t, lab in BENCH:
    for m in METHODS:
        d = reported(t, m)
        if d is None:
            assert not any(x['task'] == t and x['method'] == m for x in runs), (t, m)   # no JSON at all
            assert diverged(g, t, m), (t, m)
        REP[(lab, m)] = d


def margin(lab, rule):
    """CorrelationAdam against the most accurate baseline under the same rule, from the rounded values."""
    o = REP[(lab, OURS)]['val'][rule]
    cand = {m: REP[(lab, m)]['val'][rule] for m in BASE if REP[(lab, m)] is not None}
    b = max(cand.values()); who = [m for m, v in cand.items() if v == b]
    assert len(who) == 1, (lab, rule, who)
    return dict(ours=o, base=b, who=who[0], diff=o - b, red=r0(100 * (o - b) / (100 - b)),
                red_exact=100 * (o - b) / (100 - b))


# ---------------------------------------------------------------- check rule (a) against Table 2 as printed
cols = [c.strip() for c in open(T2_COLS).read().split('&')]
assert cols == [lab for _, _, lab in BENCH], cols
t2 = {}
for line in open(T2_ROWS).read().splitlines():
    cells = [c.strip() for c in line.rstrip('\\').split('&')]
    label = re.sub(r'^\\rowcolor\{\w+\}\s*', '', cells[0])
    t2[label] = [re.sub(r'\\textbf\{(.*)\}', r'\1', c) for c in cells[1:]]
for m in METHODS:
    for (g, t, lab), cell in zip(BENCH, t2[T2_NAME[m]]):
        d = REP[(lab, m)]
        want = '\\textit{diverged}' if d is None else f2(d['val']['a'])
        assert cell == want, (lab, m, cell, want)
# a reduction is printed as \gainval{62\%}, or grayed with a dagger when it is within run-to-run variation
reds = [re.sub(r'^(?:\\gainval\{|\{\\color\{gray\})(\d+)\\%(?:\$\^\\dagger\$)?\}$', r'\1', c)
        for c in t2['\\emph{Fewer test errors than the best baseline}']]
assert reds == [str(margin(lab, 'a')['red']) for _, _, lab in BENCH], reds
print('Rule (a) reproduces Table 2 (results_table_rows.tex): every accuracy and every error reduction.')

# ---------------------------------------------------------------- protocol facts
print('\n==== SELECTION AND REPORTING')
fin5 = [d for d in runs if d['done'] and d['task'] in SIZE]
print(f'finished runs on the five benchmarks: {len(fin5)}; every one has {len(EPOCHS)} evaluations, at epochs '
      f'{EPOCHS[0]}, {EPOCHS[1]}, {EPOCHS[2]}, ..., {EPOCHS[-1]} (after epoch 1, then every 10)')
print('stored best of every finished run = earliest evaluation with the highest validation accuracy: checked for all',
      len(fin5))
print('eval_every of these runs:', sorted({d['r']['args']['eval_every'] for d in fin5}),
      ' epochs:', sorted({d['r']['args']['epochs'] for d in fin5}))
for _, t, lab in BENCH:
    nv, nt = SIZE[t]['val'], SIZE[t]['test']
    print(f'{lab:8s} validation size {nv:5d} (one sample = {100 / nv:.2f} points), test size {nt:5d}')
print('\nInventory of every JSON in results/seq and results/ucr (task: method -> step sizes, * = not finished):')
for t in sorted({d['task'] for d in runs}):
    ms = sorted({d['method'] for d in runs if d['task'] == t})
    print(f'  {t}: ' + '; '.join(f'{m} ' + ','.join(lr_txt(d['lr']) + ('' if d['done'] else '*')
                                                     for d in sorted(runs, key=lambda d: d['lr'])
                                                     if d['task'] == t and d['method'] == m) for m in ms))
print('\nfinished 2000-epoch runs per method on the five benchmarks of Table 2:')
multi = set()
for m in sorted({d['method'] for d in fin5}):
    n = [len(finished(t, m)) for _, t, _ in BENCH]
    if max(n) > 1: multi.add(m)
    print(f'  {m:10s} ' + '  '.join(f'{lab} {k}' for (_, _, lab), k in zip(BENCH, n)))
print('methods with more than one finished run on some benchmark:', sorted(multi))
print('step sizes of the single runs of the other Table 2 methods:',
      {m: sorted({d['lr'] for d in fin5 if d['method'] == m}) for m in METHODS if m != 'chart'})
print('unconstrained Adam diverged within the first 100 epochs (no JSON, whose first dump is at epoch 100; the log '
      'ends in the non-finite SVD error before its first progress line, printed at epoch 100):',
      [lab for g, t, lab in BENCH if REP[(lab, 'adam')] is None])
p7 = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RAW, 'stepsize_pilot', '*.json')))]
print(f'pilot (results/stepsize_pilot): {len(p7)} runs, tasks {sorted({r["args"]["task"] for r in p7})}, '
      f'planned epochs {sorted({r["args"]["epochs"] for r in p7})}, last evaluated epochs '
      f'{sorted({r["log"][-1]["epoch"] for r in p7})}')
px = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RAW, 'pilots', '*', '*.json')))]
print(f'earlier pilots (results/pilots): {len(px)} runs, tasks '
      f'{sorted({str(r["args"].get("task")) for r in px})} (None: graph layers), none on the five benchmarks')

print('\nFixed chart, every finished 2000-epoch run (Table tab:app-chart-runs): best validation (epoch), test there, '
      'test at epoch 2000')
sel = {}
for _, t, lab in BENCH:
    rs = finished(t, 'chart')
    assert [d['lr'] for d in rs] == [1e-3, 3e-3, 1e-2], (lab, [d['lr'] for d in rs])
    for d in rs:
        mark = '  <- reported (highest best validation)' if d is REP[(lab, 'chart')] else ''
        print(f'  {lab:8s} {lr_txt(d["lr"]):6s} {f2(r2(d["best_val"]))} (epoch {d["epoch"]["a"]:4d})  test '
              f'{f2(d["val"]["a"])}  at 2000 {f2(d["val"]["c"])}{mark}')
    best_test = max(rs, key=lambda d: d['val']['a']); best_end = max(rs, key=lambda d: d['val']['c'])
    sel[lab] = dict(lr=REP[(lab, 'chart')]['lr'], test_ok=best_test is REP[(lab, 'chart')],
                    end_ok=best_end is REP[(lab, 'chart')], best_test=best_test, best_end=best_end)
print('step size selected for the chart:', {lab: lr_txt(s['lr']) for lab, s in sel.items()})
print(f'selected chart run also has the highest test accuracy of its three runs at the selected epoch on '
      f'{sum(s["test_ok"] for s in sel.values())} of {len(sel)} benchmarks')
for lab, s in sel.items():
    if not s['test_ok']:
        b = s['best_test']; o = REP[(lab, OURS)]['val']['a']
        print(f'  {lab}: the run with {lr_txt(b["lr"])} has {f2(b["val"]["a"])} against '
              f'{f2(REP[(lab, "chart")]["val"]["a"])} of the selected run; CorrelationAdam {f2(o)}, '
              f'{f2(o - b["val"]["a"])} points above it')
print(f'selected chart run is also the most accurate of its three at epoch 2000 on '
      f'{sum(s["end_ok"] for s in sel.values())} of {len(sel)} benchmarks')
for lab, s in sel.items():
    if not s['end_ok']:
        print(f'  {lab}: the selected run ends at {f2(REP[(lab, "chart")]["val"]["c"])}; at epoch 2000: ' +
              ', '.join(f'{lr_txt(d["lr"])} {f2(d["val"]["c"])}' for d in finished(TASK_OF[lab], 'chart')))

# ---------------------------------------------------------------- all rules, every method
print('\n==== TEST ACCURACY (%) OF THE TABLE 2 RUNS UNDER EVERY RULE')
for k in RULES + ['e']: print(f'  ({k}) {RULE[k]}')
print(f'\n{"benchmark":9s}{"method":26s}{"lr":>7s}' + ''.join(f'{"(" + k + ")":>9s}' for k in RULES + ['e']) +
      '   epochs (a) (b) (e)')
for _, t, lab in BENCH:
    for m in METHODS:
        d = REP[(lab, m)]
        if d is None:
            print(f'{lab:9s}{NAME[m]:26s}{"":>7s}   diverged (no finished run)'); continue
        print(f'{lab:9s}{NAME[m]:26s}{lr_txt(d["lr"]):>7s}' + ''.join(f'{f2(d["val"][k]):>9s}' for k in RULES + ['e'])
              + f'   {d["epoch"]["a"]:5d} {d["epoch"]["b"]:5d} {d["epoch"]["e"]:5d}')
    print()
assert all(d['nb_lossties'] == 1 for d in REP.values() if d), 'ties of the lowest validation loss'
print('no run of Table 2 has a tie of the lowest validation loss')

print('\n==== TABLE tab:app-robust: best baseline under the same rule, margin (points) and fewer test errors (%)')
M = {(lab, k): margin(lab, k) for _, _, lab in BENCH for k in RULES + ['e']}
for _, _, lab in BENCH:
    print(f'{lab:8s} ' + ' | '.join(f'({k}) ours {f2(M[(lab, k)]["ours"])} vs {LETTER[M[(lab, k)]["who"]]} '
                                    f'{f2(M[(lab, k)]["base"])}: +{f2(M[(lab, k)]["diff"])}, {M[(lab, k)]["red"]}%'
                                    for k in RULES))
cmp4 = [(lab, k) for _, _, lab in BENCH for k in RULES]
print(f'\nCorrelationAdam most accurate in {sum(M[c]["diff"] > 0 for c in cmp4)} of {len(cmp4)} comparisons '
      f'(5 benchmarks x 4 rules)')
lo = min(cmp4, key=lambda c: M[c]['diff']); hi = max(cmp4, key=lambda c: M[c]['diff'])
print(f'smallest margin {f2(M[lo]["diff"])} points ({lo[0]}, rule {lo[1]}); largest {f2(M[hi]["diff"])} points '
      f'({hi[0]}, rule {hi[1]})')
lo = min(cmp4, key=lambda c: M[c]['red_exact']); hi = max(cmp4, key=lambda c: M[c]['red_exact'])
print(f'fewest fewer-errors {M[lo]["red"]}% ({lo[0]}, rule {lo[1]}); most {M[hi]["red"]}% ({hi[0]}, rule {hi[1]})')
who = {}
for c in cmp4: who.setdefault(M[c]['who'], []).append(c)
print('best baseline: ' + '; '.join(f'{NAME[m]} ({LETTER[m]}) in {len(v)}' + ('' if len(v) > 9 else ': ' +
      ', '.join(f'{lab} rule {k}' for lab, k in v)) for m, v in who.items()))
print('letters used in the table:', sorted({LETTER[M[c]['who']] for c in cmp4}))
print('margin per rule, from the rounded values (and from the unrounded ones where they differ after rounding):')
for k in RULES:
    out = []
    for _, _, lab in BENCH:
        o = REP[(lab, OURS)]['exact'][k]; b = max(REP[(lab, m)]['exact'][k] for m in BASE if REP[(lab, m)])
        s = f2(M[(lab, k)]['diff']); u = f2(r2(o - b))
        out.append(s if s == u else f'{s} (unrounded {u})')
    print(f'  ({k}) ' + ', '.join(out))
print('CorrelationAdam: change of its test accuracy against rule (a), points:')
for _, _, lab in BENCH:
    o = REP[(lab, OURS)]
    print(f'  {lab:8s} ' + ', '.join(f'({k}) {f2(o["val"][k] - o["val"]["a"])}' for k in ['b', 'c', 'd']) +
          f';  epoch of (a) {o["epoch"]["a"]}, of (b) {o["epoch"]["b"]}')
print('margin under (b) against (a): ' + ', '.join(f'{lab} {f2(M[(lab, "a")]["diff"])} -> {f2(M[(lab, "b")]["diff"])}'
                                                for _, _, lab in BENCH))
end = [(lab, k) for _, _, lab in BENCH for k in ['c', 'd'] if lab in ('pMNIST', 'pFMNIST')]
print('rules (c), (d) on pMNIST and pFMNIST: margins ' + ', '.join(f'{lab} ({k}) {f2(M[(lab, k)]["diff"])}'
                                                                  for lab, k in end) +
      f'; range {f2(min(M[c]["diff"] for c in end))} to {f2(max(M[c]["diff"] for c in end))}; CorrelationAdam below '
      f'its rule-(a) accuracy by {f2(min(REP[(lab, OURS)]["val"]["a"] - REP[(lab, OURS)]["val"][k] for lab, k in end))}'
      f' to {f2(max(REP[(lab, OURS)]["val"]["a"] - REP[(lab, OURS)]["val"][k] for lab, k in end))} points')

# the step size of the fixed chart chosen by each rule's own test accuracy: the choice most favorable to the baselines
print('\nmost favorable step-size choice for the baselines: under each rule, the most accurate of ALL finished runs of '
      'the baselines (every step size of the chart), against CorrelationAdam:')
chg = []
for _, t, lab in BENCH:
    for k in RULES:
        cand = [(d['val'][k], d['method'], d['lr']) for m in BASE for d in finished(t, m)]
        b, m, lr = max(cand)
        o = REP[(lab, OURS)]['val'][k]
        assert o > b, (lab, k)
        if b != M[(lab, k)]['base']:
            chg.append((lab, k, b, m, lr, o))
            wb = M[(lab, k)]['who']
            print(f'  {lab} rule ({k}): {NAME[m]} with {lr_txt(lr)} {f2(b)} instead of {NAME[wb]} with '
                  f'{lr_txt(REP[(lab, wb)]["lr"])} {f2(M[(lab, k)]["base"])}; CorrelationAdam {f2(o)}, margin '
                  f'{f2(M[(lab, k)]["diff"])} -> {f2(o - b)}')
allm = [REP[(lab, OURS)]['val'][k] - max(d['val'][k] for m in BASE for d in finished(t, m))
        for _, t, lab in BENCH for k in RULES]
print(f'  makes the best baseline more accurate in {len(chg)} of {len(cmp4)} comparisons (the best baseline method '
      f'changes in {sum(m != M[(lab, k)]["who"] for lab, k, b, m, lr, o in chg)}); CorrelationAdam still ahead in all '
      f'{len(cmp4)}, smallest margin {f2(min(allm))} points')

# ---------------------------------------------------------------- ties of the best validation accuracy
print('\n==== TIES OF THE BEST VALIDATION ACCURACY: earliest (a) against latest (e) tied epoch')
rep = [(lab, m, REP[(lab, m)]) for _, _, lab in BENCH for m in METHODS if REP[(lab, m)]]
tied = [(lab, m, d) for lab, m, d in rep if len(d['ties']) > 1]
diff = [(lab, m, d) for lab, m, d in tied if d['val']['e'] != d['val']['a']]
print(f'runs of Table 2: {len(rep)}; best validation accuracy reached at more than one evaluation: {len(tied)}; '
      f'test accuracy (two decimals) differs between (a) and (e): {len(diff)}')
for lab, m, d in tied:
    print(f'  {lab:8s} {NAME[m]:24s} best val {f2(r2(d["best_val"]))} at {len(d["ties"])} evaluations, epochs '
          f'{d["ties"][0]}..{d["ties"][-1]}; test (a) {f2(d["val"]["a"])} (e) {f2(d["val"]["e"])}, change '
          f'{f2(d["val"]["e"] - d["val"]["a"])}; test over all tied epochs {f2(min(map(r2, d["tie_tests"])))} to '
          f'{f2(max(map(r2, d["tie_tests"])))}')
print('tied runs per benchmark: ' + ', '.join(f'{lab} {sum(1 for l, _, _ in tied if l == lab)} of '
                                              f'{sum(1 for l, _, _ in rep if l == lab)}' for _, _, lab in BENCH))
w = max(diff, key=lambda x: abs(x[2]['val']['e'] - x[2]['val']['a']))
print(f'largest change: {w[0]} {NAME[w[1]]}, {f2(abs(w[2]["val"]["e"] - w[2]["val"]["a"]))} points')
print('ranking of the methods (least to most accurate) under (a) and (e):')
for _, _, lab in BENCH:
    rk = {k: [m for _, m in sorted((REP[(lab, m)]['val'][k], m) for m in METHODS if REP[(lab, m)])] for k in 'ae'}
    print(f'  {lab:8s} (a) {" < ".join(NAME[m] for m in rk["a"])}'
          + ('   (e) same' if rk['a'] == rk['e'] else f'\n  {"":8s} (e) {" < ".join(NAME[m] for m in rk["e"])}   CHANGED')
          + f';  best baseline (a) {NAME[M[(lab, "a")]["who"]]}, (e) {NAME[M[(lab, "e")]["who"]]}')
for lab, m in [('UWave', 'chart'), ('UWave', OURS)]:
    d = REP[(lab, m)]; nv = SIZE[TASK_OF[lab]]['val']
    print(f'{lab} {NAME[m]}: best validation accuracy {f2(r2(d["best_val"]))}% (= {d["best_val"] * nv / 100} of '
          f'{nv}) at {len(d["ties"])} evaluations: '
          + ', '.join(f'epoch {e} test {f2(r2(v))}' for e, v in zip(d['ties'], d['tie_tests'])))
print('with the latest tie (e): ' + ', '.join(f'{lab} ours {f2(M[(lab, "e")]["ours"])} vs '
                                             f'{LETTER[M[(lab, "e")]["who"]]} {f2(M[(lab, "e")]["base"])} '
                                             f'(+{f2(M[(lab, "e")]["diff"])})' for _, _, lab in BENCH))
print(f'  CorrelationAdam most accurate on {sum(M[(lab, "e")]["diff"] > 0 for _, _, lab in BENCH)} of 5; margins '
      f'{f2(min(M[(lab, "e")]["diff"] for _, _, lab in BENCH))} to {f2(max(M[(lab, "e")]["diff"] for _, _, lab in BENCH))}')
worst = {}
for _, _, lab in BENCH:
    o = min(map(r2, REP[(lab, OURS)]['tie_tests']))
    b = max((max(map(r2, REP[(lab, m)]['tie_tests'])), m) for m in BASE if REP[(lab, m)])
    worst[lab] = (o, b[0], b[1])
print('least favorable pairing of tied epochs (lowest of CorrelationAdam, highest of each baseline): ' +
      ', '.join(f'{lab} {f2(o)} vs {LETTER[m]} {f2(b)} (+{f2(o - b)})' for lab, (o, b, m) in worst.items()))
lab_min = min(worst, key=lambda l: worst[l][0] - worst[l][1])
print(f'  smallest margin {f2(worst[lab_min][0] - worst[lab_min][1])} ({lab_min}); on UWave '
      f'{f2(worst["UWave"][0] - worst["UWave"][1])}')
alld = [d for d in runs if d['done'] and d['task'] in SIZE]
print(f'all finished runs on the five benchmarks ({len(alld)}, every step size and variant): ties in '
      f'{sum(len(d["ties"]) > 1 for d in alld)}, test changes in {sum(d["val"]["e"] != d["val"]["a"] for d in alld)}, '
      f'largest change {f2(max(abs(d["val"]["e"] - d["val"]["a"]) for d in alld))} points')

# ---------------------------------------------------------------- rows of the two tables
rows = []
for i, (_, _, lab) in enumerate(BENCH):
    cells_b, cells_o, cells_r = [], [], []
    for k in RULES:
        c = M[(lab, k)]
        bb, ob = c['base'] > c['ours'], c['ours'] > c['base']
        cells_b.append((f'\\textbf{{{f2(c["base"])}}}' if bb else f2(c['base'])) +
                       f'\\rlap{{\\textsuperscript{{{LETTER[c["who"]]}}}}}')
        cells_o.append(f'\\textbf{{{f2(c["ours"])}}}' if ob else f2(c['ours']))
        cells_r.append((f'\\gainval{{{c["red"]}\\%}}' if c['red'] > 0 else f'\\failval{{{c["red"]}\\%}}'))
    rows.append('\\rowcolor{otherbg} & Best baseline & ' + ' & '.join(cells_b) + '\\\\')
    rows.append('\\rowcolor{oursbg} & \\our{} & ' + ' & '.join(cells_o) + '\\\\')
    rows.append(f'\\rowcolor{{oursbg}} \\multirow{{-3}}{{*}}{{{lab}}} & \\emph{{Fewer test errors}} & ' +
                ' & '.join(cells_r) + '\\\\')
    if i < len(BENCH) - 1: rows.append('\\midrule')
robust_rows = rows

rows = []
for i, (_, t, lab) in enumerate(BENCH):
    rs = finished(t, 'chart'); z = '\\rowcolor{zebrabg}' if i % 2 else '\\rowcolor{otherbg}'
    for j, d in enumerate(rs):
        lead = f'\\multirow{{-{len(rs)}}}{{*}}{{{lab}}}' if j == len(rs) - 1 else ''
        bv = f2(r2(d['best_val']))
        bv = f'\\textbf{{{bv}}}' if d is REP[(lab, 'chart')] else bv
        rows.append(f'{z}{lead} & {lr_tex(d["lr"])} & {bv} & {d["epoch"]["a"]} & {f2(d["val"]["a"])} & '
                    f'{f2(d["val"]["c"])}\\\\')
chart_rows = rows

for key, body in [('robust', robust_rows), ('chart', chart_rows)]:
    open(OUT[key], 'w').write('\n'.join(body) + '\n')
print('\nwrote the rows of tab:app-robust and tab:app-chart-runs to',
      ' and '.join(os.path.relpath(OUT[k], ROOT) for k in ('robust', 'chart')))
