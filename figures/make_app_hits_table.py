"""Rows of the appendix table of steps to relative errors 1e-2 and 1e-4 on real-mode teachers, each method at its
fastest step size for that error (minimum of the stored hits over the five step sizes, the rule of fig_teacher.py).
A hit h is the number of steps after which the error first falls below the threshold (the loss of W_h, computed from
every step of the run, not only the recorded ones). Writes the table rows to
figures/out/tables/appx_teacher_dynamics_rows.tex (in the paper they sit inline in the tabular of the appendix
snippet, between two marker lines) and prints every number quoted in the text."""
import glob, json, math, os
from paths import ROOT, results_path, TABLES

OUT = os.path.join(TABLES, 'appx_teacher_dynamics_rows.tex')
LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
THRS = ['0.01', '0.0001']
METHODS = ['proj', 'sn', 'chart', 'ours_noT']          # data key 'ours_noT' is CorrelationAdam
NAMES = {'proj': 'Projected', 'sn': 'Spectral', 'chart': 'Chart', 'ours_noT': 'CorrelationAdam'}


def tau_tex(t):
    """As make_appendix_tables.py: 10, 30, 10^2, 3.10^2, ..."""
    e = int(math.floor(math.log10(t))); c = round(t / 10 ** e)
    return f'${int(t)}$' if t < 100 else (f'$10^{{{e}}}$' if c == 1 else f'${c}{{\\cdot}}10^{{{e}}}$')


runs = {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    runs[(a['kind'], float(a['tau']), a['method'], a['lr'])] = r
taus = sorted(set(k[1] for k in runs if k[0] == 'normal'))


def fastest(kind, tau, method, thr):
    """(steps, step size) of the fastest run to the threshold, or (None, None) if no step size reaches it."""
    c = [(runs[(kind, tau, method, lr)]['hits'][thr], lr) for lr in LRS if (kind, tau, method, lr) in runs]
    assert len(c) == len(LRS), (kind, tau, method)
    c = [x for x in c if x[0] is not None]
    return min(c) if c else (None, None)


fast = {(t, m, thr): fastest('normal', t, m, thr) for t in taus for m in METHODS for thr in THRS + ['0.001']}

rows = []
for i, t in enumerate(taus):
    cells = []
    for thr in THRS:
        vals = [fast[(t, m, thr)][0] for m in METHODS]
        lo = min((v for v in vals if v is not None), default=None)
        for m, v in zip(METHODS, vals):
            s = '--' if v is None else (f'$\\mathbf{{{v}}}$' if v == lo else f'${v}$')
            cells.append(('\\cellcolor{oursbg}' if m == 'ours_noT' else '') + s)
    z = '\\rowcolor{zebrabg}' if i % 2 else '\\rowcolor{otherbg}'
    rows.append(f'{z}{tau_tex(t)} & ' + ' & '.join(cells) + '\\\\')
open(OUT, 'w').write('\n'.join(rows) + '\n')
print('rows written to', os.path.relpath(OUT, ROOT))

# ---- the table, with the step size of every entry
print('steps to error (step size), real modes, fastest step size per method and threshold')
for thr in THRS:
    print(f'== error {float(thr):g}')
    print('tau     ' + ''.join(f'{NAMES[m]:>18s}' for m in METHODS))
    for t in taus:
        print(f'{t:<8g}' + ''.join(f'{"--" if h is None else f"{h} ({lr:g})":>18s}'
                                   for h, lr in (fast[(t, m, thr)] for m in METHODS)))

# ---- numbers quoted in the text
O = 'ours_noT'
print('\nCorrelationAdam reaches both thresholds at every tau:', all(fast[(t, O, thr)][0] is not None
                                                                  for t in taus for thr in THRS))
print('largest tau at which each method reaches the threshold within 2000 steps:')
for thr in THRS:
    print(f'   {float(thr):g}: ' + ', '.join(f'{NAMES[m]} {max((t for t in taus if fast[(t, m, thr)][0] is not None), default=None)}'
                                         for m in METHODS))
print('fastest step size of CorrelationAdam per tau (1e-2 / 1e-4):',
      {t: (fast[(t, O, '0.01')][1], fast[(t, O, '0.0001')][1]) for t in taus})
print('further steps of CorrelationAdam from 1e-2 to 1e-4 (same run when both step sizes agree):')
for t in taus:
    (h2, l2), (h4, l4) = fast[(t, O, '0.01')], fast[(t, O, '0.0001')]
    print(f'   tau={t:g}: {h4} - {h2} = {h4 - h2} steps, step sizes {l2:g} / {l4:g}', 'same run' if l2 == l4 else 'DIFFERENT RUNS')
print('fewest steps of any baseline vs CorrelationAdam:')
for thr in THRS:
    for t in taus:
        b = [(fast[(t, m, thr)][0], m) for m in METHODS[:-1] if fast[(t, m, thr)][0] is not None]
        o = fast[(t, O, thr)][0]
        if b:
            hb, mb = min(b)
            print(f'   {float(thr):g} tau={t:g}: best baseline {NAMES[mb]} {hb}, CorrelationAdam {o}, ratio {hb / o:.1f}')
        else:
            print(f'   {float(thr):g} tau={t:g}: no baseline reaches it; CorrelationAdam {o}')
print('growth of the steps of CorrelationAdam from tau=300 to tau=1e4 (exponent of a power law through the two points):')
for thr in ['0.01', '0.001', '0.0001']:
    a, b = fast[(300.0, O, thr)][0], fast[(10000.0, O, thr)][0]
    print(f'   {float(thr):g}: {a} -> {b}, factor {b / a:.1f} for a {10000 / 300:.1f}-fold timescale, '
          f'exponent {math.log(b / a) / math.log(10000 / 300):.2f}')
print('check against Figure 3d (steps to 1e-3, fastest step size):',
      {t: fast[(t, O, '0.001')][0] for t in taus})

# ---- the entries are first passages: what the fastest run does afterwards (recorded every 5 steps, hist[j] = step 5j)
print('\nafter the first passage, fastest run of each entry: lowest recorded error before the passage back above the '
      'threshold, first recorded step back above it, highest recorded error afterwards, |final|')
for thr in THRS:
    for t in taus:
        for m in METHODS:
            h, lr = fast[(t, m, thr)]
            if h is None: continue
            r = runs[('normal', t, m, lr)]
            a = [abs(x) for x in r['hist']]
            j0 = h // 5 + 1
            back = next((j for j in range(j0, len(a)) if a[j] >= float(thr)), None)
            low = min(a[j0:back] if back is not None else a[j0:], default=float('nan'))
            print(f'   {float(thr):g} tau={t:<6g} {NAMES[m]:15s} lr={lr:<6g} hit {h:<5d} '
                  f'lowest before rising {low:.1e}; back above at step {None if back is None else 5 * back}; '
                  f'highest afterwards {max(a[j0:]):.1e}; |final| {abs(r["final"]):.2e}')
print('|final| of CorrelationAdam at tau=100 (real) for every step size:',
      {lr: f'{abs(runs[("normal", 100.0, O, lr)]["final"]):.1e}' for lr in LRS})
