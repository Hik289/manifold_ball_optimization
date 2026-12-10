"""Appendix table: how many of the five step sizes reach a given error on every teacher recurrence, and every number
quoted in the text next to it (Appendix app:res-lr, after the paragraph on Figure fig:lr).

Final error of a run: the lowest relative error over the last 20 of its 2000 steps, the field 'final' written by
experiments/run_teacher.py and used by fig_teacher.py and fig_lr.py, in absolute value (round-off can make the
computed loss slightly negative). A run whose weight reaches spectral norm one in floating point stops early
(teacher_pop.run appends NaN and breaks; its recorded history, every 5th step, then has fewer than 400 entries); it
has no error at step 2000 and counts as reaching no error. This happens only to eight runs of the fixed chart at
step size 1e-1, whose 'final' values are above 0.2, so the counts are the same with the convention of fig_teacher.py.
Counts: number of the five step sizes 1e-3, 3e-3, 1e-2, 3e-2, 1e-1 whose final error is below 1e-3, 1e-6 and 1e-13
(double precision, the gray band of fig_teacher.py and fig_lr.py), per teacher type, timescale and method.
Writes the table rows to figures/out/tables/appx_lr_counts_rows.tex (as make_app_hits_table.py). The table has the
real-mode and oscillatory teachers; the non-normal teachers are no longer reported in the paper, and the script only
prints their counts (sections 7 and P2 of its output)."""
import glob, json, math, os
from paths import ROOT, results_path, TABLES

OUT = os.path.join(TABLES, 'appx_lr_counts_rows.tex')
LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
THRS = [1e-3, 1e-6, 1e-13]                     # 1e-13: double precision
KINDS = [('normal', 'Real modes'), ('rotation', 'Oscillatory modes'), ('nonnormal', 'Non-normal teachers')]
METHODS = ['proj', 'sn', 'chart', 'ours_noT']   # data key 'ours_noT' is CorrelationAdam (Moebius frame)
BASE = METHODS[:-1]
O = 'ours_noT'
NAMES = {'proj': 'Projected Adam', 'sn': 'Spectral normalization', 'chart': 'Fixed chart', O: 'CorrelationAdam'}
KNAME = dict(KINDS)
TABLE_KINDS = KINDS[:2]                        # the table: real and oscillatory modes (not the non-normal teachers)
STEPS, EVERY = 2000, 5


# ---- formatting (text-mode numbers, as in the house style: 10\tneg{3}, 3$\cdot$10\tneg{3})
def pow_txt(x, sign):
    """x = c * 10^e with c in {1, 3}: '10\\tneg{e}' or '3$\\cdot$10\\tneg{e}' (sign '-' or '+')."""
    e = int(math.floor(math.log10(x) + 1e-9)); c = round(x / 10 ** e)
    mac = '\\tneg' if sign == '-' else '\\tpos'
    p = f'10{mac}{{{abs(e)}}}'
    return p if c == 1 else f'{c}$\\cdot${p}'


def lr_txt(lr): return pow_txt(lr, '-')


def tau_txt(t):
    """10, 30, 10^2, 3.10^2, ... in text mode."""
    return f'{int(t)}' if t < 100 else pow_txt(t, '+')


def err_txt(x):
    """Two significant digits: a decimal from 0.01 on, m.m$\\cdot$10\\tneg{k} below."""
    if not math.isfinite(x): return 'n/a'
    if x >= 0.01:
        d = max(0, 1 - int(math.floor(math.log10(x))))
        return f'{x:.{d}f}'
    e = int(math.floor(math.log10(x))); m = round(x / 10 ** e, 1)
    if m >= 10: m, e = 1.0, e + 1
    return f'{m:.1f}$\\cdot$10\\tneg{{{-e}}}'


def lrs_txt(lrs):
    """A list of grid step sizes as a range of consecutive grid points ('3e-3 to 3e-2'), or 'none'."""
    if not lrs: return 'none'
    idx = [LRS.index(l) for l in lrs]
    assert idx == list(range(idx[0], idx[-1] + 1)), ('not a contiguous range', lrs)
    if len(lrs) == len(LRS): return 'all five'
    return lr_txt(lrs[0]) if len(lrs) == 1 else f'{lr_txt(lrs[0])} to {lr_txt(lrs[-1])}'


# ---- data
runs = {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    k = (a['kind'], float(a['tau']), a['method'], a['lr'])
    assert k not in runs and a['steps'] == STEPS, f
    runs[k] = r
taus = sorted(set(k[1] for k in runs))
print(f'{len(runs)} teacher runs; kinds {sorted(set(k[0] for k in runs))}; taus {taus}; '
      f'methods {sorted(set(k[2] for k in runs))}; step sizes {sorted(set(k[3] for k in runs))}')

early = []


def final_err(kind, t, m, lr):
    """|lowest relative error over the last 20 of 2000 steps|; inf for a run that stopped before step 2000."""
    r = runs[(kind, t, m, lr)]; h = r['hist']
    complete = len(h) == STEPS // EVERY and all(x == x for x in h)
    if not complete:
        early.append((kind, t, m, lr, EVERY * (len(h) - 1), r['final']))
        return math.inf
    assert r['final'] <= min(h[-4:]), (kind, t, m, lr)   # recorded steps 1980..1995 lie in the last 20
    return abs(r['final'])


E = {(kind, t, m, lr): final_err(kind, t, m, lr) for kind, _ in KINDS for t in taus for m in METHODS for lr in LRS}
cnt = {(kind, t, m, thr): sum(E[(kind, t, m, lr)] < thr for lr in LRS)
       for kind, _ in KINDS for t in taus for m in METHODS for thr in THRS}
print('runs that stopped before step 2000 (kind, tau, method, step size, last recorded step, stored final):')
for x in sorted(early): print('  ', x)
print('every one of them has a stored final above 1e-3, so the counts equal those with the stored finals:',
      all(x[5] >= max(THRS) for x in early))

# ---- table rows
rows = []
for kind, label in TABLE_KINDS:
    rows.append(f'\\rowcolor{{groupbg}}\\multicolumn{{{1 + len(METHODS) * len(THRS)}}}{{l}}{{\\emph{{{label}}}}}\\\\')
    for i, t in enumerate(taus):
        cells = []
        for m in METHODS:
            for thr in THRS:
                c = cnt[(kind, t, m, thr)]
                top = max(cnt[(kind, t, mm, thr)] for mm in METHODS)
                s = f'\\textbf{{{c}}}' if c == top and c > 0 else f'{c}'
                cells.append(('\\cellcolor{oursbg}' if m == O else '') + s)
        z = '\\rowcolor{zebrabg}' if i % 2 else '\\rowcolor{otherbg}'
        rows.append(f'{z}{tau_txt(t)} & ' + ' & '.join(cells) + '\\\\')
open(OUT, 'w').write('\n'.join(rows) + '\n')
print('rows written to', os.path.relpath(OUT, ROOT))

# ---- 1. every final error behind the table
print('\n== 1. final error (lowest relative error over the last 20 of 2000 steps; inf = stopped early), '
      'step sizes ' + ', '.join(f'{lr:g}' for lr in LRS))
for kind, label in KINDS:
    print(f'-- {label}')
    for t in taus:
        for m in METHODS:
            print(f'   tau={t:<7g} {NAMES[m]:24s}' + ''.join(f'{E[(kind, t, m, lr)]:10.1e}' for lr in LRS))

# ---- 2. the table
print('\n== 2. TABLE: number of the five step sizes whose final error is below 1e-3 / 1e-6 / 1e-13')
print('                ' + ''.join(f'{NAMES[m][:15]:>17s}' for m in METHODS))
for kind, label in KINDS:
    print(f'-- {label}')
    for t in taus:
        print(f'   tau={t:<8g}' + ''.join(f'{"/".join(str(cnt[(kind, t, m, thr)]) for thr in THRS):>17s}'
                                        for m in METHODS))

# ---- 3. teachers on which a method reaches an error with at least one step size, and with all five
print('\n== 3. teachers on which each method reaches the error with >=1 step size / with all five step sizes')
GROUPS = [('real', ['normal']), ('oscillatory', ['rotation']), ('real+oscillatory', ['normal', 'rotation']),
          ('non-normal', ['nonnormal']), ('all', ['normal', 'rotation', 'nonnormal'])]
for thr in THRS:
    print(f'-- error below {thr:g}')
    for gname, kinds in GROUPS:
        n = len(kinds) * len(taus)
        print(f'   {gname:17s} ({n:2d} teachers): ' + '; '.join(
            f'{NAMES[m]} {sum(cnt[(k, t, m, thr)] >= 1 for k in kinds for t in taus)} / '
            f'{sum(cnt[(k, t, m, thr)] == len(LRS) for k in kinds for t in taus)}' for m in METHODS))
print('teachers with all five step sizes below 1e-3:')
for m in METHODS:
    print(f'   {NAMES[m]:24s}', [(KNAME[k], t) for k, _ in KINDS for t in taus if cnt[(k, t, m, 1e-3)] == len(LRS)])
print('timescales at which each method reaches 1e-3 with at least one step size:')
for k, label in KINDS:
    for m in METHODS:
        print(f'   {label:18s} {NAMES[m]:24s}', [t for t in taus if cnt[(k, t, m, 1e-3)] >= 1])
print('real and oscillatory modes, tau >= 300: some baseline reaches 1e-3 with some step size:',
      any(cnt[(k, t, m, 1e-3)] >= 1 for k in ['normal', 'rotation'] for t in taus if t >= 300 for m in BASE))
print('runs below the error, summed over the seven timescales (of 35 per method and teacher type):')
for thr in THRS:
    for k, label in KINDS:
        print(f'   {thr:g} {label:18s}' + ''.join(f'  {NAMES[m]} {sum(cnt[(k, t, m, thr)] for t in taus)}' for m in METHODS))
    print(f'   {thr:g} {"real+oscillatory":18s}' + ''.join(
        f'  {NAMES[m]} {sum(cnt[(k, t, m, thr)] for k in ["normal", "rotation"] for t in taus)} of 70' for m in METHODS))

# ---- 4. rows where a baseline has a larger count than CorrelationAdam
print('\n== 4. rows where some baseline has a larger count than CorrelationAdam (kind, tau, baseline, its count, ours):')
for thr in THRS:
    for k, label in KINDS:
        hits = [(t, NAMES[m], cnt[(k, t, m, thr)], cnt[(k, t, O, thr)]) for t in taus for m in BASE
                if cnt[(k, t, m, thr)] > cnt[(k, t, O, thr)]]
        print(f'   {thr:g} {label:18s} {hits}')
print('CorrelationAdam has the largest count (ties included) at every timescale, error 1e-3:',
      {label: all(cnt[(k, t, O, 1e-3)] >= max(cnt[(k, t, m, 1e-3)] for m in BASE) for t in taus) for k, label in KINDS})

# ---- 5. the claim of Section 5 and Appendix app:res-lr: real modes, tau = 100
print('\n== 5. claim: on the real-mode teacher with tau=100, CorrelationAdam reaches double precision for every step '
      'size from 3e-3 to 3e-2, while no step size brings projection or spectral normalization below 1e-2')
t = 100.0
for m in METHODS:
    print(f'   {NAMES[m]:24s}' + ''.join(f'  {lr:g}: {E[("normal", t, m, lr)]:.2e} ({err_txt(E[("normal", t, m, lr)])})'
                                        for lr in LRS))
dp = [lr for lr in LRS if E[('normal', t, O, lr)] < 1e-13]
lo = {m: min(E[('normal', t, m, lr)] for lr in LRS) for m in ['proj', 'sn']}
hi = {m: max(E[('normal', t, m, lr)] for lr in LRS) for m in ['proj', 'sn']}
dpmax = max(E[('normal', t, O, lr)] for lr in dp)
print('   CorrelationAdam step sizes below 1e-13:', dp, '=', lrs_txt(dp),
      f'; largest of their errors {dpmax:.2e} ({err_txt(dpmax)})')
print('   lowest / highest final error over the five step sizes: ' + '; '.join(
    f'{NAMES[m]} {lo[m]:.3f} ({err_txt(lo[m])}) / {hi[m]:.3f} ({err_txt(hi[m])})' for m in lo))
print('   CLAIM HOLDS:', dp == [3e-3, 1e-2, 3e-2] and all(v >= 1e-2 for v in lo.values()))

# ---- 6. step sizes at which CorrelationAdam reaches double precision (and 1e-6, 1e-3), every teacher
print('\n== 6. step sizes at which CorrelationAdam ends below the error, per teacher (all are contiguous ranges of the grid)')
for k, label in KINDS:
    print(f'-- {label}')
    for t in taus:
        b = min(LRS, key=lambda lr: E[(k, t, O, lr)])
        print(f'   tau={t:<7g}' + ''.join(
            f'  <{thr:g}: {lrs_txt([lr for lr in LRS if E[(k, t, O, lr)] < thr])} [{cnt[(k, t, O, thr)]}]' for thr in THRS)
            + f'   best step size {b:g}, error {E[(k, t, O, b)]:.2e} ({err_txt(E[(k, t, O, b)])})')
print('one step size for all timescales: largest tau up to which a step size keeps the error below the threshold '
      'at every timescale (None: not even at tau=10)')
for k, label in KINDS:
    for m in METHODS:
        s = []
        for lr in LRS:
            for thr in THRS:
                upto = max((tt for tt in taus if all(E[(k, x, m, lr)] < thr for x in taus if x <= tt)), default=None)
                s.append(f'{lr:g}<{thr:g}:{upto:g}' if upto else f'{lr:g}<{thr:g}:None')
        print(f'   {label:18s} {NAMES[m]:24s}', ' '.join(s))
print('CorrelationAdam, real modes, step size 1e-2: final error at each tau:',
      {t: f'{E[("normal", t, O, 1e-2)]:.1e} ({err_txt(E[("normal", t, O, 1e-2)])})' for t in taus})
ndp = [cnt[('normal', t, O, 1e-13)] for t in taus]
print('CorrelationAdam, real modes: number of step sizes at double precision per tau', ndp,
      '; non-increasing from tau=30 on:', all(a >= b for a, b in zip(ndp[1:], ndp[2:])))

# ---- 7. non-normal teachers
print('\n== 7. non-normal teachers (not reported in the paper)')
for m in METHODS:
    c = [cnt[('nonnormal', t, m, 1e-3)] for t in taus]
    print(f'   {NAMES[m]:24s} counts below 1e-3 per tau {c}: min {min(c)}, max {max(c)}, total {sum(c)} of 35')
print('   timescales at which CorrelationAdam has a smaller count below 1e-3 than every baseline:',
      [t for t in taus if cnt[('nonnormal', t, O, 1e-3)] < min(cnt[('nonnormal', t, m, 1e-3)] for m in BASE)])
print('   timescales at which CorrelationAdam has the smallest count below 1e-3, ties included:',
      [t for t in taus if cnt[('nonnormal', t, O, 1e-3)] <= min(cnt[('nonnormal', t, m, 1e-3)] for m in BASE)])
print('   timescales at which CorrelationAdam has no step size below 1e-3:',
      [t for t in taus if cnt[('nonnormal', t, O, 1e-3)] == 0])
for t in taus:
    b = {m: min(E[('nonnormal', t, m, lr)] for lr in LRS) for m in METHODS}
    print(f'   tau={t:<7g} best final error ' + '; '.join(f'{NAMES[m]} {b[m]:.2e} ({err_txt(b[m])})' for m in METHODS))
for thr in [1e-6, 1e-13]:
    print(f'   counts below {thr:g} per tau: ' + '; '.join(
        f'{NAMES[m]} {[cnt[("nonnormal", t, m, thr)] for t in taus]}' for m in METHODS))

# ---- 8. the numbers of the text, in the order in which they appear (all computed above, nothing typed by hand)
print('\n== 8. numbers quoted in the text, in order')
RO, NN = ['normal', 'rotation'], ['nonnormal']


def teachers(kinds, m, need):
    """Teachers of the given types on which method m has at least `need` step sizes below 1e-3."""
    return sum(cnt[(k, t, m, 1e-3)] >= need for k in kinds for t in taus)


def runs_below(kinds, m): return sum(cnt[(k, t, m, 1e-3)] for k in kinds for t in taus)


print('P1 real+oscillatory teachers:', len(RO) * len(taus))
print('P1 reached with >=1 / all five step sizes: ' + '; '.join(
    f'{NAMES[m]} {teachers(RO, m, 1)} and {teachers(RO, m, len(LRS))}' for m in [O] + BASE))
print('P1 CorrelationAdam all five at:', [(KNAME[k], t) for k in RO for t in taus if cnt[(k, t, O, 1e-3)] == len(LRS)])
print('P1 runs below 1e-3 (of %d): ' % (len(RO) * len(taus) * len(LRS)) + '; '.join(
    f'{NAMES[m]} {runs_below(RO, m)}' for m in [O] + BASE))
t300 = min(t for t in taus if not any(cnt[(k, tt, m, 1e-3)] for k in RO for tt in taus if tt >= t for m in BASE))
print('P1 smallest tau from which no baseline reaches 1e-3 with any step size (real, oscillatory):', t300)
print('P1 CorrelationAdam reaches 1e-3 at: real', [t for t in taus if cnt[('normal', t, O, 1e-3)]],
      '; oscillatory up to', max(t for t in taus if cnt[('rotation', t, O, 1e-3)]))
more = [(KNAME[k], t, NAMES[m], cnt[(k, t, m, 1e-3)], cnt[(k, t, O, 1e-3)]) for k in RO for t in taus for m in BASE
        if cnt[(k, t, m, 1e-3)] > cnt[(k, t, O, 1e-3)]]
print('P1 baseline with a larger count than CorrelationAdam at 1e-3 (real, oscillatory):', more,
      '; number of such teachers:', len({(x[0], x[1]) for x in more}), 'of', len(RO) * len(taus))
print(f'P1 tau=100, real: CorrelationAdam at double precision with {lrs_txt(dp)}, at most {err_txt(dpmax)}; '
      f'with 1e-3 {err_txt(E[("normal", 100.0, O, 1e-3)])}; with 1e-1 {err_txt(E[("normal", 100.0, O, 1e-1)])}; '
      f'projected Adam and spectral normalization at least {err_txt(min(lo.values()))}')
print('P1 double-precision step sizes of CorrelationAdam, real modes: ' + '; '.join(
    f'tau={t:g}: {lrs_txt([lr for lr in LRS if E[("normal", t, O, lr)] < 1e-13])}' for t in taus)
    + f'; at tau=1e4, 1e-2 ends at {err_txt(E[("normal", 10000.0, O, 1e-2)])}')
dps = [{lr for lr in LRS if E[('normal', t, O, lr)] < 1e-13} for t in taus if t >= 30]
print('P1 from tau=30 on, each double-precision range of CorrelationAdam (real modes) contains the next one '
      '(the range never widens):', all(b <= a for a, b in zip(dps, dps[1:])))
up = max(tt for tt in taus if all(E[('normal', x, O, 1e-2)] < 1e-13 for x in taus if x <= tt))
print(f'P1 step size 1e-2 at double precision on every real-mode teacher up to tau={up:g}; largest tau at which '
      'projected Adam / spectral normalization reach 1e-3 with real modes:',
      [max(t for t in taus if cnt[('normal', t, m, 1e-3)]) for m in ['proj', 'sn']])
print('P2 non-normal: every baseline reaches 1e-3 at all seven timescales:',
      all(cnt[('nonnormal', t, m, 1e-3)] >= 1 for t in taus for m in BASE),
      '; fewest step sizes per baseline:', [min(cnt[('nonnormal', t, m, 1e-3)] for t in taus) for m in BASE],
      '; runs below 1e-3 (of 35):', [runs_below(NN, m) for m in BASE], 'against', runs_below(NN, O))
print('P2 CorrelationAdam all five at tau', [t for t in taus if cnt[('nonnormal', t, O, 1e-3)] == len(LRS)],
      '; fewer than every baseline at', [t for t in taus if cnt[('nonnormal', t, O, 1e-3)]
                                         < min(cnt[('nonnormal', t, m, 1e-3)] for m in BASE)],
      '; none at', [t for t in taus if cnt[('nonnormal', t, O, 1e-3)] == 0],
      '; best final errors there', [err_txt(min(E[('nonnormal', t, O, lr)] for lr in LRS))
                                    for t in taus if cnt[('nonnormal', t, O, 1e-3)] == 0])
print('P2 all %d teachers, reached with >=1 / all five step sizes: ' % (3 * len(taus)) + '; '.join(
    f'{NAMES[m]} {teachers(RO + NN, m, 1)} / {teachers(RO + NN, m, len(LRS))}' for m in [O, 'chart', 'proj', 'sn']))
print('caption: runs that stopped before step 2000:', len(early), 'all fixed chart:',
      all(x[2] == 'chart' for x in early), '; step sizes', sorted(set(x[3] for x in early)),
      '; teacher types', sorted(set(KNAME[x[0]] for x in early)), '; smallest tau', min(x[1] for x in early))
