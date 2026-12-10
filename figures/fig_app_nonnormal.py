"""Appendix figure: non-normal teachers (singular values near one, short memory).
(a) lowest relative error over the last 20 of 2000 steps at the best step size of the grid, and
(b) steps to relative error 1e-3 at the fastest step size, against the teacher timescale tau_star.
Selection rules, axes and markers as in fig_teacher.py. Prints every number quoted in the appendix text."""
import json, glob, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from matplotlib.transforms import ScaledTranslation
from style import setup, COLOR, MPL_NAME, NAME, FULL, panel_label, fit_and_save
from paths import results_path
setup()

# ---- relative-error axis, drawn identically in fig_teacher.py, fig_teacher_ablation.py and fig_lr.py
FLOOR = 1e-17                     # only keeps log(0) finite; every error is plotted as computed
YLIM = (3e-18, 3)
PREC = 1e-13                      # band: errors at the precision of double arithmetic


def rel_err(v):
    """|final relative error| of a run (the last loss can be a tiny negative number from round-off)."""
    return max(abs(v), FLOOR) if math.isfinite(v) else 1.0


def rel_err_axis(ax):
    ax.set_yscale('log'); ax.set_ylim(*YLIM)
    ax.yaxis.set_major_locator(FixedLocator([1e0, 1e-4, 1e-8, 1e-12, 1e-16]))
    ax.yaxis.set_minor_locator(FixedLocator(10.0 ** np.arange(-17, 1)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhspan(YLIM[0], PREC, color='#e6e6e6', lw=0, zorder=0)


# ---- methods, styled as in fig_teacher.py: projected Adam (open squares) is drawn above spectral normalization
METHODS = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours_noT', 'ours')]
BASE = [k for k, _ in METHODS[:-1]]
SQ = dict(marker='s', ms=4.4, mfc='none', mew=0.9)


def draw(ax, xs, ys, sty):
    c = COLOR[sty]
    if sty == 'proj':
        ax.plot(xs, ys, color=c, lw=1.1, zorder=1.9)
        ax.plot(xs, ys, ls='none', color=c, zorder=2.6, **SQ)
    else:
        ax.plot(xs, ys, marker='o', ms=3, color=c, lw=1.6 if sty == 'ours' else 1.1, zorder=3 if sty == 'ours' else 2)


def handle(sty):
    c = COLOR[sty]
    if sty == 'proj': return Line2D([], [], color=c, lw=1.1, **SQ)
    return Line2D([], [], color=c, marker='o', ms=3, lw=1.6 if sty == 'ours' else 1.1)


# ---- data: same rules as fig_teacher.py -- best step size = smallest |final|, fastest = min of hits over step sizes
KIND, THR, BUDGET = 'nonnormal', '0.001', 2000
best, best_lr, fastest, fast_lr, steps, grid = {}, {}, {}, {}, set(), {}
for f in sorted(glob.glob(results_path('teacher', '*.json'))):
    r = json.load(open(f)); a = r['args']
    if a['kind'] != KIND: continue
    k = (float(a['tau']), a['method']); steps.add(a['steps']); grid.setdefault(k, set()).add(a['lr'])
    e = abs(r['final']) if math.isfinite(r['final']) else math.inf
    if e < best.get(k, math.inf): best[k], best_lr[k] = e, a['lr']
    h = r['hits'].get(THR)
    if h is not None and h < fastest.get(k, math.inf): fastest[k], fast_lr[k] = h, a['lr']
taus = sorted(set(k[0] for k in best))
assert steps == {BUDGET}, steps

fig, axes = plt.subplots(1, 2, figsize=(FULL * 0.72, 1.6))
ax = axes[0]
for key, sty in METHODS:
    xs = [t for t in taus if (t, key) in best]
    draw(ax, xs, [rel_err(best[(t, key)]) for t in xs], sty)
ax.set_xscale('log'); rel_err_axis(ax)
ax.set_xlabel(r'Teacher timescale $\tau_\star$'); ax.set_ylabel('Relative error')
panel_label(ax, '(a) Error after 2000 steps')

# (b) steps to 1e-3; runs that never get there within the budget are crosses above the budget line, 5 pt apart
# as in fig_teacher.py, but only methods that miss somewhere get a row (here only CorrelationAdam, in the first row)
ax = axes[1]; row = 0
for key, sty in METHODS:
    xs, ys, miss = [], [], []
    for t in taus:
        if (t, key) not in best: continue
        h = fastest.get((t, key))
        if h is None: miss.append(t)
        else: xs.append(t); ys.append(max(h, 1))   # h steps taken: hist[k] is the error of W_k, before step k
    draw(ax, xs, ys, sty)
    if miss:
        up = ax.transData + ScaledTranslation(0, (4.5 + 5 * row) / 72, fig.dpi_scale_trans)
        ax.plot(miss, [BUDGET] * len(miss), ls='none', marker='x', ms=3.4, mew=0.85, color=COLOR[sty],
                transform=up, zorder=3)
        row += 1
ax.axhline(BUDGET, color='#b0b0b0', lw=0.6, ls='--'); ax.text(11, 1450, 'step budget', fontsize=6.5, color='#808080')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(30, 1.2e4)
ax.set_yticks([1e2, 1e3])        # the scale ends at the budget; above it only the crosses
ax.set_yticks([k * 10.0 ** j for j in (1, 2, 3) for k in range(2, 10) if 30 <= k * 10 ** j <= BUDGET], minor=True)
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r'Teacher timescale $\tau_\star$'); ax.set_ylabel(r'Steps to error $10^{-3}$')
panel_label(ax, '(b) Cost of learning the teacher')

fig.legend([handle(s) for _, s in METHODS], [MPL_NAME[s] for _, s in METHODS], loc='upper center', ncol=4,
           bbox_to_anchor=(0.5, 1.10), handlelength=1.6, columnspacing=1.0)
fit_and_save(fig, 'fig_app_nonnormal', FULL * 0.72, 1.675, relayout=lambda f: f.tight_layout(w_pad=1.2))


# ---- every number used in the text and caption
def two(x):
    """Two significant digits, as quoted in the text."""
    return '%.1e' % x


def lr_s(lr):
    return '%g' % lr


short = {'proj': 'Proj', 'sn': 'SN', 'chart': 'Chart', 'ours_noT': 'Ours'}
print(f'kind={KIND}  steps per run={BUDGET}  timescales={[int(t) for t in taus]}  methods={[k for k, _ in METHODS]}')
grids = {tuple(sorted(grid[(t, k)])) for t in taus for k, _ in METHODS}
print(f'step-size grid of every (timescale, method): {grids} ({len(next(iter(grids)))} step sizes, one run each)')
print('\n(a) lowest relative error at the best step size [best step size]')
print('tau     ' + ''.join(f'{short[k]:>22}' for k, _ in METHODS))
for t in taus:
    print(f'{int(t):<8}' + ''.join(f'{two(best[(t, k)]):>12} [{lr_s(best_lr[(t, k)]):>6}]' for k, _ in METHODS))
print(f'\n(b) fastest steps to relative error {THR} [fastest step size]; None = no step size reaches it in {BUDGET} steps')
print('tau     ' + ''.join(f'{short[k]:>22}' for k, _ in METHODS))
for t in taus:
    cell = lambda k: (f'{fastest[(t, k)]:>12} [{lr_s(fast_lr[(t, k)]):>6}]' if (t, k) in fastest else f'{"None":>12} {"":>8}')
    print(f'{int(t):<8}' + ''.join(cell(k) for k, _ in METHODS))

print('\nlargest error over all timescales, per method:')
for k, _ in METHODS:
    t = max(taus, key=lambda t: best[(t, k)])
    print(f'  {NAME[dict(METHODS)[k]]:<26} {two(best[(t, k)])} at tau={int(t)}')
print('timescales at which each method is below 1e-13 (double precision band):')
for k, _ in METHODS:
    print(f'  {NAME[dict(METHODS)[k]]:<26} {[int(t) for t in taus if best[(t, k)] < PREC]}')
print('largest fastest-step count over timescales, per method (None counts as missing):')
for k, _ in METHODS:
    hs = [(fastest[(t, k)], t) for t in taus if (t, k) in fastest]
    miss = [int(t) for t in taus if (t, k) not in fastest]
    print(f'  {NAME[dict(METHODS)[k]]:<26} max {max(hs)[0]} at tau={int(max(hs)[1])}; never reaches {THR} at tau={miss}')

print('\nper timescale: rank of CorrelationAdam and comparison with each baseline')
for t in taus:
    o_e, o_h = best[(t, 'ours_noT')], fastest.get((t, 'ours_noT'))
    more_acc = [b for b in BASE if best[(t, b)] < o_e]
    faster = [b for b in BASE if (t, b) in fastest and (o_h is None or fastest[(t, b)] < o_h)]
    slower = [b for b in BASE if b not in faster]
    fb = min(BASE, key=lambda b: fastest.get((t, b), math.inf))
    ratio = (o_h / fastest[(t, fb)]) if o_h is not None else None
    print(f'  tau={int(t):<6} error {two(o_e)}: baselines more accurate {more_acc}; largest error of the four: '
          f'{o_e >= max(best[(t, b)] for b in BASE)}')
    print(f'  {"":<10} steps {o_h}: baselines faster {faster}, not faster {slower}; fastest baseline {fb} '
          f'({fastest[(t, fb)]} steps); ratio ours/fastest baseline = {"%.2f" % ratio if ratio else "n/a"}; '
          f'slowest of the four: {all(b in faster for b in BASE)}')

# the statement of Appendix app:limitations: "every baseline converges faster than CorrelationAdam"
ok = [int(t) for t in taus if all((t, b) in fastest and (fastest.get((t, 'ours_noT')) is None or
                                                          fastest[(t, b)] < fastest[(t, 'ours_noT')]) for b in BASE)]
print(f'\n"every baseline reaches {THR} in fewer steps than CorrelationAdam" holds at tau = {ok}; '
      f'fails at tau = {[int(t) for t in taus if int(t) not in ok]}')
for t in taus:
    for b in BASE:
        if (t, 'ours_noT') in fastest and ((t, b) not in fastest or fastest[(t, b)] > fastest[(t, 'ours_noT')]):
            print(f'  exception: tau={int(t)} {NAME[b]} needs {fastest.get((t, b))} steps, CorrelationAdam '
                  f'{fastest[(t, "ours_noT")]}')
lo = [int(t) for t in taus if best[(t, 'ours_noT')] < best[(t, 'chart')]]
print(f'CorrelationAdam ends below the fixed chart at tau = {lo}')
ratios = [fastest[(t, 'ours_noT')] / min(fastest[(t, b)] for b in BASE if (t, b) in fastest)
          for t in taus if (t, 'ours_noT') in fastest]
print(f'ratio of steps (ours / fastest baseline) where ours reaches {THR}: '
      f'{["%.2f" % x for x in ratios]} -> {min(ratios):.1f} to {max(ratios):.1f}')

# coarser and finer thresholds (fastest run over the step sizes), and where the gap to the baselines opens
print('\nfastest steps to other thresholds (None = never), per method, over timescales', [int(t) for t in taus])
fast_thr = {}
for thr in ['0.1', '0.01', '0.0001']:
    print(f' threshold {thr}')
    for k, _ in METHODS:
        hs = []
        for t in taus:
            v = [json.load(open(f))['hits'].get(thr)
                 for f in glob.glob(results_path('teacher', f'{KIND}_{int(t)}_{k}_[0-9]*.json'))]
            v = [x for x in v if x is not None]
            hs.append(min(v) if v else None)
        fast_thr[(thr, k)] = hs
        print(f'   {short[k]:<6} {hs}')
o = fast_thr[('0.1', 'ours_noT')]
fb = [min(fast_thr[('0.1', b)][i] for b in BASE) for i in range(len(taus))]
print(f'threshold 0.1: CorrelationAdam needs {min(o)} to {max(o)} steps; minus the fastest baseline: '
      f'{[a - b for a, b in zip(o, fb)]} -> at most {max(a - b for a, b in zip(o, fb))} steps behind')
