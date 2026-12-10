"""Figure: identification of teacher recurrences with long memories (exact population loss)."""
import json, glob, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from matplotlib.transforms import ScaledTranslation
from style import setup, COLOR, MPL_NAME, FULL, panel_label, fit_and_save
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


# ---- methods: projected Adam (open squares) is drawn above spectral normalization, with which it often coincides
METHODS = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours_noT', 'ours')]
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


# ---- data: each method at its best step size of the grid (smallest final error), its fastest run to 1e-3,
# and every run of the step-size grid
best, fastest, sweep = {}, {}, {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    k = (a['kind'], float(a['tau']), a['method'])
    e = abs(r['final']) if math.isfinite(r['final']) else math.inf
    best[k] = min(best.get(k, math.inf), e)
    sweep[k + (a['lr'],)] = r['final']
    h = r['hits'].get('0.001')
    if h is not None: fastest[k] = min(fastest.get(k, h), h)
taus = sorted(set(k[1] for k in best))
LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SWEEP_TAU = 1000.0                # (c): the step-size grid for real modes at this teacher timescale

fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.6))
for ax, kind, title in [(axes[0], 'normal', '(a) Real modes'), (axes[1], 'rotation', '(b) Oscillatory modes')]:
    for key, sty in METHODS:
        xs = [t for t in taus if (kind, t, key) in best]
        draw(ax, xs, [rel_err(best[(kind, t, key)]) for t in xs], sty)
    ax.set_xscale('log'); rel_err_axis(ax); ax.set_xticks([1e1, 1e2, 1e3, 1e4])
    ax.set_xlabel(r'Teacher timescale $\tau_\star$'); panel_label(ax, title)
axes[0].set_ylabel('Relative error')

# (c) final error against the step size for real modes at tau = 1e3 (the grid of the appendix figure fig_lr)
ax = axes[2]
for key, sty in METHODS:
    xs = [lr for lr in LRS if ('normal', SWEEP_TAU, key, lr) in sweep]
    draw(ax, xs, [rel_err(sweep[('normal', SWEEP_TAU, key, lr)]) for lr in xs], sty)
ax.set_xscale('log'); rel_err_axis(ax); ax.set_xticks(LRS[::2])
ax.set_xlabel('Step size'); panel_label(ax, r'(c) Step size, $\tau_\star=10^3$')
for a in axes[1:3]: a.tick_params(labelleft=False)

# (d) steps to 1e-3; runs that never get there within the budget are crosses stacked above the budget line,
# one row per method, 5 pt apart
ax = axes[3]; BUDGET = 2000
for row, (key, sty) in enumerate(METHODS):
    xs, ys, miss = [], [], []
    for t in taus:
        if ('normal', t, key) not in best: continue
        h = fastest.get(('normal', t, key))
        if h is None: miss.append(t)
        else: xs.append(t); ys.append(max(h, 1))   # h steps taken: hist[k] is the error of W_k, before step k
    draw(ax, xs, ys, sty)
    if miss:
        up = ax.transData + ScaledTranslation(0, (4.5 + 5 * row) / 72, fig.dpi_scale_trans)
        ax.plot(miss, [BUDGET] * len(miss), ls='none', marker='x', ms=3.4, mew=0.85, color=COLOR[sty],
                transform=up, zorder=3)
ax.axhline(BUDGET, color='#b0b0b0', lw=0.6, ls='--'); ax.text(11, 1250, 'step budget', fontsize=6.3, color='#808080')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(30, 1.2e4); ax.set_xticks([1e1, 1e2, 1e3, 1e4])
ax.set_yticks([1e2, 1e3])        # the scale ends at the budget; above it only the crosses
ax.set_yticks([k * 10.0 ** j for j in (1, 2, 3) for k in range(2, 10) if 30 <= k * 10 ** j <= BUDGET], minor=True)
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r'Teacher timescale $\tau_\star$'); ax.set_ylabel(r'Steps to error $10^{-3}$')
panel_label(ax, '(d) Cost of a memory')

fig.legend([handle(s) for _, s in METHODS], [MPL_NAME[s] for _, s in METHODS], loc='upper center', ncol=4,
           bbox_to_anchor=(0.5, 1.10), handlelength=1.6, columnspacing=1.2)
fit_and_save(fig, 'fig_teacher', FULL, 1.667, relayout=lambda f: f.tight_layout(w_pad=0.9))
for kind in ['normal', 'rotation', 'nonnormal']:
    print(kind, {t: {m: '%.1e' % best[(kind, t, m)] for m in ['proj', 'sn', 'chart', 'ours', 'ours_noT', 'ours_elem'] if (kind, t, m) in best} for t in taus})
