"""Appendix figure: final relative error of the teacher problem against the step size."""
import json, glob, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from style import setup, COLOR, MPL_NAME, FULL, panel_label
from paths import results_path, output_path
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
SQ = dict(marker='s', ms=4.4, mfc='none', mew=0.9)


def draw(ax, xs, ys, sty):
    c = COLOR[sty]
    if sty == 'proj':
        ax.plot(xs, ys, color=c, lw=1.0, zorder=1.9)
        ax.plot(xs, ys, ls='none', color=c, zorder=2.6, **SQ)
    else:
        ax.plot(xs, ys, marker='o', ms=3, color=c, lw=1.5 if sty == 'ours' else 1.0, zorder=3 if sty == 'ours' else 2)


def handle(sty):
    c = COLOR[sty]
    if sty == 'proj': return Line2D([], [], color=c, lw=1.0, **SQ)
    return Line2D([], [], color=c, marker='o', ms=3, lw=1.5 if sty == 'ours' else 1.0)


res = {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    res[(a['kind'], float(a['tau']), a['method'], a['lr'])] = r['final']
lrs = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
cases = [('normal', 100.0), ('normal', 1000.0), ('rotation', 100.0), ('rotation', 1000.0)]
fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.55), sharey=True)
for ax, letter, (kind, tau) in zip(axes, 'abcd', cases):
    for key, sty in METHODS:
        xs = [lr for lr in lrs if (kind, tau, key, lr) in res]
        draw(ax, xs, [rel_err(res[(kind, tau, key, lr)]) for lr in xs], sty)
    ax.set_xscale('log'); rel_err_axis(ax)
    ax.set_xlabel('Step size')
    # 'modes' is left out so that the titles fit their panels at the title size of the other figures
    panel_label(ax, f"({letter}) {'Real' if kind == 'normal' else 'Oscillatory'}, $\\tau_\\star={int(tau)}$")
axes[0].set_ylabel('Relative error')
fig.legend([handle(s) for _, s in METHODS], [MPL_NAME[s] for _, s in METHODS], loc='upper center', ncol=4,
           bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(w_pad=0.6)
fig.savefig(output_path('fig_lr.pdf')); fig.savefig(output_path('fig_lr.png'), dpi=200)
