"""Appendix figure: teacher identification for the variants of the method."""
import json, glob, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter
from style import setup, COLOR, FULL, panel_label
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


# best step size of the grid (smallest final error) for every variant, timescale and mode type
best = {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    k = (a['kind'], float(a['tau']), a['method'])
    e = abs(r['final']) if math.isfinite(r['final']) else math.inf
    best[k] = min(best.get(k, math.inf), e)
taus = sorted(set(k[1] for k in best))
G = COLOR['ours']
VARIANTS = [   # all in the green of the method; told apart by line style and marker
    ('ours_noT', 'MöbiusAdam (Möbius frame)', dict(ls='-', marker='o', ms=3, lw=1.5, zorder=3)),
    ('ours', 'Parallel transport', dict(ls='--', marker='s', ms=3.6, mfc='white', mew=0.9, lw=1.1, zorder=2.2)),
    ('ours_elem', 'Transport + entrywise moment', dict(ls=':', marker='^', ms=4.0, mfc='white', mew=0.9, lw=1.2, zorder=2.1)),
]
fig, axes = plt.subplots(1, 2, figsize=(FULL * 0.72, 1.575), sharey=True)
for ax, kind, title in [(axes[0], 'normal', '(a) Real modes'), (axes[1], 'rotation', '(b) Oscillatory modes')]:
    for key, lab, kw in VARIANTS:
        xs = [t for t in taus if (kind, t, key) in best]
        ax.plot(xs, [rel_err(best[(kind, t, key)]) for t in xs], color=G, label=lab, **kw)
    ax.set_xscale('log'); rel_err_axis(ax)
    ax.set_xlabel(r'Teacher timescale $\tau_\star$'); panel_label(ax, title)
axes[0].set_ylabel('Relative error')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.10), handlelength=2.4, columnspacing=1.2)
fig.tight_layout(w_pad=0.6)
fig.savefig(output_path('fig_teacher_ablation.pdf')); fig.savefig(output_path('fig_teacher_ablation.png'), dpi=200)
