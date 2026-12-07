"""Figure: validation accuracy during training on sMNIST and UWave for the runs reported in Table 2
(nine-evaluation moving average; unconstrained Adam diverges on both and has no curve)."""
import glob, json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, MPL_NAME, COL, panel_label
from paths import results_path, output_path
setup()
PANELS = [('seq', 'smnist', '(a) sMNIST'), ('ucr', 'UWaveGestureLibraryAll', '(b) UWave')]
METHODS = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours', 'ours_noT')]


def pick(group, task, method):
    best = None
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f))
        if r.get('done') and 'val' in r['best'] and (best is None or r['best']['val'] > best['best']['val']): best = r
    return best


def smooth(y, k=9):
    y = np.asarray(y, float); return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])


fig, axes = plt.subplots(1, 2, figsize=(COL, 1.55))
for ax, (g, t, title) in zip(axes, PANELS):
    for m, key in METHODS:
        r = pick(g, t, key)
        ep = np.array([x['epoch'] for x in r['log']]); va = 100 * np.array([x['val_acc'] for x in r['log']])
        ax.plot(ep, smooth(va), color=COLOR[m], lw=1.6 if m == 'ours' else 1.0, zorder=4 if m == 'ours' else 3,
                label=MPL_NAME[m])
    ax.set_xlim(0, 2000); ax.set_xticks([0, 1000, 2000]); ax.set_xlabel('Epoch'); panel_label(ax, title)
axes[0].set_ylabel('Validation accuracy (%)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(0.54, 1.17), fontsize=6.4, handlelength=1.5,
           columnspacing=1.0, labelspacing=0.25)
fig.tight_layout(w_pad=1.0); fig.tight_layout(w_pad=1.0)
fig.savefig(output_path('fig_curves.pdf')); fig.savefig(output_path('fig_curves.png'), dpi=220)
