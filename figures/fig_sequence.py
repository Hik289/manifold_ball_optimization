"""Figure: validation accuracy during the 2000 training epochs (each method at its selected step size)."""
import json, glob
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, MPL_NAME, FULL, panel_label
from paths import results_path, output_path
setup()
PANELS = [('seq', 'smnist', '(a) sMNIST'), ('seq', 'psmnist', '(b) pMNIST'),
          ('seq', 'psfmnist', '(c) pFMNIST'), ('seq', 'scifar', '(d) sCIFAR'),
          ('ucr', 'UWaveGestureLibraryAll', '(e) UWave')]
METHODS = ['adam', 'proj', 'sn', 'chart', 'ours_noT']
def pick(group, task, method):
    best = None
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f))
        if 'val' not in r['best']: continue
        if best is None or r['best']['val'] > best['best']['val']: best = r
    return best
def smooth(y, k=9):
    y = np.asarray(y, float); return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])
fig, axes = plt.subplots(1, len(PANELS), figsize=(FULL, 1.55))
for ax, (g, t, title) in zip(axes, PANELS):
    for m in METHODS:
        r = pick(g, t, m)
        if r is None: continue
        ep = np.array([x['epoch'] for x in r['log']]); va = 100 * np.array([x['val_acc'] for x in r['log']])
        sty = 'ours' if m == 'ours_noT' else m
        ax.plot(ep, smooth(va), color=COLOR[sty], lw=1.5 if sty == 'ours' else 0.95, label=MPL_NAME[sty], zorder=3 if sty == 'ours' else 2)
    ax.set_xlim(0, 2000); ax.set_xticks([0, 1000, 2000]); ax.set_xlabel('Epoch'); panel_label(ax, title)
axes[0].set_ylabel('Validation accuracy (%)')
h, l = [], []
for a in axes:
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
order = [MPL_NAME[k] for k in ['adam', 'proj', 'sn', 'chart', 'ours'] if MPL_NAME[k] in l]
h = [h[l.index(o)] for o in order]; l = order
fig.legend(h, l, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.12), handlelength=1.5, columnspacing=1.0)
fig.tight_layout(w_pad=0.4)
fig.savefig(output_path('fig_sequence.pdf')); fig.savefig(output_path('fig_sequence.png'), dpi=200)
