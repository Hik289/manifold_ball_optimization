"""Figure (main text): validation accuracy during the 2000 epochs on all five benchmarks, for the runs reported
in Table 2. Thin lines: every evaluation (one every ten epochs); thick lines: nine-evaluation trailing mean;
dots: the epoch selected on validation accuracy, whose test accuracy Table 2 reports. Unconstrained Adam has
non-finite weights within 100 epochs on sMNIST, sCIFAR and UWave and has no curve there.
The PDF is laid out at the exact text width, so LaTeX includes it without rescaling."""
import glob, json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import setup, COLOR, MPL_NAME, FULL, panel_label
from paths import results_path, output_path
setup()
mpl.rcParams['savefig.bbox'] = 'standard'
PANELS = [('seq', 'smnist', '(a) sMNIST', (10, 100), [25, 50, 75, 100]),
          ('seq', 'psmnist', '(b) pMNIST', (60, 97), [60, 70, 80, 90]),
          ('seq', 'psfmnist', '(c) pFMNIST', (68, 86), [70, 75, 80, 85]),
          ('seq', 'scifar', '(d) sCIFAR', (15, 40), [20, 30, 40]),
          ('ucr', 'UWaveGestureLibraryAll', '(e) UWave', (35, 80), [40, 60, 80])]
METHODS = [('adam', 'adam'), ('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours', 'ours_noT')]


def pick(group, task, method):
    best = None
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f))
        if r.get('done') and 'val' in r['best'] and (best is None or r['best']['val'] > best['best']['val']): best = r
    return best


def smooth(y, k=9):
    y = np.asarray(y, float); return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])


fig, axes = plt.subplots(1, 5, figsize=(FULL, 1.42))
fig.subplots_adjust(left=0.058, right=0.982, bottom=0.235, top=0.765, wspace=0.30)
for ax, (g, t, title, ylim, yt) in zip(axes, PANELS):
    for m, key in METHODS:
        r = pick(g, t, key)
        if r is None: continue
        ep = np.array([x['epoch'] for x in r['log']]); va = 100 * np.array([x['val_acc'] for x in r['log']])
        z = 4 if m == 'ours' else 3
        ax.plot(ep, va, color=COLOR[m], lw=0.4, alpha=0.18, zorder=z - 2)
        ax.plot(ep, smooth(va), color=COLOR[m], lw=1.55 if m == 'ours' else 0.95, zorder=z)
        be = r['best']['epoch']; bv = 100 * r['best']['val']
        ax.plot([be], [bv], 'o', ms=3.4, mfc=COLOR[m], mec='white', mew=0.5, zorder=6)
    ax.set_xlim(0, 2000); ax.set_xticks([0, 1000, 2000]); ax.set_ylim(*ylim); ax.set_yticks(yt)
    ax.set_xlabel('Epoch', labelpad=1.5); ax.tick_params(pad=1.5); panel_label(ax, title)
axes[0].set_ylabel('Validation accuracy (%)', labelpad=2)
handles = [Line2D([], [], color=COLOR[m], lw=1.55 if m == 'ours' else 0.95) for m, _ in METHODS]
labels = [MPL_NAME[m] for m, _ in METHODS]
fig.legend(handles, labels, loc='upper center', ncol=5, bbox_to_anchor=(0.52, 1.01), handlelength=1.4,
           columnspacing=0.9, handletextpad=0.4, borderaxespad=0.1)
fig.savefig(output_path('fig_curves.pdf')); fig.savefig(output_path('fig_curves.png'), dpi=220)
