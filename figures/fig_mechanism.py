"""Figure 5: memory coordinate mu_med = artanh(sigma_med) of the median singular value of the recurrent weight
during training on the two benchmarks with the largest gains (sMNIST and UWave), for the run of each
constrained method reported in Table 2. Dots: the epoch selected for Table 2. Dashed: the cap of CorrelationAdam.
Unconstrained Adam is omitted: its weights became non-finite within 100 epochs on both benchmarks.
Prints the coordinate at the selected epochs (quoted in Section 5.3)."""
import glob, json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, MPL_NAME, COL, panel_label, fit_and_save
from paths import results_path
setup()
MAIN = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours', 'ours_noT')]
CAP = 7.0                                      # cap of CorrelationAdam
PANELS = [('seq', 'smnist', '(a) sMNIST'), ('ucr', 'UWaveGestureLibraryAll', '(b) UWave')]


def load(group, task, method):
    """The run of `method` that Table 2 reports: the highest best validation accuracy over its step sizes."""
    best = None
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f))
        if r.get('done') and 'val' in r['best'] and (best is None or r['best']['val'] > best['best']['val']):
            best = r
    return best


def mu(s):
    return np.arctanh(np.clip(np.asarray(s, float), 0, 1 - 1e-15))


fig, axes = plt.subplots(1, 2, figsize=(COL, 1.62), sharey=True)
for ax, (group, task, title) in zip(axes, PANELS):
    ax.axhline(CAP, color=COLOR['ours'], lw=0.8, ls=(0, (2, 2)), zorder=1)
    for m, key in MAIN:
        r = load(group, task, key)
        ep = np.array([x['epoch'] for x in r['log']])
        y = mu([x['smed'] for x in r['log']])
        ax.plot(ep, y, color=COLOR[m], lw=1.6 if m == 'ours' else 1.0, zorder=4 if m == 'ours' else 3,
                label=MPL_NAME[m])
        i = int(np.argmin(abs(ep - r['best']['epoch'])))
        ax.plot([ep[i]], [y[i]], 'o', ms=3.4, color=COLOR[m], mec='white', mew=0.5, zorder=6)
        print(f'{task:24s} {m:6s} selected epoch {int(ep[i]):5d}  median mu {y[i]:.2f}')
    ax.set_xlim(0, 2000); ax.set_xticks([0, 1000, 2000]); ax.set_xlabel('Epoch'); panel_label(ax, title)
    ax.set_ylim(0, 8); ax.set_yticks([0, 2, 4, 6, 8])
axes[0].set_ylabel(r'Median coordinate $\mu_{\mathrm{med}}$')
axes[1].text(60, CAP - 0.6, r'cap $\mu_{\max}$', fontsize=7, color=COLOR['ours'], va='center')
# no legend: the colors are those of Figure 4, directly above on the same page
fit_and_save(fig, 'fig_mechanism', COL, 1.62, relayout=lambda f: f.tight_layout(w_pad=1.2), dpi=220)
print('saved')
