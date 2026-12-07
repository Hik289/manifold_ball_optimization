"""Figure: memory coordinates mu_i = artanh(sigma_i) of the recurrent weight during training on permuted MNIST,
for the run of each constrained method reported in Table 2 (median and tenth largest singular value)."""
import glob, json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, MPL_NAME, COL, panel_label
from paths import results_path, output_path
setup()
MAIN = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours', 'ours_noT')]
TOP = 9.8                                      # top of the plotted range
ROUND = np.arctanh(1 - 2.0 ** -24)             # above this, sigma rounds to one in single precision (about 8.7)
CAP = 7.0                                      # cap of MobiusAdam


def load(task, method):
    best = None
    for f in glob.glob(results_path('seq', f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f))
        if r.get('done') and 'val' in r['best'] and (best is None or r['best']['val'] > best['best']['val']): best = r
    return best


def mu(s):
    s = np.asarray(s, float)
    out = np.arctanh(np.clip(s, 0, 1 - 1e-15))
    return np.where(s >= 1 - 2.0 ** -24, TOP - 0.35, np.minimum(out, TOP - 0.35))   # rounded-to-one values sit in the band


fig, axes = plt.subplots(1, 2, figsize=(COL, 1.62), sharey=True)
for ax in axes:
    ax.axhspan(ROUND, TOP, color='#f6dcdc', lw=0, zorder=0)
    ax.axhline(CAP, color=COLOR['ours'], lw=0.8, ls=(0, (2, 2)), zorder=1)
for m, key in MAIN:
    r = load('psmnist', key)
    ep = np.array([x['epoch'] for x in r['log']])
    kw = dict(color=COLOR[m], lw=1.6 if m == 'ours' else 1.0, zorder=4 if m == 'ours' else 3, label=MPL_NAME[m])
    axes[0].plot(ep, mu([x['smed'] for x in r['log']]), **kw)
    kw.pop('label'); axes[1].plot(ep, mu([x['s10'] for x in r['log']]), **kw)
for ax, t in zip(axes, ['(a) Median singular value', '(b) Tenth singular value']):
    ax.set_xscale('log'); ax.set_xlim(1, 2000); ax.set_xlabel('Epoch'); panel_label(ax, t)
    ax.set_ylim(0, TOP); ax.set_yticks([0, 2, 4, 6, 8])
axes[0].set_ylabel(r'Memory coordinate $\mu_i$')
axes[0].text(1.3, (ROUND + TOP) / 2, r'$\sigma_i$ rounds to 1', fontsize=6.2, color='#a14a4a', va='center')
axes[1].text(1.3, CAP - 0.55, r'cap $\mu_{\max}$', fontsize=6.2, color=COLOR['ours'], va='center')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(0.54, 1.17), fontsize=6.4, handlelength=1.5,
           columnspacing=1.0, labelspacing=0.25)
fig.tight_layout(w_pad=1.2); fig.tight_layout(w_pad=1.2)
fig.savefig(output_path('fig_mechanism.pdf')); fig.savefig(output_path('fig_mechanism.png'), dpi=220)
