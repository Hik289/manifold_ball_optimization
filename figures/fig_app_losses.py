"""Appendix figure: training and validation loss during the 2000 training epochs for the runs of Table 2
(each method at the step size with the highest best validation accuracy among finished runs; no smoothing).
Prints every number quoted in the appendix text about these curves."""
import glob, json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, LogFormatterSciNotation, FuncFormatter
from style import setup, COLOR, MPL_NAME, FULL, panel_label, fit_and_save
from paths import results_path
setup()
PANELS = [('seq', 'smnist', '(a) sMNIST'), ('seq', 'psmnist', '(b) pMNIST'),
          ('seq', 'psfmnist', '(c) pFMNIST'), ('seq', 'scifar', '(d) sCIFAR'),
          ('ucr', 'UWaveGestureLibraryAll', '(e) UWave')]
METHODS = ['adam', 'proj', 'sn', 'chart', 'ours_noT']
STY = {m: ('ours' if m == 'ours_noT' else m) for m in METHODS}


def pick(group, task, method):
    """Run reported in Table 2: finished 2000-epoch runs only, highest best validation accuracy over step sizes."""
    best = None
    for f in sorted(glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json'))):
        r = json.load(open(f))
        if not r.get('done') or 'val' not in r['best']: continue
        if best is None or r['best']['val'] > best['best']['val']: best = r
    return best


def diverged(group, task, method):
    """A run whose weights became non-finite stops with a LinAlgError before writing its JSON (make_results_tex.py)."""
    f = results_path(group, f'{task}_{method}_1e-3.log')
    if not os.path.exists(f): return None
    txt = open(f).read()
    return 'non-finite' in txt, txt.count('\nep ') + txt.startswith('ep ')


def log_ticks(ax, lo, hi):
    """Log axis from 10**lo to 10**hi; labelled decades anchored at 10**0, at most five labels, minor ticks at all decades."""
    ax.set_yscale('log'); ax.set_ylim(10.0 ** lo, 10.0 ** hi)
    span = hi - lo
    step = next(s for s in (1, 2, 3, 4, 5) if span / s <= 4.6)
    major = [10.0 ** k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1) if k % step == 0 and lo <= k <= hi]
    ax.yaxis.set_major_locator(FixedLocator(major))
    ax.yaxis.set_major_formatter(LogFormatterSciNotation())
    ax.yaxis.set_minor_locator(FixedLocator([10.0 ** k for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plain_log_ticks(ax, lo, hi):
    """Log axis for losses of order one, labelled with plain numbers."""
    ax.set_yscale('log'); ax.set_ylim(lo, hi)
    cand = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
    ax.yaxis.set_major_locator(FixedLocator([c for c in cand if lo <= c <= hi]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_locator(FixedLocator([k * 10.0 ** j for j in (-1, 0, 1) for k in range(1, 10) if lo <= k * 10.0 ** j <= hi]))
    ax.yaxis.set_minor_formatter(NullFormatter())


fig, axes = plt.subplots(2, len(PANELS), figsize=(FULL, 3.3), sharex=True)
runs = {}
for j, (g, t, title) in enumerate(PANELS):
    for m in METHODS:
        r = pick(g, t, m)
        if r is None: continue
        runs[(t, m)] = r
        ep = np.array([x['epoch'] for x in r['log']])
        kw = dict(color=COLOR[STY[m]], lw=1.5 if m == 'ours_noT' else 0.95, zorder=3 if m == 'ours_noT' else 2,
                  label=MPL_NAME[STY[m]])
        axes[0, j].plot(ep, [x['train'] for x in r['log']], **kw)
        axes[1, j].plot(ep, [x['val_loss'] for x in r['log']], **kw)
        # dot: the epoch with the best validation accuracy, whose test accuracy Table 2 reports
        axes[1, j].plot([r['best']['epoch']], [r['best']['val_loss']], ls='none', marker='o', ms=3.6 if m == 'ours_noT' else 3.0,
                        mfc=COLOR[STY[m]], mec='white', mew=0.6, zorder=5 if m == 'ours_noT' else 4.5)
    tr = np.concatenate([[x['train'] for x in runs[(t, m)]['log']] for m in METHODS if (t, m) in runs])
    vl = np.concatenate([[x['val_loss'] for x in runs[(t, m)]['log']] for m in METHODS if (t, m) in runs])
    log_ticks(axes[0, j], np.log10(tr.min()) - 0.2, np.log10(tr.max()) + 0.3)
    plain_log_ticks(axes[1, j], 10 ** (np.log10(vl.min()) - 0.12), 10 ** (np.log10(vl.max()) + 0.12))
    panel_label(axes[0, j], title)
for ax in axes.flat:
    ax.set_xlim(0, 2000); ax.set_xticks([0, 1000, 2000])
for ax in axes[1]:
    ax.set_xlabel('Epoch')
axes[0, 0].set_ylabel('Training loss'); axes[1, 0].set_ylabel('Validation loss')
h, l = [], []
for a in axes[0]:
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
order = [MPL_NAME[STY[m]] for m in METHODS if MPL_NAME[STY[m]] in l]
h = [h[l.index(o)] for o in order]; l = order
fig.legend(h, l, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.055), handlelength=1.5, columnspacing=1.0)
fit_and_save(fig, 'fig_app_losses', FULL, 3.443, relayout=lambda f: f.tight_layout(w_pad=0.4, h_pad=0.5))

# ---------------------------------------------------------------- numbers quoted in the appendix text
pct = lambda v: round(100 * v, 2)              # test accuracy as printed in Table 2 (make_results_tex.py)
print('== unconstrained Adam: finished JSON, and the text log of the 1e-3 run (non-finite weights stop the run)')
for g, t, title in PANELS:
    d = diverged(g, t, 'adam')
    print(f'  {title:12s} finished JSON: {(t, "adam") in runs}  log says non-finite: {d[0] if d else None}  '
          f'progress lines in log: {d[1] if d else None}')
print('== each run: step size; training loss (min, first epoch below 1e-2, value at 2000); validation loss (min,'
      ' at the reported epoch = best validation accuracy, at 2000); spikes = training loss up >100x between evaluations')
spk = {}
for g, t, title in PANELS:
    for m in METHODS:
        if (t, m) not in runs: continue
        r = runs[(t, m)]; L = r['log']; b = r['best']
        ep = np.array([x['epoch'] for x in L]); tr = np.array([x['train'] for x in L])
        vl = np.array([x['val_loss'] for x in L]); va = 100 * np.array([x['val_acc'] for x in L])
        b2 = int(ep[np.argmax(tr < 1e-2)]) if (tr < 1e-2).any() else None
        idx = np.where(tr[1:] / tr[:-1] > 100)[0]; spk[(t, m)] = [(tr[i], tr[i + 1]) for i in idx]
        print(f'  {title:12s} {m:9s} lr {r["args"]["lr"]:g} | train min {tr.min():.2e} @ {ep[tr.argmin()]}, first < 1e-2 @ {b2}, '
              f'2000: {tr[-1]:.3f} | val min {vl.min():.3f} @ {ep[vl.argmin()]} (val acc {va[vl.argmin()]:.2f}), reported '
              f'@ {b["epoch"]}: {b["val_loss"]:.3f} (val acc {100 * b["val"]:.2f}), 2000: {vl[-1]:.2f}')
        for i in idx:
            print(f'  {"":22s} spike at epoch {ep[i + 1]}: train {tr[i]:.1e} -> {tr[i + 1]:.3f}, val acc {va[i]:.2f} -> {va[i + 1]:.2f}')
for m in ['ours_noT', 'chart']:
    s_ = [(t, a, c) for (t, mm), v in spk.items() if mm == m for a, c in v]
    if s_:
        print(f'  spikes of {m}: ' + ', '.join(f'{t} {sum(1 for x in s_ if x[0] == t)}' for t in dict.fromkeys(x[0] for x in s_))
              + f'; from {min(x[1] for x in s_):.1e} to {max(x[1] for x in s_):.1e}, up to {min(x[2] for x in s_):.3f} to {max(x[2] for x in s_):.3f}')
print('== CorrelationAdam after each jump of its training loss: first evaluation back below 1e-6, lowest value afterwards')
for g, t, title in PANELS:
    L = runs[(t, 'ours_noT')]['log']; ep = np.array([x['epoch'] for x in L]); tr = np.array([x['train'] for x in L])
    for i in np.where(tr[1:] / tr[:-1] > 100)[0] + 1:          # i: the evaluation at which the loss has jumped
        back = np.where(tr[i:] < 1e-6)[0]
        print(f'  {title:12s} jump at epoch {ep[i]}: back below 1e-6 at epoch {ep[i + back[0]] if len(back) else None} '
              f'({ep[i + back[0]] - ep[i] if len(back) else "-"} epochs later); lowest value afterwards {tr[i:].min():.2e}')
print('== per benchmark: lowest training loss; lowest validation loss of ours vs best baseline; validation loss at 2000')
for g, t, title in PANELS:
    ms = [m for m in METHODS if (t, m) in runs]
    mt = {m: min(x['train'] for x in runs[(t, m)]['log']) for m in ms}
    mv = {m: min(x['val_loss'] for x in runs[(t, m)]['log']) for m in ms}
    fv = {m: runs[(t, m)]['log'][-1]['val_loss'] for m in ms}
    bb = min((m for m in ms if m != 'ours_noT'), key=mv.get)
    print(f'  {title:12s} lowest train: {min(mt, key=mt.get)} | val min: ours {mv["ours_noT"]:.2f}, best baseline {bb} '
          f'{mv[bb]:.2f} | at 2000 (low to high): ' + ', '.join(f'{m} {fv[m]:.2f}' for m in sorted(fv, key=fv.get)))
print('== test accuracy (%) of each run at its reported epoch (Table 2) and at its lowest validation loss')
for g, t, title in PANELS:
    ms = [m for m in METHODS if (t, m) in runs]
    rep = {m: pct(runs[(t, m)]['best']['test_acc']) for m in ms}
    alt = {}
    for m in ms:
        L = runs[(t, m)]['log']; k = int(np.argmin([x['val_loss'] for x in L])); alt[m] = (pct(L[k]['test_acc']), L[k]['epoch'])
    br = max(rep[m] for m in ms if m != 'ours_noT'); ba = max(alt[m][0] for m in ms if m != 'ours_noT')
    print(f'  {title:12s} reported: ' + ', '.join(f'{m} {rep[m]:.2f}' for m in ms) + f' -> margin of ours {rep["ours_noT"] - br:.2f}')
    print(f'  {"":12s} at lowest val loss: ' + ', '.join(f'{m} {alt[m][0]:.2f} (ep {alt[m][1]})' for m in ms)
          + f' -> best baseline {ba:.2f}, margin of ours {alt["ours_noT"][0] - ba:.2f}')
