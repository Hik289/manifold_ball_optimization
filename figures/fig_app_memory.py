"""Appendix figure: memory coordinates mu_i = artanh(sigma_i) of the recurrent weight during training on all five
benchmarks of Table 2 (largest, tenth largest and median singular value), for the run of each constrained method
reported there. Conventions of fig_mechanism.py: log epoch axis, red band where sigma_i rounds to one in single
precision (such values are drawn inside the band), dotted line at the cap of CorrelationAdam.
Prints every number quoted in the appendix text about these curves."""
import glob, json
import numpy as np
import matplotlib.pyplot as plt
from style import setup, COLOR, MPL_NAME, FULL, panel_label, fit_and_save
from paths import results_path
setup()
PANELS = [('seq', 'smnist', '(a) sMNIST'), ('seq', 'psmnist', '(b) pMNIST'),
          ('seq', 'psfmnist', '(c) pFMNIST'), ('seq', 'scifar', '(d) sCIFAR'),
          ('ucr', 'UWaveGestureLibraryAll', '(e) UWave')]
ROWS = [('smax', 'Largest $\\mu_i$'), ('s10', 'Tenth largest $\\mu_i$'), ('smed', 'Median $\\mu_i$')]
MAIN = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours', 'ours_noT')]
TOP = 9.8                                      # top of the plotted range
ROUND = np.arctanh(1 - 2.0 ** -24)             # above this, sigma rounds to one in single precision (about 8.7)
CAP = 7.0                                      # cap of CorrelationAdam
CLIP = np.arctanh(1 - 1e-6)                    # clipping level c = 1 - 1e-6 of projection and spectral normalization


def load(group, task, method):
    best = None
    for f in sorted(glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json'))):
        r = json.load(open(f))
        if r.get('done') and 'val' in r['best'] and (best is None or r['best']['val'] > best['best']['val']): best = r
    return best


def mu(s):
    s = np.asarray(s, float)
    out = np.arctanh(np.clip(s, 0, 1 - 1e-15))
    return np.where(s >= 1 - 2.0 ** -24, TOP - 0.35, np.minimum(out, TOP - 0.35))   # rounded-to-one values sit in the band


fig, axes = plt.subplots(len(ROWS), len(PANELS), figsize=(FULL, 4.75), sharex=True, sharey=True)
runs = {}
for j, (g, t, title) in enumerate(PANELS):
    for m, key in MAIN:
        r = runs[(t, m)] = load(g, t, key)
        ep = np.array([x['epoch'] for x in r['log']])
        for i, (k, _) in enumerate(ROWS):
            y = mu([x[k] for x in r['log']])
            axes[i, j].plot(ep, y, color=COLOR[m], lw=1.6 if m == 'ours' else 1.0,
                            zorder=4 if m == 'ours' else (2.9 if m == 'proj' else 3), label=MPL_NAME[m])
            if m == 'proj':   # dashed copy above spectral normalization: where the two coincide at the clip, both show
                axes[i, j].plot(ep, y, color=COLOR[m], lw=1.0, ls=(0, (2.5, 2.5)), zorder=3.1)
    panel_label(axes[0, j], title)
for ax in axes.flat:
    ax.axhspan(ROUND, TOP, color='#f6dcdc', lw=0, zorder=0)
    ax.axhline(CAP, color=COLOR['ours'], lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.set_xscale('log'); ax.set_xlim(1, 2000); ax.set_ylim(0, TOP); ax.set_yticks([0, 2, 4, 6, 8])
for ax in axes[-1]:
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xlabel('Epoch')
for i, (_, lab) in enumerate(ROWS):
    axes[i, 0].set_ylabel(lab)
ax = axes[-1, 0]
ax.text(1.3, (ROUND + TOP) / 2, r'$\sigma_i\approx1$ in single precision', fontsize=6.2, color='#a14a4a', va='center')
ax.text(1.3, CAP - 0.55, r'cap $\mu_{\max}$', fontsize=6.2, color=COLOR['ours'], va='center')
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.04), handlelength=1.6, columnspacing=1.2)
fit_and_save(fig, 'fig_app_memory', FULL, 4.961, relayout=lambda f: f.tight_layout(w_pad=0.5, h_pad=0.6))

# ---------------------------------------------------------------- numbers quoted in the appendix text
raw = lambda s: np.arctanh(np.clip(np.asarray(s, float), 0, 1 - 1e-16))
first = lambda ep, ok: int(ep[np.argmax(ok)]) if ok.any() else None
pct = lambda v: round(100 * v, 2)              # test accuracy as printed in Table 2 (make_results_tex.py)
print(f'== levels: initial mu = artanh(0.9) = {np.arctanh(0.9):.2f}, clip artanh(1-1e-6) = {CLIP:.2f}, cap {CAP:.0f}, '
      f'band from artanh(1-2^-24) = {ROUND:.2f}')
print('== each run and row: mu after epoch 1, max, at 2000, at the reported epoch; first epoch at the clip (>= clip-0.05)'
      ' and at the cap (>= 6.99); band = sigma >= 1-2^-24; largest change between two evaluations')
for g, t, title in PANELS:
    for m, key in MAIN:
        r = runs[(t, m)]; L = r['log']; ep = np.array([x['epoch'] for x in L]); ib = list(ep).index(r['best']['epoch'])
        for k, _ in ROWS:
            s_ = np.array([x[k] for x in L]); u = raw(s_); band = s_ >= 1 - 2.0 ** -24
            d = np.diff(u); jj = int(np.argmax(np.abs(d)))
            stay = bool(band.any() and band[np.argmax(band):].all())
            print(f'  {title:12s} {m:5s} lr {r["args"]["lr"]:<6g} {k:4s}: ep1 {u[0]:.2f} max {u.max():.2f} 2000 {u[-1]:.2f} '
                  f'reported (ep {ep[ib]}) {u[ib]:.2f} | clip @ {first(ep, u >= CLIP - 0.05)} cap @ {first(ep, u >= 6.99)} '
                  f'| band @ {first(ep, band)} ({int(band.sum())}/{len(s_)}, stays {stay}), max sigma {s_.max():.9f} '
                  f'| largest change {d[jj]:+.2f} ({ep[jj]}->{ep[jj + 1]})')
top = max((raw([x[k] for x in runs[(t, 'ours')]['log']]).max(), title, k) for g, t, title in PANELS for k, _ in ROWS)
print(f'== CorrelationAdam: largest coordinate over all runs and evaluations {top[0]:.4f} ({top[1]}, {top[2]}); cap {CAP}, '
      f'tanh(cap) = {np.tanh(CAP):.10f} (the optimizer caps its double-precision iterate; the log holds the single-precision weight)')
print('== every fixed-chart run (reported or not): first epoch at which a singular value rounds to one')
for g, t, title in PANELS:
    for f in sorted(glob.glob(results_path(g, f'{t}_chart_[0-9]*.json'))):
        r = json.load(open(f)); ep = np.array([x['epoch'] for x in r['log']])
        bands = {k: first(ep, np.array([x[k] for x in r['log']]) >= 1 - 2.0 ** -24) for k, _ in ROWS}
        print(f'  {title:12s} lr {r["args"]["lr"]:<6g} reported {r is runs[(t, "chart")] or r["args"] == runs[(t, "chart")]["args"]}: '
              + ', '.join(f'{k} {v}' for k, v in bands.items()))
print('== projected Adam after its coordinate first reaches the clip')
for g, t, title in PANELS:
    r = runs[(t, 'proj')]; ep = np.array([x['epoch'] for x in r['log']])
    for k in ('smax', 's10'):
        u = raw([x[k] for x in r['log']]); at = u >= CLIP - 0.05
        if not at.any(): continue
        a = u[np.argmax(at):]
        print(f'  {title:12s} {k:4s}: at the clip from epoch {first(ep, at)}; afterwards below it at {int((a < CLIP - 0.05).sum())}'
              f' of {len(a)} evaluations, down to {a.min():.2f}; at the clip at {int(at.sum())} of {len(u)} evaluations in all')
print('== spectral normalization: lowest largest coordinate over the run')
for g, t, title in PANELS:
    print(f'  {title:12s} {raw([x["smax"] for x in runs[(t, "sn")]["log"]]).min():.3f}')
print('== CorrelationAdam around the jumps of its training loss (loss up >100x from evaluation e-10 to e): change of each'
      ' coordinate from e-10 to e and from e-10 to e+10, its range between consecutive jumps, and the largest change'
      ' between two evaluations after epoch 100 outside the windows [e-10, e+10]')
gmax = []
for g, t, title in PANELS:
    L = runs[(t, 'ours')]['log']; ep = np.array([x['epoch'] for x in L]); tr = np.array([x['train'] for x in L])
    jp = np.where(tr[1:] / tr[:-1] > 100)[0] + 1               # index of the evaluation e at which the loss has jumped
    win = {j for i in jp for j in (i - 1, i)}                  # differences e-10 -> e and e -> e+10
    for k, _ in ROWS:
        u = raw([x[k] for x in L]); d = np.diff(u)
        one = [f'{u[i] - u[i - 1]:+.2f}' for i in jp]
        two = [f'{u[min(i + 1, len(u) - 1)] - u[i - 1]:+.2f}' for i in jp]
        btw = [f'{np.ptp(u[a + 1:b]):.3f}' for a, b in zip(jp[:-1], jp[1:])]
        out = [j for j in range(len(d)) if j not in win and ep[j] >= 100]
        jm = max(out, key=lambda j: abs(d[j])); gmax.append((round(float(abs(d[jm])), 4), title, k, f'{ep[jm]}->{ep[jm + 1]}'))
        print(f'  {title:12s} {k:4s}: jumps at {list(ep[jp])}: e-10 -> e {one}, e-10 -> e+10 {two}, range between jumps '
              f'{btw}; largest change after epoch 100 outside the windows {abs(d[jm]):.3f} ({ep[jm]}->{ep[jm + 1]})')
print(f'  largest of these over all benchmarks and coordinates: {max(gmax)}')
print('== test accuracy (%) of Table 2 and differences quoted in the text')
for g, t, title in PANELS:
    acc = {m: pct(runs[(t, m)]['best']['test_acc']) for m, _ in MAIN}
    ra = load(g, t, 'adam'); acc['adam'] = pct(ra['best']['test_acc']) if ra else None
    bb = max(v for m, v in acc.items() if m != 'ours' and v is not None)
    print(f'  {title:12s} ' + ', '.join(f'{m} {v}' for m, v in acc.items()) + f' | ours - best baseline {acc["ours"] - bb:.2f}'
          f', ours - chart {acc["ours"] - acc["chart"]:.2f}, ours - proj {acc["ours"] - acc["proj"]:.2f}'
          f' | fewer test errors than the best baseline (last row of Table 2) {100 * (acc["ours"] - bb) / (100 - bb):.0f}%')
print('== unconstrained Adam (not drawn: its weight leaves the ball, so it has no memory coordinates)')
for g, t, title in PANELS:
    r = load(g, t, 'adam')
    if r is None: print(f'  {title:12s} no finished run (diverged)'); continue
    s1 = np.array([x['smax'] for x in r['log']]); s10 = np.array([x['s10'] for x in r['log']])
    print(f'  {title:12s} sigma_1 in [{s1.min():.3f}, {s1.max():.3f}], sigma_10 in [{s10.min():.3f}, {s10.max():.3f}]; '
          f'sigma_1 > 1 at {int((s1 > 1).sum())}/{len(s1)} evaluations, sigma_10 > 1 at {int((s10 > 1).sum())}/{len(s10)}')
