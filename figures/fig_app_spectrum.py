"""Appendix figure: memory spectrum of the learned recurrent weight on the five benchmarks of Table 2.
Sorted memory coordinates mu_i = artanh(sigma_i), i = 1..n, of the weight at the epoch with the best validation
accuracy (best['svals']), for each constrained method at the step size selected for Table 2 (make_results_tex.py).
Prints, per benchmark and method, the source of the spectrum, how many singular values lie in the band
sigma >= 1 - 2^-24 (one up to single-precision rounding), how many coordinates sit at the clip (projection, spectral
normalization) or at the cap (CorrelationAdam), the median (lower median, as logged during training), the largest
gap between adjacent coordinates, and every number quoted in the appendix text on the memory spectrum."""
import glob, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from style import setup, COLOR, MPL_NAME, FULL, panel_label, fit_and_save
from paths import results_path
setup()

PANELS = [('seq', 'smnist', '(a) sMNIST'), ('seq', 'psmnist', '(b) pMNIST'), ('seq', 'psfmnist', '(c) pFMNIST'),
          ('seq', 'scifar', '(d) sCIFAR'), ('ucr', 'UWaveGestureLibraryAll', '(e) UWave')]
METHODS = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours_noT', 'ours')]    # (data key, style key)
TOP = 9.8                                      # top of the plotted range, as in fig_mechanism.py
ONE32 = 1 - 2.0 ** -24                         # sigma >= ONE32: sigma rounds to one in single precision
ROUND = np.arctanh(ONE32)                      # about 8.66
BAND_Y = TOP - 0.35                            # where coordinates that round to one are drawn
CAP = 7.0                                      # cap mu_max of CorrelationAdam
TOL = 0.01                                     # |mu_i - level| <= TOL counts as sitting at the clip or the cap
INIT = np.arctanh(0.9)                         # every run starts from W_0 = 0.9 Q_0 (checked against args below)
SQ = dict(marker='s', ms=4.4, mfc='none', mew=0.9)   # projected Adam as open squares, as in fig_teacher.py


def pick(group, task, method):
    """Table 2 rule (make_results_tex.best_run): finished runs only, highest best validation accuracy."""
    best = None
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f)); b = r['best']
        if 'test_acc' not in b or not r.get('done', False): continue
        if best is None or b['val'] > best['best']['val']: best = r
    return best


def mu(s):
    """Memory coordinates; +inf where sigma >= 1 (the stored single-precision weight has sigma at or above one)."""
    s = np.asarray(s, float)
    return np.where(s < 1, np.arctanh(np.minimum(s, 1 - 1e-16)), np.inf)


def shown(s):
    """Plotted value: coordinates that round to one in single precision sit in the shaded band."""
    s = np.asarray(s, float)
    return np.where(s >= ONE32, BAND_Y, np.minimum(mu(s), BAND_Y))


def spectrum(r):
    """(ranks, singular values in decreasing order, source) of the weight at the validation-selected epoch."""
    b = r['best']; n = r['args']['hidden']
    if 'svals' in b:
        s = np.asarray(b['svals'], float)
        e = [x for x in r['log'] if x['epoch'] == b['epoch']][0]      # it is the weight of the selected epoch:
        assert (e['smax'], e['s10'], e['smed']) == (s[0], s[9], np.sort(s)[(n - 1) // 2])  # same values as the log
        assert np.all(np.diff(s) <= 0)
        return np.arange(1, n + 1), s, 'best[svals]'
    if 'svals_final' in r:
        return np.arange(1, n + 1), np.asarray(r['svals_final'], float), 'svals_final (last epoch)'
    # neither stored: the log keeps the largest, tenth largest and median singular value at every evaluation;
    # torch.median returns the lower median, the (n - (n-1)//2)-th largest value
    e = [x for x in r['log'] if x['epoch'] == b['epoch']][0]
    return np.array([1, 10, n - (n - 1) // 2]), np.array([e['smax'], e['s10'], e['smed']]), 'log (3 order statistics)'


def count(ranks, flags, n):
    """(low, high) number of coordinates with the flag; exact for a full spectrum. The flags used here hold on a
    prefix of the sorted spectrum, so with order statistics only the count is bounded by the known ranks."""
    if len(ranks) == n: return int(np.sum(flags)), int(np.sum(flags))
    hit = [rk for rk, f in zip(ranks, flags) if f]
    if not hit: return 0, ranks[0] - 1
    lo = max(hit); nxt = [rk for rk in ranks if rk > lo]
    return lo, (nxt[0] - 1 if nxt else n)


def show_count(c):
    return str(c[0]) if c[0] == c[1] else f'{c[0]}-{c[1]}'


# ---- statistics of every spectrum
S = {}
for g, task, title in PANELS:
    for key, sty in METHODS:
        r = pick(g, task, key); n = r['args']['hidden']
        assert r['args']['init_scale'] == 0.9
        ranks, s, src = spectrum(r); m = mu(s); full = len(ranks) == n
        # clip of projection and spectral normalization: sigma <= args.cap; cap of CorrelationAdam: mu <= 7
        level = {'proj': np.arctanh(r['args']['cap']), 'sn': np.arctanh(r['args']['cap']), 'ours': CAP}.get(sty)
        st = dict(title=title[4:], n=n, lr=r['args']['lr'], epoch=r['best']['epoch'], src=src, full=full, ranks=ranks,
                  s=s, level=level, round1=count(ranks, s >= ONE32, n),
                  at=count(ranks, np.abs(m - level) <= TOL, n) if level is not None else None,
                  mu1=m[0], mu10=m[list(ranks).index(10)], med=m[list(ranks).index(n - (n - 1) // 2)])
        if full:                 # largest gap between adjacent coordinates, among those that do not round to one
            mm = m[s < ONE32]; d = -np.diff(mm); k = int(np.argmax(d))
            st.update(gap=d[k], gap_at=(int(np.sum(s >= ONE32)) + k + 1), mu2=m[1])
        st['mu'] = m
        S[(task, sty)] = st

print(f'round1 = in the shaded band sigma >= 1 - 2^-24, the largest single-precision number below one (mu >= '
      f'{ROUND:.3f}); clip of proj and sn: mu = artanh(args.cap) = {S[("smnist", "proj")]["level"]:.4f}; cap of ours: '
      f'mu = {CAP}; "at" = within {TOL}; initial mu = {INIT:.4f}; median = lower median (the value logged as smed)')
print(f'{"bench":7s} {"method":6s} {"lr":>6s} {"epoch":>5s} {"source":25s} {"n":>3s} {"round1":>7s} {"at":>6s} '
      f'{"mu_1":>6s} {"mu_2":>6s} {"mu_10":>6s} {"median":>6s} {"max gap (ranks)":>17s} {"e^(2 gap)":>9s}')
for (task, sty), st in S.items():
    gap = f'{st["gap"]:.2f} ({st["gap_at"]}->{st["gap_at"] + 1})' if 'gap' in st else '-'
    fac = f'{np.exp(2 * st["gap"]):.0f}' if 'gap' in st else '-'
    med = f'{st["med"]:.2f}' if st['s'][list(st['ranks']).index(st['n'] - (st['n'] - 1) // 2)] < ONE32 else 'rounds'
    print(f'{st["title"]:7s} {sty:6s} {st["lr"]:6g} {st["epoch"]:5d} {st["src"]:25s} {st["n"]:3d} '
          f'{show_count(st["round1"]):>7s} {show_count(st["at"]) if st["at"] else "-":>6s} {st["mu1"]:6.2f} '
          f'{st.get("mu2", np.nan):6.2f} {st["mu10"]:6.2f} {med:>6s} {gap:>17s} {fac:>9s}')

# ---- numbers quoted in the appendix text
B = [t for _, t, _ in PANELS]; FULLB = [t for t in B if S[(t, 'ours')]['full']]
OTHER = [t for t in B if t != 'smnist']
rng = lambda xs, f='%.2f': f'{f % min(xs)} to {f % max(xs)}'
print('\nnot stored (order statistics only):', [f'{S[k]["title"]} {k[1]}' for k in S if not S[k]['full']],
      '| logged median = rank', {n: n - (n - 1) // 2 for n in sorted({st['n'] for st in S.values()})})
print('selected epochs over all 20 runs:', rng([st['epoch'] for st in S.values()], '%d'))
print('ours: coordinates that round to one per benchmark:', [show_count(S[(t, 'ours')]['round1']) for t in B])
print('ours: coordinates at the cap per benchmark:', [show_count(S[(t, 'ours')]['at']) for t in B],
      '| sMNIST median %.2f' % S[('smnist', 'ours')]['med'])
print('ours, other four benchmarks: largest coordinate', rng([S[(t, 'ours')]['mu1'] for t in OTHER]),
      '| median', rng([S[(t, 'ours')]['med'] for t in OTHER]), '| initial %.2f' % INIT)
print('ours, largest gap between adjacent coordinates (full spectra):', rng([S[(t, 'ours')]['gap'] for t in FULLB]),
      '| factor e^(2 gap) up to %.1f' % np.exp(2 * max(S[(t, 'ours')]['gap'] for t in FULLB)))
print('proj: coordinates at the clip', {S[(t, 'proj')]['title']: show_count(S[(t, 'proj')]['at']) for t in B})
for t in FULLB:      # the largest gap of projected Adam is the step from the clip to the next coordinate
    assert S[(t, 'proj')]['gap_at'] == S[(t, 'proj')]['at'][0]
    assert S[(t, 'sn')]['gap_at'] == S[(t, 'sn')]['at'][0] == 1
print('proj: next coordinate below the clip', rng([S[(t, 'proj')]['mu'][S[(t, 'proj')]['at'][0]] for t in FULLB]),
      '| gap', rng([S[(t, 'proj')]['gap'] for t in FULLB]),
      '| factor e^(2 gap)', rng([np.exp(2 * S[(t, 'proj')]['gap']) for t in FULLB], '%.2g'))
print('proj and sn: largest distance of a coordinate at the clip from the clip: %.4f' % max(
    np.max(np.abs(S[(t, k)]['mu'][:S[(t, k)]['at'][0]] - S[(t, k)]['level'])) for t in FULLB for k in ('proj', 'sn')))
# the methods keep sigma_1 <= args.cap (proj, sn) or mu_1 <= 7 (ours) in their own arithmetic; the stored spectrum is
# that of the single-precision weight, whose rounding can lift the largest coordinate slightly above the level
EXC = {(t, k): S[(t, k)]['mu1'] - S[(t, k)]['level'] for t in B for k in ('proj', 'sn', 'ours')}
print('largest excess of mu_1 above the clip or cap (all five benchmarks): proj %.4f, sn %.4f, ours %.4f -> at most %.3f'
      % tuple([max(v for (t, k), v in EXC.items() if k == kk) for kk in ('proj', 'sn', 'ours')]
              + [max(EXC.values())]))
print('sn: coordinates at the clip', {S[(t, 'sn')]['title']: show_count(S[(t, 'sn')]['at']) for t in B},
      '| gap from the first to the second', rng([S[(t, 'sn')]['gap'] for t in FULLB]),
      '| factor e^(2 gap)', rng([np.exp(2 * S[(t, 'sn')]['gap']) for t in FULLB], '%.2g'))
m = S[('smnist', 'ours')]['mu']
print('ours sMNIST: largest coordinate %.4f; coordinates within 0.005 / 0.01 / 0.02 / 0.05 of the cap: %s' % (
    m[0], [int(np.sum(np.abs(m - CAP) <= tol)) for tol in (0.005, 0.01, 0.02, 0.05)]))
print('sn: median', rng([S[(t, 'sn')]['med'] for t in B]), '| all below the initial value:',
      all(S[(t, 'sn')]['med'] < INIT for t in B))
print('chart: coordinates in the band sigma >= 1 - 2^-24', {f'{S[(t, "chart")]["title"]} (lr {S[(t, "chart")]["lr"]:g})':
                                                             show_count(S[(t, 'chart')]['round1']) for t in B})
s = S[('psfmnist', 'chart')]['s']   # the count depends on the threshold, so the text names the band, not "round to one"
print('chart pFMNIST: sigma >= 1 - 2^-24: %d; sigma > 1 - 2^-25 (rounds to 1.0 in float32): %d; sigma >= 1: %d'
      % (np.sum(s >= ONE32), np.sum(s > 1 - 2.0 ** -25), np.sum(s >= 1)))
NOROUND = [t for t in FULLB if S[(t, 'chart')]['round1'][1] == 0]
print('chart, benchmarks where none rounds:', [S[(t, 'chart')]['title'] for t in NOROUND],
      '| largest gap between adjacent coordinates', rng([S[(t, 'chart')]['gap'] for t in NOROUND]))
for t in ['scifar', 'UWaveGestureLibraryAll']:
    print(f'chart {S[(t, "chart")]["title"]}: largest coordinate {S[(t, "chart")]["mu1"]:.2f}, '
          f'median {S[(t, "chart")]["med"]:.2f}')
print('sCIFAR medians:', {sty: '%.3f' % S[('scifar', sty)]['med'] for _, sty in METHODS},
      '| ours minus initial %.3f' % (S[('scifar', 'ours')]['med'] - INIT))

# ---- figure
fig, axes = plt.subplots(1, len(PANELS), figsize=(FULL, 1.72), sharey=True)
for ax, (g, task, title) in zip(axes, PANELS):
    ax.axhspan(ROUND, TOP, color='#f6dcdc', lw=0, zorder=0)
    ax.axhline(CAP, color=COLOR['ours'], lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.axhline(INIT, color='#a0a0a0', lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    for key, sty in METHODS:
        st = S[(task, sty)]; kw = dict(color=COLOR[sty], zorder=4 if sty == 'ours' else 3)
        if st['full']:
            ax.plot(st['ranks'], shown(st['s']), lw=1.6 if sty == 'ours' else 1.0, **kw)
        elif sty == 'proj':      # order statistics only: markers, no line between them
            ax.plot(st['ranks'], shown(st['s']), ls='none', **SQ, **kw)
        else:
            ax.plot(st['ranks'], shown(st['s']), ls='none', marker='o', ms=3.6 if sty == 'ours' else 3.0, **kw)
    n = S[(task, 'ours')]['n']
    ax.set_xscale('log'); ax.set_xlim(0.8, n * 1.25)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, n])); ax.xaxis.set_major_formatter(FixedFormatter(['1', '10', str(n)]))
    ax.xaxis.set_minor_locator(FixedLocator([k * 10 ** j for j in (0, 1, 2) for k in range(2, 10) if k * 10 ** j < n]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-0.3, TOP); ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel('Index $i$'); panel_label(ax, title)
axes[0].set_ylabel(r'Memory coordinate $\mu_i$')
axes[0].text(1.0, (ROUND + TOP) / 2, r'$\sigma_i\approx1$ in single precision', fontsize=6.2, color='#a14a4a', va='center')
axes[0].text(30, CAP + 0.6, r'cap $\mu_{\max}$', fontsize=6.2, color=COLOR['ours'], va='center', ha='center')
axes[2].text(1.0, INIT + 0.5, 'initial', fontsize=6.2, color='#808080', va='center')
axes[1].text(150, 5.75, 'only $\\sigma_1$, $\\sigma_{10}$ and\nthe median logged', fontsize=6.2, color='#606060',
             va='center', ha='right', linespacing=1.2)
h = [Line2D([], [], color=COLOR[s], lw=1.6 if s == 'ours' else 1.0) for _, s in METHODS]
fig.legend(h, [MPL_NAME[s] for _, s in METHODS], loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.10),
           handlelength=1.6, columnspacing=1.2)
fit_and_save(fig, 'fig_app_spectrum', FULL, 1.806, relayout=lambda f: f.tight_layout(w_pad=0.4))
