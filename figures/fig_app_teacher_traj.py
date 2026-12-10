"""Appendix figure: relative error along the 2000 steps on teacher recurrences, each method at its best step size
(smallest final error, the rule of fig_teacher.py), for real and oscillatory modes at tau = 100, 1000 and 10000.

Step of a recorded error: experiments/run_teacher.py stores hist[::5] of the list built in teacher_pop.run, whose
k-th entry is the loss of W_k, evaluated before the (k+1)-th update (entry 0 is the shared initialization W_0). The j-th
of the 400 recorded values is therefore the error after 5j steps, j = 0, ..., 399 (steps 0 to 1995). This agrees with
the stored hits (exact steps from the full list) for every run: for each hit h, no recorded value with 5j < h is below
its threshold, and the recorded value at 5j = h is below it whenever h is a multiple of 5; the alternative reading
(error after 5j + 5 steps) contradicts 226 of the 1244 stored hits. The check is repeated and printed below."""
import json, glob, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from style import setup, COLOR, MPL_NAME, FULL, panel_label, fit_and_save
from paths import results_path
setup()

# ---- relative-error axis, drawn identically in fig_teacher.py, fig_teacher_ablation.py and fig_lr.py
FLOOR = 1e-17                     # only keeps log(0) finite; every error is plotted as computed
YLIM = (3e-18, 3)
PREC = 1e-13                      # band: errors at the precision of double arithmetic


def rel_err_axis(ax):
    ax.set_yscale('log'); ax.set_ylim(*YLIM)
    ax.yaxis.set_major_locator(FixedLocator([1e0, 1e-4, 1e-8, 1e-12, 1e-16]))
    ax.yaxis.set_minor_locator(FixedLocator(10.0 ** np.arange(-17, 1)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhspan(YLIM[0], PREC, color='#e6e6e6', lw=0, zorder=0)


EVERY = 5                         # recorded every 5 steps: hist[j] is the error after 5j steps
STEPS = 2000
LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
KINDS = [('normal', 'Real'), ('rotation', 'Oscillatory')]
TAUS = [(100.0, '10^2'), (1000.0, '10^3'), (10000.0, '10^4')]
# (data key, style key); CorrelationAdam is the data key 'ours_noT', its parallel-transport variant the data key 'ours'
METHODS = [('proj', 'proj'), ('sn', 'sn'), ('chart', 'chart'), ('ours', 'ours_T'), ('ours_noT', 'ours')]
SQ = dict(marker='s', ms=3.4, mfc='none', mew=0.8)    # projected Adam: open squares, it often coincides with sn
STYLE = {
    'proj': dict(lw=1.0, zorder=1.9),
    'sn': dict(lw=1.0, zorder=2.0),
    'chart': dict(lw=1.0, zorder=2.1),
    'ours_T': dict(lw=0.9, ls=(0, (3.2, 1.6)), zorder=3.0),
    'ours': dict(lw=1.6, zorder=4.0),
}

runs = {}
for f in glob.glob(results_path('teacher', '*.json')):
    r = json.load(open(f)); a = r['args']
    runs[(a['kind'], float(a['tau']), a['method'], a['lr'])] = r


def score(r):
    return abs(r['final']) if math.isfinite(r['final']) else math.inf


def best_run(kind, tau, key):
    """Step size with the smallest |final| over the grid (fig_teacher.py); ties go to the smaller step size."""
    lrs = [lr for lr in LRS if (kind, tau, key, lr) in runs]
    lr = min(lrs, key=lambda x: (score(runs[(kind, tau, key, x)]), x))
    return lr, runs[(kind, tau, key, lr)]


# ---- check of the step of each recorded value against the exact hits (see the docstring)
ok = bad_alt = n_hits = 0
for r in runs.values():
    H = r['hist']
    for thr_s, h in r['hits'].items():
        thr = float(thr_s)
        below = [j for j, x in enumerate(H) if x == x and x < thr]
        if h is None:
            assert not below, 'a recorded value is below a threshold that the run never reached'
            continue
        n_hits += 1
        first = below[0] if below else None

        def agrees(shift):
            """recorded value j is the error after 5j + shift steps: none is below thr before step h, and the one
            recorded at step h (if h is recorded) is below thr"""
            step = None if first is None else EVERY * first + shift
            return (step is None or step >= h) and (h % EVERY != shift % EVERY or step == h)
        ok += agrees(0)
        bad_alt += not agrees(EVERY)
print(f'recorded step check: {ok} of {n_hits} hits agree with step 5j; {bad_alt} contradict step 5j+5')
assert ok == n_hits
same0 = {}
for (kind, tau, key, lr), r in runs.items():
    same0.setdefault((kind, tau), []).append(r['hist'][0])
print('largest spread of hist[0] over methods and step sizes of one teacher: %.1e'
      % max(max(v) - min(v) for v in same0.values()))

# ---- figure
fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.55), sharex=True, sharey=True)
letters = iter('abcdef')
for row, (kind, kname) in enumerate(KINDS):
    for col, (tau, ttex) in enumerate(TAUS):
        ax = axes[row, col]
        ax.axhline(1e-3, color='#b0b0b0', lw=0.6, ls='--', zorder=1)
        print(f'==== {kname} modes, tau = {tau:g}')
        for key, sty in METHODS:
            lr, r = best_run(kind, tau, key)
            H = np.array(r['hist'], float)
            fin = np.isfinite(H)
            if not fin.all() or len(H) != STEPS // EVERY:
                print(f'   NOTE {key}: {len(H)} recorded values, {int((~fin).sum())} non-finite')
            y = np.where(fin, np.maximum(np.abs(H), FLOOR), np.nan)
            x = EVERY * np.arange(len(H))
            ax.plot(x, y, color=COLOR[sty], solid_capstyle='butt', **STYLE[sty])
            if sty == 'proj':
                ax.plot(x, y, ls='none', color=COLOR[sty], markevery=(20, 40), zorder=2.6, **SQ)
            # numbers quoted in the text and caption
            a = np.abs(H)
            dp = np.nonzero(a < PREC)[0]
            dp_from = None
            if len(dp) and np.all(a[dp[0]:] < PREC): dp_from = EVERY * dp[0]
            tail = a[1000 // EVERY:]                        # recorded steps 1000 to 1995
            print(f'   {key:9s} lr={lr:<6g} first below 1e-3 at step {r["hits"]["0.001"]} (hits {r["hits"]}); '
                  f'|final| (lowest over the last 20 steps) {abs(r["final"]):.2e}; recorded at step '
                  f'{EVERY * (len(H) - 1)}: {a[-1]:.2e}; below 1e-13 at every recorded step from {dp_from}; '
                  f'steps 1000-1995: {tail.min():.2e} to {tail.max():.2e}; whole run: {a.min():.2e} to {a.max():.2e}')
            h3 = r['hits']['0.001']
            if h3 is not None and h3 < STEPS - EVERY:
                j3 = h3 // EVERY + 1                        # first recorded step after the crossing
                print(f'             after step {h3}: highest recorded error {a[j3:].max():.2e} '
                      f'(step {EVERY * (j3 + int(a[j3:].argmax()))})')
        ax.set_xlim(0, STEPS); ax.set_xticks([0, 500, 1000, 1500, 2000])
        rel_err_axis(ax)
        panel_label(ax, f'({next(letters)}) {kname}, $\\tau_\\star={ttex}$')
        if row == 1: ax.set_xlabel('Step')
        if col == 0: ax.set_ylabel('Relative error')
axes[0, 0].text(1990, 1.6e-3, r'error $10^{-3}$', fontsize=6.5, color='#808080', ha='right', va='bottom')

# ---- inset of panel (c): the end of the run of CorrelationAdam, every recorded value marked, in the empty middle
lr_c, r_c = best_run('normal', 10000.0, 'ours_noT')
a = np.abs(np.array(r_c['hist']))
ax = axes[0, 2]
ins = ax.inset_axes([0.21, 0.345, 0.46, 0.30])
ins.plot(EVERY * np.arange(len(a)), np.maximum(a, FLOOR), color=COLOR['ours'], lw=1.1, marker='o', ms=1.9, zorder=3)
ins.axhline(1e-3, color='#b0b0b0', lw=0.6, ls='--', zorder=1)
ins.set_xlim(1880, 2000); ins.set_yscale('log'); ins.set_ylim(3e-8, 3e-3)
ins.set_xticks([1900, 1950, 2000]); ins.set_yticks([1e-7, 1e-5, 1e-3])
ins.yaxis.set_minor_locator(FixedLocator(10.0 ** np.arange(-7, -2))); ins.yaxis.set_minor_formatter(NullFormatter())
ins.tick_params(labelsize=6.5, length=2, pad=1.5)
ins.grid(False)
for sp in ins.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color('#808080')
rect, links = ax.indicate_inset_zoom(ins, edgecolor='#9a9a9a', alpha=1.0, lw=0.5)
for c in links: c.set_linewidth(0.5)
# links: lower-left, upper-left, lower-right, upper-right corners (matplotlib 3.5). The upper-left connector would
# cross the descending curve of CorrelationAdam near step 1700; keep only the lower-right one, which stays below it.
links[1].set_visible(False)

# ---- one legend row above the panels; CorrelationAdam and its variant last
order = ['proj', 'sn', 'chart', 'ours', 'ours_T']
handles = []
for s in order:
    kw = {k: v for k, v in STYLE[s].items() if k != 'zorder'}
    handles.append(Line2D([], [], color=COLOR[s], **kw, **(SQ if s == 'proj' else {})))
fig.legend(handles, [MPL_NAME[s] for s in order], loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.045),
           handlelength=2.0, columnspacing=1.2)
fit_and_save(fig, 'fig_app_teacher_traj', FULL, 3.675, relayout=lambda f: f.tight_layout(w_pad=0.8, h_pad=0.6))

# ---- further numbers quoted in the text
# the oscillation of CorrelationAdam at the end of the run with real modes and tau = 10^4
j_min = int(np.argmin(a))                            # lowest recorded error of the run
j_max = j_min + int(np.argmax(a[j_min:]))            # highest recorded error after it
last20 = a[(STEPS - 20 + EVERY - 1) // EVERY:]       # recorded values within the last 20 steps (1980 to 1995)
print(f'CorrelationAdam, real modes, tau=1e4, lr={lr_c:g}: first below 1e-3 at step {r_c["hits"]["0.001"]}, '
      f'lowest recorded error {a[j_min]:.2e} at step {EVERY * j_min}, highest recorded error after it '
      f'{a[j_max]:.2e} at step {EVERY * j_max}; last 20 steps: lowest error {abs(r_c["final"]):.2e} (final), '
      f'highest recorded value {last20.max():.2e} at step {EVERY * (len(a) - len(last20) + int(last20.argmax()))}')
print('   recorded errors from step %d on: %s' % (EVERY * j_min, ' '.join('%.1e' % v for v in a[j_min:])))
print(f'   recorded steps up to {EVERY * j_min} at which the error is higher than at the recorded step before: '
      f'{[EVERY * j for j in range(1, j_min + 1) if a[j] > a[j - 1]]}')
# frame against parallel transport at every step size
print('|final| for every step size (frame / transport):')
for kind, _ in KINDS:
    for tau, _ in TAUS:
        fr = [score(runs[(kind, tau, 'ours_noT', lr)]) for lr in LRS]
        tr = [score(runs[(kind, tau, 'ours', lr)]) for lr in LRS]
        print(f'   {kind:8s} tau={tau:<6g}', '  '.join(f'{lr:g}: {f:.1e} / {t:.1e}' for lr, f, t in zip(LRS, fr, tr)))
        print(f'      over the grid: frame {min(fr):.3e} to {max(fr):.3e}, transport {min(tr):.3e} to {max(tr):.3e}')
big = [(kind, tau) for kind, _ in KINDS for tau, _ in TAUS
       if score(runs[(kind, tau, 'ours', 0.1)]) < score(runs[(kind, tau, 'ours_noT', 0.1)])]
print(f'step size 0.1: transport ends lower than the frame in {len(big)} of {len(KINDS) * len(TAUS)} cases: {big}')
# no method reaches 1e-2 on the oscillatory teacher with tau = 10^4, at any step size
print('oscillatory modes, tau=1e4: fewest steps to 1e-2 over all step sizes:',
      {key: min((h for h in (runs[('rotation', 10000.0, key, lr)]['hits']['0.01'] for lr in LRS) if h is not None),
                default=None) for key, _ in METHODS})
# negative recorded losses (round-off) among the plotted runs, shown in absolute value
neg = [x for kind, _ in KINDS for tau, _ in TAUS for key, _ in METHODS for x in best_run(kind, tau, key)[1]['hist'] if x < 0]
print(f'plotted runs: {len(neg)} negative recorded losses, most negative {min(neg):.1e}')
