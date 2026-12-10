"""Appendix: the jumps of the training loss of CorrelationAdam and its cap (Table tab:app-cap-events).

Writes figures/out/tables/appx_variants_cap.tex in full (Table tab:app-cap-events and one paragraph, for Appendix
app:res-dynamics) and prints every number quoted there (run: python figures/make_app_variants_cap.py). The runs
of the two variants of CorrelationAdam on permuted MNIST are no longer reported in the paper; the script still loads
them and prints their numbers, because several checks of the cap events use them.

Definitions
  reported run    the finished (done) 2000-epoch run with the highest best['val'] over its step sizes (Table 2)
  selected epoch  the evaluation with the highest validation accuracy, the earliest among ties (the training code
                  updates best only when va > best['val']); checked against the stored best of every run used
  mu_1            artanh(smax), the largest memory coordinate of the recurrent weight. The logs hold the singular
                  values of the single-precision weight, computed in double precision (run_smnist.py, run_ucr.py)
  at the cap      mu_1 >= MU_MAX - TOL with TOL = 0.01. CorrelationAdam caps its double-precision copy exactly at
                  MU_MAX (src/mbopt/optim.py), so a logged mu_1 above MU_MAX comes from rounding that copy to
                  single precision; such excesses reach 0.004 (five reported runs) and 0.011 (transport variants),
                  so the logs resolve the cap only to about 0.01. The script prints the range of tolerances that leaves
                  every cap entry of both tables unchanged, and the first epochs under the stricter tests
                  sigma_1 >= tanh(7)(1 - 1e-9) and mu_1 >= 7 - 1e-6
  jump            an evaluation whose training loss (mean mini-batch loss of that epoch) exceeds JUMP = 100 times
                  that of the previous evaluation, ten epochs earlier
  recovery        epochs from a jump to the first later evaluation with training loss below LOW = 1e-6
Test data play no role in any choice."""
import glob, json, math, os, statistics
from paths import ROOT, RESULTS, TABLES

RAW = RESULTS
OUT = os.path.join(TABLES, 'appx_variants_cap.tex')

MU_MAX = 7.0             # cap of CorrelationAdam in single precision (src/mbopt/optim.py, mu_max)
TOL = 0.01               # 'at the cap': mu_1 >= MU_MAX - TOL (see the docstring)
JUMP = 100.0             # a jump: training loss more than JUMP times that of the previous evaluation
LOW = 1e-6               # recovery: training loss back below LOW
LR_VAR = 1e-2            # step size of the three variants on pMNIST
NLAST = 10               # 'last 100 epochs': the last ten evaluations, as in claims_check.py
PRE_FROM = 100           # means before the jumps: from epoch 100 to the evaluation before the first jump of any variant
BAND = 1 - 2.0 ** -24    # sigma >= BAND: one up to single-precision rounding (Figure fig:app-memory)
TOL_SIG = MU_MAX - math.atanh(math.tanh(MU_MAX) * (1 - 1e-9))   # sigma_1 >= tanh(7)(1 - 1e-9), as a mu tolerance
TOL_STRICT = 1e-6        # mu_1 >= 7 - 1e-6
BENCH = [('seq', 'smnist', 'sMNIST'), ('seq', 'psmnist', 'pMNIST'), ('seq', 'psfmnist', 'pFMNIST'),
         ('seq', 'scifar', 'sCIFAR'), ('ucr', 'UWaveGestureLibraryAll', 'UWave')]
EXTRA_UCR = ['FordA', 'StarLightCurves', 'MixedShapesRegularTrain']   # the three further UCR series
VARIANTS = [('ours_noT', '\\our{} (M\\"obius frame)', 'frame'), ('ours', 'Parallel transport', 'transport'),
            ('ours_elem', 'Transport + entrywise moment', 'entrywise')]
WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']


# ------------------------------------------------------------------------------------------------ data helpers
def mu(s):
    return math.atanh(s) if s < 1 else math.inf


def load(path):
    r = json.load(open(path))
    r['file'] = os.path.relpath(path, RAW)
    return r


def finished(group, task, method):
    out = [load(f) for f in sorted(glob.glob(os.path.join(RAW, group, f'{task}_{method}_[0-9]*.json')))]
    return [r for r in out if r.get('done') and 'val' in r['best']]


def reported(group, task, method):
    rs = finished(group, task, method)
    if not rs: return None
    top = max(r['best']['val'] for r in rs)
    assert sum(r['best']['val'] == top for r in rs) == 1, f'tie of best validation over step sizes: {task} {method}'
    return next(r for r in rs if r['best']['val'] == top)


def at_lr(group, task, method, lr):
    rs = [r for r in finished(group, task, method) if abs(r['args']['lr'] - lr) < 1e-12]
    assert len(rs) == 1, (task, method, lr)
    return rs[0]


def selected(r):
    """Evaluation with the highest validation accuracy, the earliest among ties; must match the stored best."""
    log = r['log']
    top = max(x['val_acc'] for x in log)
    x = next(x for x in log if x['val_acc'] == top)
    b = r['best']
    assert x['epoch'] == b['epoch'] and x['val_acc'] == b['val'] and x['test_acc'] == b['test_acc'], r['file']
    return x


def jumps(log):
    return [i for i in range(1, len(log)) if log[i]['train'] > JUMP * log[i - 1]['train']]


def at_cap(x, tol=TOL):
    return mu(x['smax']) >= MU_MAX - tol


def first_cap(log, tol=TOL):
    return next((x['epoch'] for x in log if at_cap(x, tol)), None)


def recovery(log, i):
    e = log[i]['epoch']
    return next((x['epoch'] - e for x in log[i + 1:] if x['train'] < LOW), None)


def mean(xs):
    return statistics.fmean(xs)


def check_log(r):
    L = r['log']
    assert len(L) == 201 and L[0]['epoch'] == 1 and all(L[k]['epoch'] == 10 * k for k in range(1, 201)), r['file']


# ------------------------------------------------------------------------------------------------ formatting
def pct(v):                      # an accuracy in [0, 1] as percent with two decimals (text mode)
    return f'{100 * v:.2f}'


def gap(a, b):                   # difference of two accuracies as printed (rounded first), in points
    return f'{round(100 * a, 2) - round(100 * b, 2):.2f}'


def loss(x):
    """Two significant digits: a decimal from 0.01 on, mantissa times a power of ten below (text mode)."""
    if x >= 0.01:
        d = max(0, 1 - int(math.floor(math.log10(x))))
        return f'{x:.{d}f}'
    e = int(math.floor(math.log10(x)))
    c = round(x / 10 ** e, 1)
    if c >= 10: c, e = round(c / 10, 1), e + 1
    return f'{c:.1f}$\\cdot$10\\tneg{{{-e}}}'


def plain(s):                    # the TeX string as plain text, for the printout
    return (s.replace('$\\cdot$10\\tneg{', 'e-').replace('10\\tneg{', '1e-').replace('\\textbf{', '')
            .replace('}', ''))


def bold_if(s, cond):
    return f'\\textbf{{{s}}}' if cond else s


def epochs_list(es):             # 600, 1100 and 1560
    es = [f'{e}' for e in es]
    return es[0] if len(es) == 1 else ', '.join(es[:-1]) + ' and ' + es[-1]


Q = {}                           # every number quoted in the text: name -> TeX string (printed at the end)


def q(name, tex):
    Q[name] = tex
    return tex


# ================================================================================================ part 1: variants
var = {m: at_lr('seq', 'psmnist', m, LR_VAR) for m, _, _ in VARIANTS}
chart = reported('seq', 'psmnist', 'chart')
rows1 = [(m, name, short, var[m]) for m, name, short in VARIANTS] + [('chart', 'Fixed exponential chart', 'chart', chart)]
for _, _, _, r in rows1: check_log(r)
first_jump_any = min(r['log'][jumps(r['log'])[0]]['epoch'] for r in var.values())   # first jump of any variant
jump_frame = var['ours_noT']['log'][jumps(var['ours_noT']['log'])[0]]['epoch']
V = {}
for m, name, short, r in rows1:
    L = r['log']
    s = selected(r)
    J = jumps(L)
    top = max(x['val_acc'] for x in L)
    k0 = next(k for k, x in enumerate(L) if x['epoch'] == first_jump_any)
    before = L[:k0]                                               # every evaluation before the first jump of any variant
    pre = [x for x in before if x['epoch'] >= PRE_FROM]           # ... from epoch 100 on, for the means
    post = [x for x in L if x['epoch'] >= jump_frame]             # from the jump of the frame to epoch 2000
    fc = first_cap(L)
    V[m] = dict(name=name, short=short, file=r['file'], lr=r['args']['lr'], sel=s, val=s['val_acc'], test=s['test_acc'],
                ties=[(x['epoch'], x['test_acc']) for x in L if x['val_acc'] == top],
                fin=L[-1]['test_acc'], last_test=mean([x['test_acc'] for x in L[-NLAST:]]),
                last_epochs=(L[-NLAST]['epoch'], L[-1]['epoch']), cap=fc, J=J, jump_epochs=[L[i]['epoch'] for i in J],
                low_after=min(x['train'] for x in L[J[0]:]) if J else None, before=before,
                pre_epochs=(pre[0]['epoch'], pre[-1]['epoch']), pre_test=mean([x['test_acc'] for x in pre]),
                pre_val=mean([x['val_acc'] for x in pre]),
                post_val=mean([x['val_acc'] for x in post]), n_post=len(post),
                rec=[recovery(L, i) for i in J], mu_max_log=max(mu(x['smax']) for x in L),
                n_at_cap_from=(sum(at_cap(x) for x in L if fc is not None and x['epoch'] >= fc),
                               sum(1 for x in L if fc is not None and x['epoch'] >= fc)))
F, T, E, C = V['ours_noT'], V['ours'], V['ours_elem'], V['chart']
assert all(abs(V[m]['lr'] - LR_VAR) < 1e-12 for m in V), 'the reported chart run on pMNIST is not at 1e-2'
assert F['pre_epochs'] == (PRE_FROM, first_jump_any - 10) and len(F['before']) == 60
# before the first jump of any variant, the frame is below both variants on the test set at every evaluation
below = {m: sum(a['test_acc'] < b['test_acc'] for a, b in zip(F['before'], V[m]['before'])) for m in ('ours', 'ours_elem')}
assert all(n == len(F['before']) for n in below.values()), 'the frame is not below both variants at every evaluation'
val_above = {m: sum(a['val_acc'] > b['val_acc'] for a, b in zip(F['before'], V[m]['before'])) for m in ('ours', 'ours_elem')}

# bold: the highest accuracy in each column (over all four rows)
cols = {k: max(V[m][k] for m in V) for k in ('val', 'test', 'fin', 'last_test')}
assert all(sum(V[m][k] == cols[k] for m in V) == 1 for k in cols), 'tie for the highest value of a column'
tab1 = []
for k, (m, name, short, r) in enumerate(rows1):
    d = V[m]
    pre_ = '\\rowcolor{oursbg}' if m == 'ours_noT' else ('\\rowcolor{zebrabg}' if k == 2 else '')
    if m == 'chart': tab1.append('\\midrule')
    cap = '--' if d['cap'] is None else (f'({d["cap"]})' if m == 'chart' else f'{d["cap"]}')
    cells = [name, f'{d["sel"]["epoch"]}'] + [bold_if(pct(d[c]), d[c] == cols[c]) for c in ('val', 'test', 'fin', 'last_test')] + \
            [cap, f'{len(d["J"])}', loss(d['low_after'])]
    tab1.append(f'{pre_}' + ' & '.join(cells) + '\\\\')

# -- checks of the statements of part 1
LF, LT, LE, LC = (var['ours_noT']['log'], var['ours']['log'], var['ours_elem']['log'], chart['log'])
jF = F['J'][0]
assert F['jump_epochs'] == [jump_frame] and F['rec'] == [None], 'the frame was expected to jump once and not to recover'
assert F['cap'] == jump_frame and not at_cap(LF[jF - 1]), 'the frame reaches the cap in its jump'
assert F['sel']['epoch'] < jump_frame and all(e < jump_frame for e, _ in F['ties'])
tie_tests = [t for _, t in F['ties']]
assert max(tie_tests) < min(T['test'], E['test']), 'a tied epoch of the frame is as accurate as a variant'
assert F['val'] > max(T['val'], E['val']) and F['test'] < min(T['test'], E['test'])
assert F['pre_val'] > max(T['pre_val'], E['pre_val']) and F['pre_test'] < min(T['pre_test'], E['pre_test'])
assert F['fin'] < min(T['fin'], E['fin']) and F['last_test'] < min(T['last_test'], E['last_test'])
pre_gaps = [float(gap(T['test'], F['test'])), float(gap(E['test'], F['test'])),
            float(gap(T['pre_test'], F['pre_test'])), float(gap(E['pre_test'], F['pre_test']))]
end_gaps = [float(gap(T['fin'], F['fin'])), float(gap(E['fin'], F['fin'])),
            float(gap(T['last_test'], F['last_test'])), float(gap(E['last_test'], F['last_test']))]
assert 0.1 < min(pre_gaps) and max(pre_gaps) < 1 and min(end_gaps) > 2, 'pre-jump gaps: a few tenths; end gaps above two'
assert T['cap'] == T['jump_epochs'][0] and not at_cap(LT[T['J'][0] - 1]), 'transport reaches the cap in its first jump'
assert E['cap'] < E['jump_epochs'][0]
for m in ('ours', 'ours_elem'):                                   # at the cap at every evaluation once reached
    assert V[m]['n_at_cap_from'][0] == V[m]['n_at_cap_from'][1], m
rec_var = [v for m in ('ours', 'ours_elem') for v in V[m]['rec']]
assert all(v is not None for v in rec_var), 'a jump of a transport variant did not recover'
assert T['jump_epochs'][1] < T['sel']['epoch'] < T['jump_epochs'][2], 'parallel transport: selected after two jumps'
assert E['sel']['epoch'] < E['jump_epochs'][0]
post_frame = LF[jF:]
after_val = [x['val_acc'] for x in post_frame]
assert F['post_val'] < min(T['post_val'], E['post_val'])
last_cap_frame = max(x['epoch'] for x in LF if at_cap(x))
assert all(mu(x['smax']) < MU_MAX for x in LF), 'the logged mu_1 of the frame never exceeds 7'
# the chart: no cap; its largest coordinate first exceeds 7 at the epoch of its 'Cap from' entry and stays above
c_above = next(x['epoch'] for k_, x in enumerate(LC) if all(mu(y['smax']) > MU_MAX for y in LC[k_:]))
assert c_above == C['cap'] and all(mu(x['smax']) < MU_MAX - TOL for x in LC if x['epoch'] < c_above)
assert all(V[m][c] > C[c] for m in ('ours_noT', 'ours', 'ours_elem') for c in ('val', 'test', 'fin', 'last_test'))
assert C['jump_epochs'][-1] == 2000

# (the variants are no longer reported in the paper: no numbers of them are quoted)

# ================================================================================================ part 2: cap events
B = {}
for g, t, label in BENCH:
    r = reported(g, t, 'ours_noT')
    check_log(r)
    L = r['log']
    J = jumps(L)
    ev_ = []
    for i in J:
        a, b = L[i - 1], L[i]
        ev_.append(dict(epoch=b['epoch'], prev_epoch=a['epoch'], loss=(a['train'], b['train']), mu=(mu(a['smax']), mu(b['smax'])),
                        val=(a['val_acc'], b['val_acc']), cap=(at_cap(a), at_cap(b)), rec=recovery(L, i),
                        low_after=min(x['train'] for x in L[i:]),
                        val_back=next((x['epoch'] - b['epoch'] for x in L[i:] if x['val_acc'] >= a['val_acc']), None)))
    fc = first_cap(L)
    from_cap = [x for x in L if fc is not None and x['epoch'] >= fc]
    B[label] = dict(run=r, log=L, J=J, ev=ev_, cap=fc, mu_max=max(mu(x['smax']) for x in L),
                    n_at_cap=sum(at_cap(x) for x in from_cap), n_from_cap=len(from_cap),
                    mu_min_from_cap=min((mu(x['smax']) for x in from_cap), default=None),
                    last_at_cap=max((x['epoch'] for x in L if at_cap(x)), default=None), sel=selected(r))

tab2 = []
for k, (g, t, label) in enumerate(BENCH):
    d = B[label]
    if not d['ev']:
        assert d['cap'] is None
        tab2.append(f'\\rowcolor{{oursbg}}{label} & never & \\multicolumn{{8}}{{l}}{{no jump; $\\mu_1$ at most {d["mu_max"]:.2f}}}\\\\')
    else:
        n = len(d['ev'])
        for j, e in enumerate(d['ev']):
            lab = (f'\\multirow{{-{n}}}{{*}}{{{label}}}' if n > 1 else label) if j == n - 1 else ''
            cap = (f'\\multirow{{-{n}}}{{*}}{{{d["cap"]}}}' if n > 1 else f'{d["cap"]}') if j == n - 1 else ''
            rec = 'never' if e['rec'] is None else f'{e["rec"]}'
            cells = [lab, cap, f'{e["epoch"]}', loss(e['loss'][0]), loss(e['loss'][1]), f'{e["mu"][0]:.2f}',
                     f'{e["mu"][1]:.2f}', pct(e['val'][0]), pct(e['val'][1]), rec]
            tab2.append('\\rowcolor{oursbg}' + ' & '.join(cells) + '\\\\')
    if k < len(BENCH) - 1: tab2.append('\\midrule')

# -- checks of the statements of part 2
EV = [e for lab in B for e in B[lab]['ev']]
S, P = B['sMNIST'], B['pMNIST']
SL, PL = S['log'], P['log']
assert [e['epoch'] for e in S['ev']] == [710, 1120, 1530, 1940] and [e['epoch'] for e in P['ev']] == [jump_frame]
assert P['run']['file'] == var['ours_noT']['file'] and P['ev'][0]['low_after'] == F['low_after']
assert all(e['cap'][1] for e in EV), 'a jump of CorrelationAdam without the cap'
assert all(e['cap'][0] for e in S['ev']) and not P['ev'][0]['cap'][0]
assert all(B[lab]['cap'] is None and not B[lab]['ev'] for lab in ('pFMNIST', 'sCIFAR', 'UWave'))
assert all(e['rec'] is not None for e in S['ev']) and P['ev'][0]['rec'] is None
s_spacing = sorted({b['epoch'] - a['epoch'] for a, b in zip(S['ev'], S['ev'][1:])})
assert len(s_spacing) == 1, 'the jumps on sMNIST are not evenly spaced'
assert S['ev'][1]['epoch'] < S['sel']['epoch'] < S['ev'][2]['epoch'], 'sMNIST: selected between jumps 2 and 3'
assert max(mu(x['smax']) for x in PL) == P['ev'][0]['mu'][1], 'pMNIST: the largest logged mu_1 is at the jump'
lb = [e['loss'][0] for e in EV]; la = [e['loss'][1] for e in EV]
# the three further UCR series: CorrelationAdam jumps once, on FordA, from below the cap to the cap
extra = {t: reported('ucr', t, 'ours_noT') for t in EXTRA_UCR}
for t, r in extra.items(): check_log(r)
extra_jumps = {t: jumps(r['log']) for t, r in extra.items()}
assert len(extra_jumps['FordA']) == 1 and not any(extra_jumps[t] for t in EXTRA_UCR if t != 'FordA')
LFA = extra['FordA']['log']; iFA = extra_jumps['FordA'][0]
fa = LFA[iFA - 1], LFA[iFA]
assert at_cap(fa[1]) and not at_cap(fa[0])
# jumps elsewhere: the reported chart runs, the chart at 1e-3 on pMNIST, the capped chart, the frozen entrywise variant
chart_rep = {label: reported(g, t, 'chart') for g, t, label in BENCH}
chart_jumps = {label: len(jumps(r['log'])) for label, r in chart_rep.items()}
chart_lr = {label: r['args']['lr'] for label, r in chart_rep.items()}
assert chart_jumps['pMNIST'] == chart_jumps['pFMNIST'] == 12 and not any(chart_jumps[k] for k in ('sMNIST', 'sCIFAR', 'UWave'))
assert chart_lr['pMNIST'] == chart_lr['pFMNIST'] == 1e-2 and all(chart_lr[k] == 1e-3 for k in ('sMNIST', 'sCIFAR', 'UWave'))
band_from = {}
for label in ('pMNIST', 'pFMNIST'):
    Lc = chart_rep[label]['log']
    band_from[label] = next(x['epoch'] for k_, x in enumerate(Lc) if all(y['smax'] >= BAND for y in Lc[k_:]))
    assert all(Lc[i - 1]['epoch'] >= band_from[label] for i in jumps(Lc)), 'a chart jump before its band'
assert band_from['pMNIST'] == band_from['pFMNIST']
c3 = at_lr('seq', 'psmnist', 'chart', 1e-3); Lc3 = c3['log']; Jc3 = jumps(Lc3)
assert len(Jc3) == 1
c3_mu_max = max(mu(x['smax']) for x in Lc3)
assert c3_mu_max < MU_MAX - TOL
ccap = {label: finished(g, t, 'chart_cap') for g, t, label in BENCH}
ccap_jumps = {label: [len(jumps(r['log'])) for r in rs] for label, rs in ccap.items()}
cc = at_lr('seq', 'psmnist', 'chart_cap', 1e-2); Lcc = cc['log']; Jcc = jumps(Lcc)
assert all(at_cap(Lcc[i - 1]) and at_cap(Lcc[i]) for i in Jcc), 'a jump of the capped chart away from the cap'
assert sum(sum(v) for v in ccap_jumps.values()) == len(Jcc), 'the capped chart jumps outside pMNIST'
assert {k for k, v in ccap_jumps.items() if v} == {'sMNIST', 'pMNIST', 'pFMNIST', 'UWave'}, 'benchmarks of Table tab:chartcap'
k_fr = E['J'][1]                                                  # second jump of the entrywise variant
frozen = [(x['smax'], x['s10'], x['smed']) for x in LE[k_fr:]]
assert len(set(frozen)) == 1, 'the logged singular values of the entrywise variant change after its second jump'
assert at_cap(dict(smax=LE[k_fr]['smed'])), 'median coordinate of the entrywise variant not at the cap'
late_elem = [e for e in E['jump_epochs'] if e > E['jump_epochs'][1]]
assert late_elem
# jumps of different runs on pMNIST at the same evaluation (run_smnist.py seeds the data split and the mini-batch
# order, so every pMNIST run draws the same mini-batches in the same order)
pm = {os.path.basename(f)[len('psmnist_'):-len('.json')]: load(f) for f in sorted(glob.glob(os.path.join(RAW, 'seq', 'psmnist_*.json')))}
pm = {k: r for k, r in pm.items() if r.get('done')}
for r in pm.values():
    assert all(r['args'][a] == var['ours_noT']['args'][a] for a in ('ntrain', 'nval', 'batch', 'task')), r['file']
pm_jumps = {k: [r['log'][i]['epoch'] for i in jumps(r['log'])] for k, r in pm.items()}
by_epoch = {}
for k, es in pm_jumps.items():
    for e in es: by_epoch.setdefault(e, []).append(k)
shared = {e: ks for e, ks in sorted(by_epoch.items()) if len(ks) >= 2}
n_pairs = sum(len(ks) * (len(ks) - 1) // 2 for ks in shared.values())
triples = {e: sorted(ks) for e, ks in shared.items() if len(ks) >= 3}
assert triples == {1100: ['chart_1e-2', 'chart_1e-3', 'ours_1e-2'], 1560: ['chart_cap_1e-2', 'ours_1e-2', 'ours_elem_1e-2']}
assert all(at_cap(x) for x in LT if x['epoch'] in (1090, 1100)) and max(mu(x['smax']) for x in Lc3) < MU_MAX - TOL
# rounding: the logged mu_1 above the cap (only rounding of the capped double-precision copy can give mu_1 > 7)
lift_ours = max(B[lab]['mu_max'] for lab in B) - MU_MAX
lift_var = max(V[m]['mu_max_log'] for m in ('ours', 'ours_elem')) - MU_MAX
assert 0 < lift_ours < TOL and lift_var > lift_ours
# sMNIST: between its first epoch at the cap and the first logged mu_1 above 7
s_first_above = next(x['epoch'] for x in SL if mu(x['smax']) > MU_MAX)
s_between = [mu(x['smax']) for x in SL if S['cap'] <= x['epoch'] < s_first_above]
assert all(v < MU_MAX for v in s_between)
sv_final = sorted((mu(s) for s in S['run']['svals_final']), reverse=True)
assert len(sv_final) == 128 and abs(sv_final[0] - mu(SL[-1]['smax'])) < 1e-12
n_final_near = sum(v >= MU_MAX - TOL for v in sv_final); n_final_above = sum(v > MU_MAX for v in sv_final)
final_near_min = min(v for v in sv_final if v >= MU_MAX - TOL)
# tolerance: the range that leaves every cap entry of both tables unchanged (first epochs, the chart's entry, and the
# at-cap marks before and after each jump), and the range that leaves the first epochs alone
CAPLOGS = [B[lab]['log'] for lab in B] + [var[m]['log'] for m in var] + [LC]


def tol_range(logs, marks):
    lo, hi = 0.0, math.inf
    for L in logs:
        fc = first_cap(L)
        if fc is None:                                            # must stay below the cap
            hi = min(hi, MU_MAX - max(mu(x['smax']) for x in L)); continue
        i = next(k for k, x in enumerate(L) if x['epoch'] == fc)
        lo = max(lo, MU_MAX - mu(L[i]['smax']))                   # the first epoch must still pass
        hi = min(hi, MU_MAX - max(mu(x['smax']) for x in L[:i]))  # earlier ones must still fail
    for v, flag in marks:                                         # an at-cap mark of Table tab:app-cap-events
        if flag: lo = max(lo, MU_MAX - v)
        else: hi = min(hi, MU_MAX - v)
    return lo, hi


marks = [(e['mu'][j], e['cap'][j]) for e in EV for j in (0, 1)]
lo_all, hi_all = tol_range(CAPLOGS, marks)
lo_fc, hi_fc = tol_range(CAPLOGS, [])
assert lo_all <= TOL < hi_all and lo_fc < lo_all
for tol in (lo_all + 1e-9, hi_all - 1e-9):                       # sanity check of the range
    assert [first_cap(L, tol) for L in CAPLOGS] == [first_cap(L) for L in CAPLOGS]
    assert [(e['mu'][j] >= MU_MAX - tol) for e in EV for j in (0, 1)] == [f for _, f in marks]
first_sig = {'sMNIST': first_cap(SL, TOL_SIG), 'pMNIST': first_cap(PL, TOL_SIG)}
first_strict = {'sMNIST': first_cap(SL, TOL_STRICT), 'pMNIST': first_cap(PL, TOL_STRICT)}
assert first_sig['pMNIST'] == P['cap'] and first_strict['pMNIST'] is None
assert first_sig['sMNIST'] > S['cap'] and first_strict['sMNIST'] > S['cap']
q_lo_all = math.ceil(lo_all * 1e4) / 1e4; q_hi_all = math.floor(hi_all * 1e4) / 1e4
q_lo_fc = math.ceil(lo_fc * 1e4) / 1e4

q('n_jumps_total', WORDS[len(EV)]); q('lift_ours', f'{lift_ours:.3f}')
q('s_cap', f'{S["cap"]}'); q('s_n_at_cap', f'{S["n_at_cap"]}'); q('s_n_from_cap', f'{S["n_from_cap"]}')
q('s_n_jumps', WORDS[len(S['ev'])]); q('s_spacing', f'{s_spacing[0]}')
q('p_mu_before', f'{P["ev"][0]["mu"][0]:.2f}')
q('s_rec_min', f'{min(e["rec"] for e in S["ev"])}'); q('s_rec_max', f'{max(e["rec"] for e in S["ev"])}')
q('s_valback_max', f'{max(e["val_back"] for e in S["ev"])}'); q('s_sel', f'{S["sel"]["epoch"]}')
q('p_low_after', loss(P['ev'][0]['low_after']))
q('n_jumps_chart', WORDS[chart_jumps['pMNIST']]); q('n_ccap_jumps', WORDS[len(Jcc)])

part2_text = f"""\\paragraph{{Jumps of the training loss.}} Table~\\ref{{tab:app-cap-events}} lists every jump of the training
loss of \\our{{}} in its runs of Table~\\ref{{tab:sequence}}, an evaluation at which the training loss exceeds 100 times
that of the evaluation ten epochs before, with the largest memory coordinate $\\mu_1=\\artanh\\sigma_1$ around it. We
count $\\mu_1$ as at the cap when it is within 0.01 of $\\mu_{{\\max}}=7$: \\our{{}} caps its double-precision copy of the
weight exactly at 7, but the logged singular values belong to the weight rounded to single precision, which puts the
logged $\\mu_1$ up to {Q['lift_ours']} above 7. At each of the {Q['n_jumps_total']} jumps, $\\mu_1$ is at the cap, but it is at the cap far more
often than the loss jumps: on sMNIST, it is at the cap at {Q['s_n_at_cap']} of the {Q['s_n_from_cap']} evaluations from epoch {Q['s_cap']} on, and
the loss jumps at {Q['s_n_jumps']} of them, {Q['s_spacing']} epochs apart. On pMNIST, $\\mu_1$ was at {Q['p_mu_before']} ten epochs before the jump, so
the logs cannot tell whether reaching the cap starts the jump or the jump carries the coordinate to the cap. On
sMNIST, the training loss is back below 10\\tneg{{6}} within {Q['s_rec_min']} to {Q['s_rec_max']} epochs and the validation accuracy back at its
level before the jump within {Q['s_valback_max']} epochs, and the reported epoch, {Q['s_sel']}, lies after two of the jumps; on pMNIST, the
training loss stays above {Q['p_low_after']} for the rest of training. Jumps are not specific to \\our{{}} or to its cap: the
fixed chart, which has no cap, jumps {Q['n_jumps_chart']} times on each of pMNIST and pFMNIST in its reported runs, all after its
largest singular value has rounded to one, and with the cap of \\our{{}} (Table~\\ref{{tab:chartcap}}), it jumps {Q['n_ccap_jumps']}
times on pMNIST, each time at the cap, and not at all on the other benchmarks of that table.
"""

# ================================================================================================ the snippet
HEAD2 = """%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Appendix results: jumps of the training loss of CorrelationAdam and its cap on the five benchmarks (Appendix
% app:res-dynamics). Written in full by figures/make_app_variants_cap.py,
% which prints every number quoted here (do not edit by hand: edit the script and rerun it).
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
"""
TABLE2 = """\\begin{table}[!htbp]
\\centering
\\caption{\\textbf{Jumps of the training loss of \\our{}} in its runs of Table~\\ref{tab:sequence}. Cap from: first
epoch with $\\mu_1$ within 0.01 of the cap $\\mu_{\\max}=7$; before/after: ten epochs before and at the jump
(validation accuracy in \\%); Recovery: epochs until the training loss is below 10\\tneg{6}.}
\\label{tab:app-cap-events}
\\colortables
\\small
\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{llrccccccc}
\\toprule
\\rowcolor{headbg} & & & \\multicolumn{2}{c}{Training loss} & \\multicolumn{2}{c}{$\\mu_1$} & \\multicolumn{2}{c}{Validation} & \\\\
\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}
\\rowcolor{headbg} Benchmark & Cap from & Jump & before & after & before & after & before & after & Recovery\\\\
\\midrule
"""
END = """\\bottomrule
\\end{tabular}
\\end{table}
"""
tex = HEAD2 + '\n' + part2_text + '\n' + TABLE2 + '\n'.join(tab2) + '\n' + END
open(OUT, 'w').write(tex)

# ================================================================================================ printout
print('settings: cap mu_max = %g; at the cap: mu_1 >= %g (tolerance %g); jump: training loss > %g x previous evaluation '
      '(ten epochs earlier); recovery: training loss < %g; step size of the variants %g; evaluations at epoch 1 and '
      'every 10 epochs to 2000 (201); last 100 epochs = last %d evaluations; before the jumps: the %d evaluations before '
      'the first jump of any variant (epoch %d), epochs %d-%d, means over epochs %d-%d; post-jump: evaluations from '
      'epoch %d (jump of the frame) to 2000 (%d); band sigma >= 1 - 2^-24; strict tests: sigma_1 >= tanh(7)(1 - 1e-9) = '
      'mu_1 >= 7 - %.4e, mu_1 >= 7 - %g; sMNIST final spectrum: 128 singular values'
      % (MU_MAX, MU_MAX - TOL, TOL, JUMP, LOW, LR_VAR, NLAST, len(F['before']), first_jump_any, F['before'][0]['epoch'],
         F['before'][-1]['epoch'], *F['pre_epochs'], jump_frame, F['n_post'], TOL_SIG, TOL_STRICT))
print(f'before the first jump of any variant (epochs {F["before"][0]["epoch"]}-{F["before"][-1]["epoch"]}, '
      f'{len(F["before"])} evaluations): the frame is below on the test set at {below} of them and above on the validation '
      f'set at {val_above} of them (transport, entrywise)')

print('\n== variants of CorrelationAdam on pMNIST (not reported in the paper; used by the checks)')
print(f'{"variant":<12}{"file":<34}{"sel":>6}{"val":>8}{"test":>8}{"ep2000":>8}{"last100":>9}{"cap from":>9}{"jumps":>6}'
      f'{"lowest after 1st jump":>24}')
for m, name, short, r in rows1:
    d = V[m]
    print(f'{short:<12}{d["file"]:<34}{d["sel"]["epoch"]:>6}{pct(d["val"]):>8}{pct(d["test"]):>8}{pct(d["fin"]):>8}'
          f'{pct(d["last_test"]):>9}{str(d["cap"]):>9}{len(d["J"]):>6}{d["low_after"]:>14.4e} = {plain(loss(d["low_after"]))}')
print('  bold (highest in column):', {c: pct(v) for c, v in cols.items()})
for m, name, short, r in rows1:
    d = V[m]
    print(f'  {short}: jumps at {d["jump_epochs"]}; recovery below {LOW:g} after each (epochs) {d["rec"]}; '
          f'ties of the best validation (epoch, test) {d["ties"]}; mean test {pct(d["pre_test"])} / val {pct(d["pre_val"])} '
          f'over epochs {d["pre_epochs"][0]}-{d["pre_epochs"][1]}; mean val over epochs {jump_frame}-2000 {pct(d["post_val"])}; '
          f'last ten evaluations epochs {d["last_epochs"][0]}-{d["last_epochs"][1]}; largest logged mu_1 {d["mu_max_log"]:.6f}; '
          f'at the cap at {d["n_at_cap_from"][0]} of {d["n_at_cap_from"][1]} evaluations from its first epoch at the cap')
print(f'  gaps to the frame (transport, entrywise), points: selected {pre_gaps[:2]}, mean over epochs '
      f'{F["pre_epochs"][0]}-{F["pre_epochs"][1]} {pre_gaps[2:]} (all between 0.1 and 1: a few tenths); epoch 2000 '
      f'{end_gaps[:2]}, last 100 {end_gaps[2:]} '
      f'-> {min(end_gaps):.2f} to {max(end_gaps):.2f}')
print(f'  chart: reported step size on pMNIST {C["lr"]:g}; mu_1 above 7 at every evaluation from epoch {c_above} on; '
      f'jumps {C["jump_epochs"]}; test at epoch 2000 {pct(C["fin"])}')
print(f'  frame after its jump (epochs {jump_frame}-2000): training loss between {F["low_after"]:.4e} and '
      f'{max(x["train"] for x in post_frame):.4e}; validation mean {pct(F["post_val"])}, max {pct(max(after_val))}; before '
      f'(epoch {LF[jF - 1]["epoch"]}) {pct(LF[jF - 1]["val_acc"])}; last evaluation within {TOL} of the cap: epoch '
      f'{last_cap_frame}; mu_1 at epoch 2000 {mu(LF[-1]["smax"]):.6f}')

print('\n== Table tab:app-cap-events (CorrelationAdam, reported runs)')
for g, t, label in BENCH:
    d = B[label]
    print(f'{label}: file {d["run"]["file"]}; step size {d["run"]["args"]["lr"]:g}; cap first reached at epoch {d["cap"]}; '
          f'largest mu_1 over the run {d["mu_max"]:.6f}; selected epoch {d["sel"]["epoch"]}; jumps {[e["epoch"] for e in d["ev"]]}')
    if d['cap'] is not None:
        print(f'    from epoch {d["cap"]} on: at the cap at {d["n_at_cap"]} of {d["n_from_cap"]} evaluations; mu_1 between '
              f'{d["mu_min_from_cap"]:.6f} and {d["mu_max"]:.6f}; last evaluation at the cap: epoch {d["last_at_cap"]}; '
              f'mu_1 at epoch 2000 {mu(d["log"][-1]["smax"]):.6f}')
    for e in d['ev']:
        print(f'    jump at {e["epoch"]} (previous evaluation {e["prev_epoch"]}): training loss {e["loss"][0]:.4e} -> '
              f'{e["loss"][1]:.4e} ({plain(loss(e["loss"][0]))} -> {plain(loss(e["loss"][1]))}); mu_1 {e["mu"][0]:.6f} -> '
              f'{e["mu"][1]:.6f}; validation {pct(e["val"][0])} -> {pct(e["val"][1])}; at cap {e["cap"][0]} / {e["cap"][1]}; '
              f'recovery below {LOW:g}: {e["rec"]} epochs (lowest training loss from the jump on {e["low_after"]:.4e}); '
              f'validation back at its level before after {e["val_back"]} epochs')
print(f'sMNIST: spacing of the jumps {s_spacing} epochs; mu_1 from epoch {S["cap"]} until the first value above 7 '
      f'(epoch {s_first_above}): {min(s_between):.6f} to {max(s_between):.6f} ({len(s_between)} evaluations); final '
      f'spectrum: {n_final_near} of {len(sv_final)} coordinates >= {MU_MAX - TOL:g} ({final_near_min:.6f} to {sv_final[0]:.6f}), '
      f'{n_final_above} above 7')
print(f'further UCR series (CorrelationAdam): jumps {{name: epochs}} '
      f'{ {t: [extra[t]["log"][i]["epoch"] for i in v] for t, v in extra_jumps.items()} }; FordA ({extra["FordA"]["file"]}) '
      f'at epoch {fa[1]["epoch"]}: training loss {fa[0]["train"]:.4e} -> {fa[1]["train"]:.4e}; mu_1 {mu(fa[0]["smax"]):.6f} -> '
      f'{mu(fa[1]["smax"]):.6f}; (HandOutlines has no finished run)')
print(f'chart, reported runs: step sizes {chart_lr}; jumps {chart_jumps}; largest singular value in the band '
      f'(sigma >= 1 - 2^-24) at every evaluation from epoch {band_from} on; every jump of these runs after that epoch')
print(f'chart 1e-3 on pMNIST: jumps at {[Lc3[i]["epoch"] for i in Jc3]}; largest mu_1 over the run {c3_mu_max:.4f}')
print(f'capped chart (chart_cap), finished runs: jumps per benchmark {ccap_jumps}; pMNIST 1e-2 jumps at '
      f'{[Lcc[i]["epoch"] for i in Jcc]} with mu_1 before/after '
      f'{[(round(mu(Lcc[i - 1]["smax"]), 4), round(mu(Lcc[i]["smax"]), 4)) for i in Jcc]}')
print(f'pMNIST, finished runs with jumps {{run: epochs}}: { {k: v for k, v in pm_jumps.items() if v} }; evaluations at which '
      f'two or more runs jump: {shared} ({n_pairs} pairs of runs); three or more: {triples}; parallel transport at the '
      f'cap at epochs 1090 and 1100; chart 1e-3 largest mu_1 {c3_mu_max:.4f}')
print(f'entrywise variant: (smax, s10, smed) identical at all {len(frozen)} evaluations from epoch {E["jump_epochs"][1]} '
      f'on: mu {mu(frozen[0][0]):.6f}, {mu(frozen[0][1]):.6f}, {mu(frozen[0][2]):.6f}; later jumps {late_elem}')
print(f'rounding: largest logged mu_1 - 7: CorrelationAdam (five benchmarks) {lift_ours:.6f}; transport variants {lift_var:.6f}')
print(f'tolerance range keeping every cap entry of both tables (first epochs, chart entry, at-cap marks): '
      f'[{lo_all:.6f}, {hi_all:.6f}) -> {q_lo_all:.4f} to {q_hi_all:.4f}; keeping the first epochs only: '
      f'[{lo_fc:.6f}, {hi_fc:.6f}) -> down to {q_lo_fc:.4f}')
for lab_t, tol in [('0.01', TOL), ('0.005', 0.005), ('0.002', 0.002), ('0.001', 0.001),
                   ('sigma_1 >= tanh(7)(1-1e-9)', TOL_SIG), ('1e-6', TOL_STRICT)]:
    fc = {name: first_cap(L, tol) for name, L in [('sMNIST', SL), ('pMNIST', PL), ('pMNIST transport', LT),
                                                     ('pMNIST entrywise', LE)]}
    print(f'  tolerance {lab_t} (mu_1 >= {MU_MAX - tol:.6f}): first epochs {fc}')

print('\n== every number of the text (name: TeX)')
for k, v in Q.items():
    print(f'  {k}: {v}' + (f'   [{plain(v)}]' if '\\tneg' in v else ''))
print('\nwrote', os.path.relpath(OUT, ROOT))
