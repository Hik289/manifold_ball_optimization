"""Appendix: unconstrained Adam, and the variation between runs with identical settings.

(1) Unconstrained Adam (step size 1e-3). On pMNIST and pFMNIST, where its 2000-epoch runs finished: the largest (smax),
    tenth largest (s10) and median (smed) singular value of the recurrent weight at the first evaluation (epoch 1) and
    over training, and the number of evaluations at which they exceed one. On sMNIST, sCIFAR and UWave: the evidence
    that the run stopped with non-finite weights before its first JSON dump at epoch 100 (no JSON, no progress line,
    the log ends in the SVD error on non-finite values).
(2) Runs with identical settings. The configurations (method, step size) on pMNIST that were run both in the
    step-size pilot (results/stepsize_pilot: 200-epoch budget, evaluated every 5 epochs) and for 2000 epochs
    (results/seq: evaluated every 10 epochs). The stored settings are compared field by field; the two runs of a
    configuration are compared at the evaluations they share, epochs 10, 20, ... up to the last epoch the pilot run
    reached: best validation accuracy over these evaluations (earliest epoch on ties, as in the training code), test
    accuracy at that epoch, validation accuracy at epochs 50 and 100, and all shared evaluations pooled. Compared with
    the margins of Table 2 (selection rule of make_results_tex.py), with the step-size leads of the pilot, and with the
    pair of effectively identical runs on UWave (fixed chart with and without the cap, which does not act there).

Writes the table rows to figures/out/tables/appx_replicates_rows.tex (in the paper they sit inline in the table: an
\\input at the start of a table row breaks \\rowcolor) and prints every number used in the text and caption.
Accuracies are handled as integer counts of correct examples, so differences are exact. Test accuracy plays no role in
any selection."""
import glob, json, math, os, re, statistics
from paths import ROOT, RESULTS, TABLES

RAW = RESULTS
OUT = os.path.join(TABLES, 'appx_replicates_rows.tex')
TRAIN_CODE = os.path.join(ROOT, 'experiments', 'run_smnist.py')
AT = (50, 100)                    # the epochs at which the pilot compared step sizes (Appendix app:exp-sequence)
NAMES = {'adam': 'Unconstrained Adam', 'proj': 'Projected Adam', 'sn': 'Spectral normalization',
         'chart': 'Fixed exponential chart', 'ours_noT': '\\our{}'}
ORDER = ['proj', 'sn', 'chart', 'ours_noT']
BENCH = [('seq', 'smnist', 'sMNIST'), ('seq', 'psmnist', 'pMNIST'), ('seq', 'psfmnist', 'pFMNIST'),
         ('seq', 'scifar', 'sCIFAR'), ('ucr', 'UWaveGestureLibraryAll', 'UWave')]


def out(s=''):
    print(s)


def load(path):
    return json.load(open(path))


def lr_tex(lr):
    """Step size in text figures: 10\\tneg{3}, 3$\\cdot$10\\tneg{3}."""
    e = int(math.floor(math.log10(lr) + 1e-9)); c = lr / 10 ** e
    p = f'10\\tneg{{{-e}}}'
    return p if abs(c - 1) < 1e-9 else f'{c:g}$\\cdot${p}'


def lr_txt(lr):
    return f'{lr:.0e}'.replace('e-0', 'e-')


def eval_size(accs, top=20000):
    """Smallest n for which every accuracy is a multiple of 1/n: the number of evaluated examples."""
    for n in range(1, top + 1):
        if all(abs(a * n - round(a * n)) < 1e-6 for a in accs): return n
    return None


def pts(count, n):
    """Accuracy difference in percentage points from a difference of counts of correct examples."""
    return 100 * count / n


def check_best(r, name):
    """The stored best is the first evaluation with the highest validation accuracy (strict > in the training code)."""
    L = r['log']; top = max(x['val_acc'] for x in L); first = min(x['epoch'] for x in L if x['val_acc'] == top)
    assert r['best']['val'] == top and r['best']['epoch'] == first, name


# =====================================================================================================================
out('=' * 110); out('(1) UNCONSTRAINED ADAM'); out('=' * 110)
for t, label in [('psmnist', 'pMNIST'), ('psfmnist', 'pFMNIST')]:
    fs = sorted(glob.glob(os.path.join(RAW, 'seq', f'{t}_adam_[0-9]*.json')))
    assert [os.path.basename(f) for f in fs] == [f'{t}_adam_1e-3.json'], fs
    r = load(fs[0]); L = r['log']; check_best(r, fs[0])
    assert r.get('done') and len(L) == 201 and L[0]['epoch'] == 1 and L[-1]['epoch'] == 2000
    assert all(math.isfinite(x['train']) and math.isfinite(x['smax']) for x in L)
    sm = [x['smax'] for x in L]; s10 = [x['s10'] for x in L]; smed = [x['smed'] for x in L]
    i = max(range(len(sm)), key=lambda k: sm[k])
    out(f'{label}: finished 2000-epoch run, step size {lr_txt(r["args"]["lr"])}, {len(L)} evaluations (epoch 1 and '
        f'every {r["args"]["eval_every"]} epochs to 2000)')
    out(f'   largest singular value smax at the first evaluation (epoch {L[0]["epoch"]}): {sm[0]:.4f} -> {sm[0]:.2f}')
    out(f'   smax maximum over training: {sm[i]:.4f} -> {sm[i]:.2f} at epoch {L[i]["epoch"]}; minimum {min(sm):.2f}; '
        f'at epoch 2000: {sm[-1]:.2f}')
    out(f'   evaluations with smax > 1: {sum(s > 1 for s in sm)} of {len(L)}; with s10 > 1: {sum(s > 1 for s in s10)} '
        f'of {len(L)} (s10 from {min(s10):.2f} to {max(s10):.2f}); with smed > 1: {sum(s > 1 for s in smed)} of '
        f'{len(L)} (smed at most {max(smed):.2f})')
    sel = next(x for x in L if x['epoch'] == r['best']['epoch']); sv = r['best'].get('svals')
    out(f'   epoch reported in Table 2 (best validation): {r["best"]["epoch"]}, validation '
        f'{100 * r["best"]["val"]:.2f}, test {100 * r["best"]["test_acc"]:.2f}; there smax {sel["smax"]:.2f}, '
        f's10 {sel["s10"]:.2f}, smed {sel["smed"]:.2f}' +
        (f'; singular values above one: {sum(s > 1 for s in sv)} of {len(sv)}' if sv
         else ' (the full spectrum is not stored for this run)'))
out()
logline = {}                      # benchmark -> (script, line number of the failing statement in the logged traceback)
for g, t, label in BENCH + [('ucr', 'FordA', 'FordA'), ('ucr', 'StarLightCurves', 'StarLightCurves'),
                            ('ucr', 'MixedShapesRegularTrain', 'MixedShapesRegularTrain'),
                            ('ucr', 'HandOutlines', 'HandOutlines')]:
    if label in ('pMNIST', 'pFMNIST'): continue
    js = sorted(glob.glob(os.path.join(RAW, g, f'{t}_adam_*.json')))
    log = os.path.join(RAW, g, f'{t}_adam_1e-3.log')
    txt = open(log).read() if os.path.exists(log) else ''
    prog = re.findall(r'^ep (\d+) ', txt, flags=re.M)
    ev = sorted({load(f)['args']['eval_every'] for f in glob.glob(os.path.join(RAW, g, f'{t}_*.json'))})
    tb = re.findall(r'File "([^"]+)", line (\d+), in <module>\n\s*(.*)\n', txt)
    lines = [x for x in txt.strip().split('\n') if x.strip()]
    nonfinite = bool(lines) and 'non-finite values' in lines[-1]
    out(f'{label}: unconstrained Adam JSON files: {len(js)}; log {"found" if txt else "MISSING"}; progress lines (one '
        f'per JSON dump): {len(prog)}{" (epochs " + ", ".join(prog) + ")" if prog else ""}; last line of the log is the '
        f'SVD error on non-finite values: {nonfinite}; eval_every of all runs of this task: {ev} -> first JSON dump '
        f'at epoch {10 * ev[0] if len(ev) == 1 else ev}')
    if tb:
        logline[label] = (os.path.basename(tb[-1][0]), int(tb[-1][1]))
        out(f'   failing statement ({os.path.basename(tb[-1][0])}, line {tb[-1][1]}, inside the evaluation block): '
            f'{tb[-1][2].strip()}')
    if label in ('sMNIST', 'sCIFAR', 'UWave'):
        assert not js and nonfinite and not prog and ev == [10] and 'svdvals' in tb[-1][2], label
        out(f'   => the run stopped at an evaluation, when the SVD of the recurrent weight met non-finite entries, '
            f'before the first dump at epoch {10 * ev[0]}: its weights became non-finite within {10 * ev[0]} epochs')
rel = {s: next(i + 1 for i, l in enumerate(open(os.path.join(os.path.dirname(TRAIN_CODE), s))) if 'svdvals' in l)
       for s in ('run_smnist.py', 'run_ucr.py')}
older = {lab: (s, ln, rel[s] - ln) for lab, (s, ln) in logline.items() if ln != rel[s]}
out(f'(the failing statement is at line {rel["run_smnist.py"]} of experiments/run_smnist.py and line '
    f'{rel["run_ucr.py"]} of experiments/run_ucr.py, inside the evaluation block; logs whose traceback gives another '
    f'line come from earlier versions of the scripts, in which it sat higher: ' +
    ', '.join(f'{lab} (line {ln} of {s}, {d} lines higher)' for lab, (s, ln, d) in older.items()) + ')')

# =====================================================================================================================
out(); out('=' * 110)
out('(2) RUNS WITH IDENTICAL SETTINGS: step-size pilot (results/stepsize_pilot) vs 2000-epoch runs (results/seq) on '
    'pMNIST')
out('=' * 110)
pilot, full = {}, {}
for f in sorted(glob.glob(os.path.join(RAW, 'stepsize_pilot', '*.json'))):
    r = load(f); assert r['args']['task'] == 'psmnist'; check_best(r, f)
    pilot[(r['args']['method'], r['args']['lr'])] = r
for f in sorted(glob.glob(os.path.join(RAW, 'seq', 'psmnist_*_[0-9]*.json'))):
    r = load(f); check_best(r, f)
    if r.get('done'): full[(r['args']['method'], r['args']['lr'])] = r
common = sorted(set(pilot) & set(full), key=lambda k: (ORDER.index(k[0]), k[1]))
out(f'pilot runs: {len(pilot)}; finished 2000-epoch runs on pMNIST: {len(full)}; configurations in both: {len(common)}')
out('   in both: ' + ', '.join(f'{m} {lr_txt(lr)}' for m, lr in common))
out('   pilot only: ' + ', '.join(f'{m} {lr_txt(lr)}' for m, lr in sorted(set(pilot) - set(full))))
out('   2000-epoch only: ' + ', '.join(f'{m} {lr_txt(lr)}' for m, lr in sorted(set(full) - set(pilot))))

out('\nstored settings (args) of each pair, field by field:')
differ = set()
for k in common:
    a, b = pilot[k]['args'], full[k]['args']
    assert set(a) == set(b)
    d = sorted(x for x in a if a[x] != b[x]); differ |= set(d)
    out(f'   {k[0]:9s} {lr_txt(k[1]):5s} differ: ' + '; '.join(f'{x} = {a[x]} (pilot) vs {b[x]} (2000 epochs)' for x in d))
assert differ == {'epochs', 'eval_every', 'out'}, differ
same = [x for x in pilot[common[0]]['args'] if x not in differ]
out('   fields that differ in some pair: ' + ', '.join(sorted(differ)) + ' (epochs 200 vs 2000, evaluation every 5 vs '
    '10 epochs, output file)')
out('   fields identical within every pair: ' + ', '.join(sorted(same)))
for x in ['ntrain', 'nval', 'root', 'hidden', 'batch', 'init_scale', 'cap', 'lr_other', 'wd', 'device', 'threads']:
    vals = {r['args'][x] for k in common for r in (pilot[k], full[k])}
    assert len(vals) == 1, x
    out(f'      {x} = {vals.pop()} in all {2 * len(common)} runs')
nv = eval_size([x['val_acc'] for k in common for r in (pilot[k], full[k]) for x in r['log']])
nt = eval_size([x['test_acc'] for k in common for r in (pilot[k], full[k]) for x in r['log']])
assert (nv, nt) == (2000, 10000), (nv, nt)
NV, NT = nv, nt
out(f'   validation accuracies are multiples of 1/{nv} and test accuracies multiples of 1/{nt} in all these runs: '
    f'both runs of a pair are evaluated on {nv} validation images (one image = {100 / nv:.2f} points) and on the '
    f'{nt} test images')
svals_stored = [f'{k[0]} {lr_txt(k[1])} ({w})' for k in common for w, r in (('pilot', pilot[k]), ('2000 epochs', full[k]))
                if 'svals' in r['best']]
out('   runs whose JSON also stores the singular values at the best epoch (a later version of the training script, '
    'with the same settings): ' + (', '.join(svals_stored) or 'none'))

code = open(TRAIN_CODE).read()
out('\ntraining script experiments/run_smnist.py:')
for line in code.split('\n'):
    if 'Generator().manual_seed(' in line: out(f'   fixed seed: {line.strip()[:120]}')
out('   seed 1234: permutation of the pixels and the split into 10000 training and 2000 validation images; seed 7: '
    'W_0 and B; seed 99: the order of the mini-batches')
n_global = len(re.findall(r'torch\.(manual_seed|seed)\(', code))
out(f'   calls that seed the global generator (torch.manual_seed / torch.seed): {n_global} -> the default '
    f'initialization of the two nn.Linear layers of the MLP draws unseeded random numbers; nn.LayerNorm starts at '
    f'weight 1 and bias 0 (no random numbers)')
assert n_global == 0
uses = [l.strip() for l in code.split('\n') if 'args.epochs' in l]
out(f'   lines that use args.epochs: {len(uses)}: ' + ' | '.join(u[:70] for u in uses))
out(f'   learning-rate schedulers: {len(re.findall("lr_scheduler", code))}; dropout or batch normalization layers: '
    f'{len(re.findall("Dropout|BatchNorm", code))} -> evaluations change no state and draw no random numbers, and '
    f'neither the number of epochs nor the evaluation interval changes training before the last epoch of the pilot')

# ---- comparison at the shared evaluations
res, pooled_v, pooled_t = {}, [], []
for k in common:
    P, F = pilot[k], full[k]
    H = P['log'][-1]['epoch']; E = list(range(10, H + 1, 10))
    pe = {x['epoch']: x for x in P['log']}; fe = {x['epoch']: x for x in F['log']}
    assert all(e in pe and e in fe for e in E)
    cv = lambda x: round(x['val_acc'] * NV); ct = lambda x: round(x['test_acc'] * NT)

    def best(ev):       # first epoch with the highest validation accuracy among E (strict >, as the training code)
        b = None
        for e in E:
            if b is None or cv(ev[e]) > cv(ev[b]): b = e
        return b
    bp, bf = best(pe), best(fe)
    dv = [abs(cv(pe[e]) - cv(fe[e])) for e in E]; dt = [abs(ct(pe[e]) - ct(fe[e])) for e in E]
    pooled_v += dv; pooled_t += dt
    res[k] = dict(H=H, n=len(E), bp=bp, bf=bf,
                  vp=pts(cv(pe[bp]), NV), vf=pts(cv(fe[bf]), NV), tp=pts(ct(pe[bp]), NT), tf=pts(ct(fe[bf]), NT),
                  dval=pts(abs(cv(pe[bp]) - cv(fe[bf])), NV), dtest=pts(abs(ct(pe[bp]) - ct(fe[bf])), NT),
                  at={e: (pts(cv(pe[e]), NV), pts(cv(fe[e]), NV), pts(abs(cv(pe[e]) - cv(fe[e])), NV)) if e <= H else None
                      for e in AT},
                  maxv=pts(max(dv), NV), maxt=pts(max(dt), NT),
                  ep1=(pts(abs(cv(pe[1]) - cv(fe[1])), NV), pts(abs(ct(pe[1]) - ct(fe[1])), NT)),
                  own=(100 * P['best']['val'], P['best']['epoch']), tab2=(F['best']['epoch'], 100 * F['best']['test_acc']))
out(f'\ncomparison at the shared evaluations, epochs 10, 20, ..., H (H = last epoch of the pilot run); best validation '
    f'= highest validation accuracy at these evaluations (first epoch on ties); test at that epoch; |d| = absolute '
    f'difference in points')
out(f'{"method":<9}{"lr":>6}{"H":>5}{"n":>4} | {"best val: pilot (ep)":>20}{"full (ep)":>15}{"|d|":>6} | '
    f'{"test: pilot":>11}{"full":>7}{"|d|":>6} | {"val@50: p/f":>14}{"|d|":>6} | {"val@100: p/f":>14}{"|d|":>6}')
for k in common:
    x = res[k]
    s = (f'{k[0]:<9}{lr_txt(k[1]):>6}{x["H"]:>5}{x["n"]:>4} | {x["vp"]:>14.2f} ({x["bp"]:>3}){x["vf"]:>9.2f} ({x["bf"]:>3})'
         f'{x["dval"]:>6.2f} | {x["tp"]:>11.2f}{x["tf"]:>7.2f}{x["dtest"]:>6.2f} |')
    for e in AT:
        s += (f' {x["at"][e][0]:>6.2f}/{x["at"][e][1]:>6.2f}{x["at"][e][2]:>6.2f} |' if x['at'][e] else f' {"--":>13}{"--":>6} |')
    out(s)
out('the shared evaluations number ' + ' + '.join(str(res[k]['n']) for k in common) +
    f' = {sum(res[k]["n"] for k in common)}; horizons H: ' + ', '.join(f'{k[0]} {lr_txt(k[1])} {res[k]["H"]}' for k in common))
out('(for reference, not used: the pilot\'s own best over all its evaluations, every 5 epochs, as in Table '
    'tab:app-pilot: ' + ', '.join(f'{k[0]} {lr_txt(k[1])} {res[k]["own"][0]:.2f} at epoch {res[k]["own"][1]}' for k in common) + ')')
out('(also shared, but left out of the comparison, which uses the multiples of 10: the evaluation at epoch 1, where '
    'the |d| of validation/test accuracy are ' +
    ', '.join(f'{k[0]} {lr_txt(k[1])} {res[k]["ep1"][0]:.2f}/{res[k]["ep1"][1]:.2f}' for k in common) +
    f'; largest {max(res[k]["ep1"][0] for k in common):.2f} (validation) and {max(res[k]["ep1"][1] for k in common):.2f} '
    f'(test))')

out('\nsummary over the six configurations:')
dval = sorted((res[k]['dval'], k) for k in common); dtest = sorted((res[k]['dtest'], k) for k in common)
out('   |d| of best validation accuracy: ' + ', '.join(f'{v:.2f} ({k[0]} {lr_txt(k[1])})' for v, k in dval))
out('   |d| of test accuracy at the best validation epoch: ' + ', '.join(f'{v:.2f} ({k[0]} {lr_txt(k[1])})' for v, k in dtest))
worst = dval[-1][1]
assert worst == dtest[-1][1] == ('chart', 0.01)
rest = [k for k in common if k != worst]
out(f'   largest |d| of both: {worst[0]} {lr_txt(worst[1])} (horizon {res[worst]["H"]} epochs): {dval[-1][0]:.2f} '
    f'(validation) and {dtest[-1][0]:.2f} (test)')
out(f'   the other {len(rest)} configurations: best validation |d| from {min(res[k]["dval"] for k in rest):.2f} to '
    f'{max(res[k]["dval"] for k in rest):.2f}, test |d| from {min(res[k]["dtest"] for k in rest):.2f} to '
    f'{max(res[k]["dtest"] for k in rest):.2f}')
out(f'   median over all six: best validation |d| {statistics.median(v for v, _ in dval):.2f}; test |d| '
    f'{statistics.median(v for v, _ in dtest):.3f} (between {dtest[2][0]:.2f} and {dtest[3][0]:.2f})')
gap = {k: abs(res[k]['bp'] - res[k]['bf']) for k in common}
out('   epochs of the best validation accuracy, pilot / 2000-epoch run: ' +
    ', '.join(f'{k[0]} {lr_txt(k[1])} {res[k]["bp"]}/{res[k]["bf"]}' for k in common) +
    f'; same epoch in {sum(g == 0 for g in gap.values())} of {len(common)}')
for e in AT:
    ds = [(res[k]['at'][e][2], k) for k in common if res[k]['at'][e]]
    out(f'   |d| of validation accuracy at epoch {e}: {len(ds)} configurations reach it in the pilot; values ' +
        ', '.join(f'{v:.2f} ({k[0]} {lr_txt(k[1])})' for v, k in sorted(ds)) + f'; largest {max(ds)[0]:.2f}')
PV = [pts(v, NV) for v in pooled_v]; PT = [pts(v, NT) for v in pooled_t]
n_sh = len(PV)
out(f'   all {n_sh} shared evaluations from epoch 10 on, pooled: validation |d| median {statistics.median(PV):.2f}, '
    f'largest {max(PV):.2f}; test |d| median {statistics.median(PT):.2f}, largest {max(PT):.2f}')
kv = max(common, key=lambda k: res[k]['maxv']); kt = max(common, key=lambda k: res[k]['maxt'])
out(f'   largest validation |d| in {kv[0]} {lr_txt(kv[1])}; largest test |d| in {kt[0]} {lr_txt(kt[1])}')
for k in common:
    out(f'      {k[0]:9s} {lr_txt(k[1]):5s} ({res[k]["n"]:>2} evaluations): largest validation |d| {res[k]["maxv"]:.2f}, '
        f'largest test |d| {res[k]["maxt"]:.2f}')

# ---- margins of Table 2 (rule of make_results_tex.py: per method the finished run with the highest best validation
# accuracy, test accuracy at its best validation epoch rounded to two decimals; margin = CorrelationAdam - best baseline)
out('\nmargins of Table 2 (CorrelationAdam minus the best baseline, test accuracy in points):')
margins, tab2 = {}, {}
for g, t, label in BENCH:
    acc = {}
    for m in NAMES:
        rs = [load(f) for f in glob.glob(os.path.join(RAW, g, f'{t}_{m}_[0-9]*.json'))]
        rs = [r for r in rs if r.get('done') and 'test_acc' in r['best']]
        if rs:
            b = max(rs, key=lambda r: r['best']['val'])
            acc[m] = round(100 * b['best']['test_acc'], 2); tab2[(label, m)] = (b['args']['lr'], b['best']['epoch'])
    bm = max((m for m in acc if m != 'ours_noT'), key=lambda m: acc[m])
    margins[label] = round(acc['ours_noT'] - acc[bm], 2)
    out(f'   {label:8s} {acc["ours_noT"]:.2f} - {acc[bm]:.2f} ({bm} {lr_txt(tab2[(label, bm)][0])}, epoch '
        f'{tab2[(label, bm)][1]}) = {margins[label]:.2f}')
pm = margins['pMNIST']
out(f'pMNIST margin {pm:.2f} between ours_noT 1e-2 (epoch {tab2[("pMNIST", "ours_noT")][1]}) and chart '
    f'{lr_txt(tab2[("pMNIST", "chart")][0])} (epoch {tab2[("pMNIST", "chart")][1]}); both configurations have '
    f'replicates here: test |d| {res[("ours_noT", 0.01)]["dtest"]:.2f} (ours_noT 1e-2, horizon '
    f'{res[("ours_noT", 0.01)]["H"]}) and {res[("chart", 0.01)]["dtest"]:.2f} (chart 1e-2, horizon {res[("chart", 0.01)]["H"]})')
below = [k for k in common if res[k]['dtest'] < pm]
out(f'   the margin {pm:.2f} is larger than the test |d| at the best validation epoch in {len(below)} of {len(common)} '
    f'configurations and smaller in {len(common) - len(below)} (' +
    ', '.join(f'{k[0]} {lr_txt(k[1])}' for k in common if k not in below) + ')')
out(f'   larger than the best-validation |d| in {sum(res[k]["dval"] < pm for k in common)} of {len(common)}')
out(f'   shared evaluations at which the test accuracies of the two runs differ by more than {pm:.2f}: '
    f'{sum(v > pm for v in PT)} of {n_sh}; validation accuracies: {sum(v > pm for v in PV)} of {n_sh}')
others = {b: v for b, v in margins.items() if b != 'pMNIST'}
out('other margins: ' + ', '.join(f'{b} {v:.2f}' for b, v in others.items()) + f'; from {min(others.values()):.2f} to '
    f'{max(others.values()):.2f}')
out(f'   smallest other margin ({min(others, key=others.get)}, {min(others.values()):.2f}) minus the largest test |d| at '
    f'any shared evaluation ({max(PT):.2f}): {min(others.values()) - max(PT):.2f}; minus the largest validation |d| '
    f'({max(PV):.2f}): {min(others.values()) - max(PV):.2f}; every other margin exceeds every |d|: '
    f'{min(others.values()) > max(max(PT), max(PV))}')

# ---- step-size leads of the pilot (validation accuracy at epochs 50 and 100) against the replicate difference of the
# leading configuration at the same epoch
out('\nstep-size leads in the pilot (validation accuracy at epochs 50 and 100, Table tab:app-pilot), against the '
    'replicate |d| of the leading configuration at that epoch:')
pv = {k: {x['epoch']: round(x['val_acc'] * NV) for x in r['log']} for k, r in pilot.items()}
euclid = []
for m, lead, other in [('ours_noT', 0.01, 0.003), ('proj', 0.001, 0.003), ('sn', 0.001, 0.003),
                       ('chart', 0.003, 0.001), ('chart', 0.003, 0.01)]:
    for e in AT:
        if e in pv[(m, lead)] and e in pv[(m, other)]:
            d = pts(pv[(m, lead)][e] - pv[(m, other)][e], NV)
            if m in ('proj', 'sn'): euclid.append(d)
            rep = res[(m, lead)]['at'][e] if (m, lead) in res else None
            out(f'   {m:9s} {lr_txt(lead)} vs {lr_txt(other)} at epoch {e:>3}: {pts(pv[(m, lead)][e], NV):.2f} vs '
                f'{pts(pv[(m, other)][e], NV):.2f}, lead {d:+.2f}' +
                (f'; the two runs with {lr_txt(lead)} differ there by {rep[2]:.2f}' if rep else
                 '; no replicate of the leading configuration at this epoch'))
out(f'   leads of 1e-3 over 3e-3 for proj and sn: {min(euclid):.2f} to {max(euclid):.2f} points, against at most '
    f'{max(PV):.2f} between the runs of a pair at any shared evaluation (validation; test at most {max(PT):.2f}); '
    f'smallest lead / largest |d| = {min(euclid) / max(PV):.2f}, more than twice: {min(euclid) > 2 * max(PV)}')

# ---- UWave: fixed chart at 1e-3 without and with the cap mu_max = 7, which does not act there
out('\nUWave, fixed chart at 1e-3 without and with the cap (Table tab:chartcap):')
A = load(os.path.join(RAW, 'ucr', 'UWaveGestureLibraryAll_chart_1e-3.json'))
C = load(os.path.join(RAW, 'ucr', 'UWaveGestureLibraryAll_chart_cap_1e-3.json'))
assert A.get('done') and C.get('done'); check_best(A, 'chart'); check_best(C, 'chart_cap')
out('   fields of the stored settings that differ: ' +
    ', '.join(sorted(x for x in set(A['args']) | set(C['args']) if A['args'].get(x) != C['args'].get(x))))
mu = [max(math.atanh(x['smax']) for x in r['log']) for r in (A, C)]
out(f'   largest memory coordinate artanh(smax) at any evaluation: {mu[0]:.2f} (uncapped), {mu[1]:.2f} (capped), '
    f'below the cap 7, so the cap never acts')
uv, ut = eval_size([x['val_acc'] for r in (A, C) for x in r['log']]), eval_size([x['test_acc'] for r in (A, C) for x in r['log']])
out(f'   validation accuracies are multiples of 1/{uv} (one series = {100 / uv:.2f} points), test accuracies of 1/{ut}')
ta, tc = 100 * A['best']['test_acc'], 100 * C['best']['test_acc']
out(f'   test accuracy at the best validation epochs ({A["best"]["epoch"]} and {C["best"]["epoch"]}): {ta:.2f} and '
    f'{tc:.2f}, |d| {abs(ta - tc):.2f}; at epoch 2000: {100 * A["log"][-1]["test_acc"]:.2f} and '
    f'{100 * C["log"][-1]["test_acc"]:.2f}, |d| {abs(100 * (A["log"][-1]["test_acc"] - C["log"][-1]["test_acc"])):.2f}')
ae = {x['epoch']: x for x in A['log']}; ce = {x['epoch']: x for x in C['log']}
E = [e for e in sorted(ae) if e % 10 == 0 and e in ce]
dv = [abs(100 * (ae[e]['val_acc'] - ce[e]['val_acc'])) for e in E]; dt = [abs(100 * (ae[e]['test_acc'] - ce[e]['test_acc'])) for e in E]
out(f'   at the {len(E)} shared evaluations from epoch 10: validation |d| median {statistics.median(dv):.2f}, largest '
    f'{max(dv):.2f}; test |d| median {statistics.median(dt):.2f}, largest {max(dt):.2f}')
out(f'   UWave margin of Table 2: {margins["UWave"]:.2f}')

# =====================================================================================================================
# table rows: method groups alternate otherbg / zebrabg, CorrelationAdam is shaded oursbg; the method name sits on the
# last row of its group and spans upwards, so the row colors do not cover it
rows, shade = [], 0
for m in ORDER:
    ks = [k for k in common if k[0] == m]
    if not ks: continue
    if m == 'ours_noT': pre = '\\rowcolor{oursbg}'
    else: pre = '\\rowcolor{zebrabg}' if shade % 2 else '\\rowcolor{otherbg}'; shade += 1
    for i, k in enumerate(ks):
        x = res[k]
        lab = ((f'\\multirow{{-{len(ks)}}}{{*}}{{{NAMES[m]}}}' if len(ks) > 1 else NAMES[m]) if i == len(ks) - 1 else '')
        cells = [lab, lr_tex(k[1]), f'{x["H"]}', f'{x["vp"]:.2f}', f'{x["vf"]:.2f}', f'{x["dval"]:.2f}',
                 f'{x["tp"]:.2f}', f'{x["tf"]:.2f}', f'{x["dtest"]:.2f}']
        cells += [f'{x["at"][e][2]:.2f}' if x['at'][e] else '--' for e in AT]
        rows.append(f'{pre} ' + ' & '.join(cells) + '\\\\')
open(OUT, 'w').write('\n'.join(rows) + '\n')
out(f'\nwrote the table rows to {os.path.relpath(OUT, ROOT)}:')
for r in rows: out('   ' + r)
