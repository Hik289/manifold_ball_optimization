"""Appendix: the pilot experiments outside the main study, and the table of compared methods with its check marks.

(A) Pilots. Raw results in results/pilots/pilot1..pilot6 (one JSON per run), the log of every started run in
    results/pilots/logs, and the scripts in experiments/pilots (run_rnn.py: copy and adding tasks; run_seq.py: ETT
    forecasting and teacher-student system identification; run_ignn.py: implicit graph layers; run_daisy.py: DaISy
    system identification). Writes figures/out/tables/appx_pilots_extra.tex in full (table, caption and text).
(B) Methods table. Checks every mark of Table tab:exp-methods against the code (src/mbopt, experiments/run_smnist.py,
    experiments/run_ucr.py) by reading the code, by single optimizer steps of every method on a 128 x 128 weight, and
    against the largest singular values logged by the runs in results/{seq,ucr}; writes
    figures/out/tables/appx_methods_table.tex in full.
Prints every number of both snippets with its provenance, asserts every qualitative statement of the text, and ends
by printing both generated snippets. Reads results and code only; never writes under results/ or src/.
Run: python -B figures/make_app_pilots_extra.py
"""
import sys
sys.dont_write_bytecode = True          # importing src/mbopt must not write into the source folder
import glob, json, math, os, re
import numpy as np
import torch
import torch.nn.functional as F
from paths import ROOT, RESULTS, TABLES

RAW = RESULTS
PX = os.path.join(RAW, 'pilots')
PILOT_SRC = os.path.join(ROOT, 'experiments', 'pilots')
EXP = os.path.join(ROOT, 'experiments')
CODE = os.path.join(ROOT, 'src')
OUT_P = os.path.join(TABLES, 'appx_pilots_extra.tex')
OUT_M = os.path.join(TABLES, 'appx_methods_table.tex')
torch.set_num_threads(1)
F32_EPS = 2.0 ** -24                    # unit roundoff of single precision


def src(*p):
    return open(os.path.join(*p)).read()


def sci(x, d=1, exact=False):
    """Text-mode number: decimals from 0.01 on, 10\\tneg{k} for a power of ten, else a.b$\\cdot$10\\tneg{k}.
    exact=True is for settings such as step sizes: an integer mantissa is printed without decimals (5$\\cdot$10\\tneg{3})."""
    e = int(math.floor(math.log10(x) + 1e-9))           # + 1e-9: 1 - (1 - 1e-4) must give the exponent -4
    if abs(x / 10 ** e - 1) < 1e-9: return f'10\\tneg{{{-e}}}' if e < 0 else f'{x:g}'
    if x >= 0.01 and not exact: return f'{x:.{max(0, d - e)}f}'
    c = round(x / 10 ** e, d)
    if c >= 10: c, e = c / 10, e + 1
    if exact:
        assert abs(c - round(c)) < 1e-9, x               # a setting has an integer mantissa
        return f'{round(c)}$\\cdot$10\\tneg{{{-e}}}'
    return f'{c:.{d}f}$\\cdot$10\\tneg{{{-e}}}'


for _x, _s in ((1e-3, '10\\tneg{3}'), (1 - (1 - 1e-4), '10\\tneg{4}'), (1 - (1 - 1e-6), '10\\tneg{6}'),
               (1e-2, '10\\tneg{2}')):
    assert sci(_x, exact=True) == _s, (_x, sci(_x, exact=True))
assert sci(5e-3, exact=True) == '5$\\cdot$10\\tneg{3}' and sci(3e-3, exact=True) == '3$\\cdot$10\\tneg{3}'
assert sci(1.2213e-5) == '1.2$\\cdot$10\\tneg{5}' and sci(0.0544) == '0.054'


def pct(v): return f'{v:.2f}'
def mse(v): return f'{v:.4f}'


def section(t):
    print('\n' + '=' * 118 + '\n' + t + '\n' + '=' * 118)


# =====================================================================================================================
# (A) PILOTS
# =====================================================================================================================
section('(1) WHAT THE PILOT SCRIPTS RUN (experiments/pilots)')
rnn, seq, ign, dsy = (src(PILOT_SRC, f) for f in ('run_rnn.py', 'run_seq.py', 'run_ignn.py', 'run_daisy.py'))
for name, s in (('run_rnn.py', rnn), ('run_seq.py', seq), ('run_ignn.py', ign)):
    # 'ours' is CorrelationAdam with parallel transport (transport=True), 'ours_noT' the paper's method (Moebius frame,
    # transport=False); both with the scalar second moment. Every other key trains its variable with torch Adam.
    assert "transport=(m != 'ours_noT')" in s and "second='elem' if m == 'ours_elem' else 'scalar'" in s, name
    assert "opt_rec = torch.optim.Adam(rec, lr=args.lr)" in s, name
    assert 'mu_max' not in s, name                                     # the cap is the default of the optimizer
    print(f"  {name}: 'ours' -> CorrelationAdam(transport=True, second='scalar'), the parallel-transport variant; "
          f"'ours_noT' -> CorrelationAdam(transport=False), the paper's method (Moebius frame); others: torch Adam; "
          f"mu_max not passed (default of the optimizer)")
assert "radius=args.kappa" in ign                                       # graphs: the ball of radius kappa
# losses, metrics and the selection of the reported evaluation
assert "l = F.cross_entropy(out.reshape(-1, dout), y.reshape(-1))" in rnn        # copy: CE over all T + 20 outputs
assert "acc = (out[:, -10:].argmax(-1) == y[:, -10:]).float().mean()" in rnn    # copy: accuracy on the 10 recalled
assert "din, dout, per_step = 10, 9, True" in rnn                                # 9 classes: blank and 8 symbols
assert "l = F.mse_loss(out, y)" in rnn and "return l, l" in rnn                  # adding: MSE
assert "key = vl" in rnn and "if key < best['val']:" in rnn                      # lowest validation loss, earliest
assert "return F.mse_loss(out, y)" in seq and "if vm < best['val']:" in seq      # ETT: lowest validation MSE
assert "data = (data - mu) / sd" in seq                                          # ETT: standardized series
assert ("(r['val_acc'] > best['val_acc']) or (r['val_acc'] == best['val_acc'] and r['val_loss'] < best['val_loss'])"
        in ign)                                                                    # graphs: highest val acc, then loss
assert "elif m == 'ignn':" in ign and "for p in rec: proj_linf_rows(p, args.kappa)" in ign
assert "if m == 'proj':" in rnn and "project_spectral(p, args.cap)" in rnn
assert "ap.add_argument('--cap', type=float, default=1 - 1e-4)" in rnn and "ap.add_argument('--cap', type=float, default=1 - 1e-4)" in seq
assert "project_spectral(p, args.kappa * (1 - 1e-4))" in ign and "spectral_soft(self.Wr.cpu().double(), args.kappa * (1 - 1e-4))" in ign
assert "if m == 'orth': return orthogonal_exp(self.S)" in rnn
print('  copy: loss = cross-entropy over all T+20 outputs (9 classes: blank and 8 symbols); reported = accuracy on the '
      'ten recalled symbols')
print('  adding: loss = reported metric = MSE;  ETT: loss = reported metric = MSE of the standardized series')
print('  graphs: loss = cross-entropy on the labelled nodes; reported = accuracy on the test nodes')
print('  selection: copy, adding: lowest validation loss (strict <: earliest among ties); ETT: lowest validation MSE '
      '(earliest); graphs: highest validation accuracy, ties broken by the lower validation loss')
print('  projected Adam and spectral normalization in the pilots: c = 1 - 1e-4 (graphs: kappa (1 - 1e-4)); main study: '
      'c = 1 - 1e-6. IGNN: Adam, then each row projected onto the l1 ball of radius kappa (||W||_inf <= kappa)')
assert "if ep % (args.eval_every * 10) == 0 or ep == args.epochs:" in rnn
assert "if ep % (args.eval_every * 10) == 0 or ep == args.epochs:" in seq
assert "if ep % (args.eval_every * 40) == 0 or ep == args.epochs:" in ign
print('  a JSON (and a log line) is written every 10 evaluations (copy, adding, ETT, system identification) or every '
      '40 (graphs) and at the end with done=True: a run stopped before its first write leaves no result, and the last '
      'saved evaluation of an unfinished run is a lower bound on the epochs it ran')

ROWS = [  # group, pilot directory, file prefix, label in the table (a dagger is added below for earlier scripts), kind
    ('mem', 'pilot1', 'copy100', 'Copy, delay 100', 'copy'),
    ('mem', 'pilot3', 'copy100', 'Copy, delay 100', 'copy'),
    ('mem', 'pilot3', 'adding200', 'Adding, length 200', 'adding'),
    ('ett', 'pilot4', 'etth1', 'ETTh1', 'ett'),
    ('ett', 'pilot5', 'ETTh1', 'ETTh1', 'ett'),
    ('ett', 'pilot5', 'ETTh2', 'ETTh2', 'ett'),
    ('graph', 'pilot2', 'cora', 'Cora, public split', 'graph'),
    ('graph', 'pilot2', 'chains_50', 'Chains, length 50', 'graph'),
    ('graph', 'pilot6', 'cora_0.005', 'Cora, 0.5\\% labels', 'graph'),
    ('graph', 'pilot6', 'citeseer_0.005', 'CiteSeer, 0.5\\% labels', 'graph'),
    ('graph', 'pilot6', 'chains100', 'Chains, length 100', 'graph')]
LATER = dict(pilot1='pilot3', pilot4='pilot5', pilot2='pilot6')   # a pilot and the later pilot that reran its script
DAG = '\\textsuperscript{\\dag}'
COLS = [('ours_noT', 'Frame'), ('ours', 'Transport'), ('proj', 'Projected'), ('sn', 'Spectral'), ('chart', 'Chart'),
        ('adam', 'Unconstr.'), ('orth', 'Orth.'), ('ignn', 'IGNN')]
BASE = ['proj', 'sn', 'chart', 'adam', 'orth', 'ignn']
SPEC = ['proj', 'sn', 'chart']            # the baselines that bound sigma_1(W)
OURS = ['ours_noT', 'ours']
HIGHER = dict(copy=True, adding=False, ett=False, graph=True)
NAME = dict(ours_noT='CorrelationAdam (frame)', ours='transport variant', proj='projected Adam',
            sn='spectral normalization', chart='fixed chart', adam='unconstrained Adam', orth='orthogonal RNN',
            ignn='IGNN projection')


def select(log, kind, upto=None):
    """The selection rule of the pilot script (optionally restricted to epochs <= upto)."""
    best = None
    for r in log:
        if upto is not None and r['epoch'] > upto: continue
        assert not r.get('diverged')
        if best is None: best = r
        elif kind in ('copy', 'adding'):
            if r['val_loss'] < best['val_loss']: best = r
        elif kind == 'ett':
            if r['val_mse'] < best['val_mse']: best = r
        elif r['val_acc'] > best['val_acc'] or (r['val_acc'] == best['val_acc'] and r['val_loss'] < best['val_loss']):
            best = r
    return best


def value(r, kind):
    return dict(copy=lambda: 100 * r['test_metric'], adding=lambda: r['test_loss'], ett=lambda: r['test_mse'],
                graph=lambda: 100 * r['test_acc'])[kind]()


def vloss(r, kind):   # the validation quantity of the selection
    return dict(copy=lambda: r['val_loss'], adding=lambda: r['val_loss'], ett=lambda: r['val_mse'],
                graph=lambda: 100 * r['val_acc'])[kind]()


def fmt(v, kind):
    return pct(v) if kind in ('copy', 'graph') else mse(v)


def better(a, b, kind):
    return a > b if HIGHER[kind] else a < b


def best_of(vals, kind):
    """Key of the best value of a dict, by the direction of the metric."""
    return (max if HIGHER[kind] else min)(vals, key=lambda m: vals[m])


section('(2) EVERY RUN: selected evaluation (rule of its script), test value, last saved epoch / planned, done')
DATA = []
for grp, pdir, pre, label, kind in ROWS:
    logs = {os.path.basename(f)[len(pre) + 1:-4]: open(f).read()
            for f in sorted(glob.glob(os.path.join(PX, 'logs', pdir, pre + '_*.log')))}
    runs = {}
    for f in sorted(glob.glob(os.path.join(PX, pdir, pre + '_*.json'))):
        m = os.path.basename(f)[len(pre) + 1:-5]
        r = json.load(open(f)); a = r['args']; log = r['log']
        assert a['method'] == m and m in dict(COLS), (f, m)
        b = select(log, kind)
        assert b['epoch'] == r['best']['epoch'], f                        # the stored best is the script's selection
        key = dict(copy='test_metric', adding='test_loss', ett='test_mse', graph='test_acc')[kind]
        assert abs(b[key] - r['best'][key]) < 1e-12, f
        runs[m] = dict(args=a, log=log, done=bool(r.get('done')), last=log[-1]['epoch'], planned=a['epochs'], sel=b,
                       val=value(b, kind), vsel=vloss(b, kind))
    assert set(runs) <= set(logs), (pdir, pre)                           # every result has a log
    nores = {m: t for m, t in logs.items() if m not in runs}
    a0 = next(iter(runs.values()))['args']
    for r in runs.values():                                               # one setting per row, except the method
        for k in set(a0) | set(r['args']):
            if k not in ('method', 'out', 'device', 'data_root', 'root', 'threads'):
                assert r['args'].get(k) == a0.get(k), (pdir, pre, k)
    d = dict(grp=grp, pdir=pdir, pre=pre, label=label, kind=kind, runs=runs, nores=nores, started=sorted(logs),
             args=a0)
    DATA.append(d)
    keys = {k: a0[k] for k in ('T', 'hidden', 'lr', 'lr_other', 'epochs', 'batch', 'ntrain', 'nval', 'ntest', 'kappa',
                               'label_rate', 'lookback', 'horizon', 'revin', 'head', 'wd', 'cell', 'readout',
                               'eval_every', 'init_scale', 'cap', 'dropout', 'max_iter') if k in a0}
    print(f"  {pdir}/{pre}: {keys}")
    for m, r in sorted(runs.items(), key=lambda x: [c for c, _ in COLS].index(x[0])):
        s = r['sel']
        vq = 'val acc %' if kind == 'graph' else ('val MSE' if kind in ('adding', 'ett') else 'val CE')
        print(f"      {m:<9} selected epoch {s['epoch']:>3}: {vq} {r['vsel']:.5f}, test {fmt(r['val'], kind)} "
              f"({r['val']:.6f}); last saved epoch {r['last']}/{r['planned']}; done {r['done']}")
    for m, t in sorted(nores.items()):
        last = t.strip().splitlines()[-1] if t.strip() else '(empty log)'
        print(f"      {m:<9} started, no result: {last[:100]}")
print('  arguments recorded by the later version of a script but not by the earlier one (rows marked with a dagger):')
EARLIER = {}
for d in DATA:
    if d['pdir'] in LATER:
        later = [x for x in DATA if x['pdir'] == LATER[d['pdir']]]
        miss = sorted(set.intersection(*(set(x['args']) for x in later)) - set(d['args']))
        extra = sorted(set(d['args']) - set.union(*(set(x['args']) for x in later)))
        assert miss and not extra, (d['pdir'], miss, extra)       # the later version records strictly more options
        EARLIER[d['pdir'] + '/' + d['pre']] = miss
        d['label'] += DAG
        same = {k: d['args'][k] == later[0]['args'][k] for k in d['args'] if k not in
                ('method', 'out', 'device', 'data_root', 'root', 'threads', 'data', 'epochs', 'kappa', 'task')}
        print(f"    {d['pdir']}/{d['pre']:<10} lacks {miss} of {LATER[d['pdir']]}; other shared settings equal to "
              f"{LATER[d['pdir']]}/{later[0]['pre']}: {all(same.values())} {[k for k, v in same.items() if not v]}")
    else:   # rows of the later versions: they record every option that any run of their script records
        assert not any(set(x['args']) - set(d['args']) for x in DATA if x['kind'] == d['kind']), d['pdir']
assert sorted(EARLIER) == ['pilot1/copy100', 'pilot2/chains_50', 'pilot2/cora', 'pilot4/etth1']
assert EARLIER['pilot1/copy100'] == ['cell', 'readout'] and EARLIER['pilot4/etth1'] == ['head', 'revin', 'wd']
assert EARLIER['pilot2/cora'] == EARLIER['pilot2/chains_50'] == ['label_rate']
print('    dagger in the caption: copy: cell and readout; ETTh1: head, RevIN and weight decay; graphs: label rate')
# the scripts that ran versus the scripts in experiments/pilots (line numbers of the tracebacks in the logs)
tb_seq = open(os.path.join(PX, 'logs', 'pilot4', 'sysid_normal_adam_1e-2.log')).read()
tb_ign = open(os.path.join(PX, 'logs', 'pilot6', 'citeseer_0.005_proj.log')).read()
ln = lambda s, needle: [i + 1 for i, x in enumerate(s.splitlines()) if needle in x]
L_TB_SEQ = re.search(r'line (\d+), in wstats', tb_seq).group(1)
L_TB_IGN = re.search(r'run_ignn\.py", line (\d+)', tb_ign).group(1)
L_GH_SEQ = ln(seq, 's = torch.linalg.svdvals(W); ev = torch.linalg.eigvals(W).abs()')
L_GH_IGN = ln(ign, 'ds = Planetoid(')
assert 'Planetoid(os.path.join(args.root, rootname), name)' in tb_ign and 'rootname' not in ign
print(f"    run_seq.py: the pilot-4 traceback has wstats() at line {L_TB_SEQ}, experiments/pilots at line {L_GH_SEQ} "
      f"(the later version adds the head, RevIN and weight-decay options); run_ignn.py: the pilot-6 traceback loads "
      f"Planetoid at line {L_TB_IGN} with a different data path, experiments/pilots at line {L_GH_IGN}: the scripts in "
      f"experiments/pilots are later versions of the ones that ran")

# ---- counts
nstart = sum(len(d['started']) for d in DATA)
nres = sum(len(d['runs']) for d in DATA)
nfin = sum(r['done'] for d in DATA for r in d['runs'].values())
fin_kinds = sorted(set(d['kind'] for d in DATA for r in d['runs'].values() if r['done']))
seq_last = sorted(set(r['last'] for d in DATA if d['kind'] != 'graph' for r in d['runs'].values()))
seq_plan = sorted(set(r['planned'] for d in DATA if d['kind'] != 'graph' for r in d['runs'].values()))
assert not any(r['done'] for d in DATA if d['kind'] != 'graph' for r in d['runs'].values())
assert fin_kinds == ['graph'] and len(seq_plan) == 1
print(f'\n  rows {len(DATA)}; runs started {nstart}, with a result {nres}, finished {nfin} (kinds of the finished runs: '
      f'{fin_kinds}); copy, adding and ETT runs: last saved epochs {seq_last} of planned {seq_plan}, none finished')
lr_by_kind = {k: sorted(set(r['args']['lr'] for d in DATA if d['kind'] == k for r in d['runs'].values()))
              for k in HIGHER}
lro_by_kind = {k: sorted(set(str(r['args'].get('lr_other')) for d in DATA if d['kind'] == k for r in d['runs'].values()))
               for k in HIGHER}
cap_by_kind = {k: sorted(set(r['args'].get('cap') for d in DATA if d['kind'] == k for r in d['runs'].values()), key=str)
               for k in HIGHER}
print(f'  step size of the constrained weight, the same for every method of a pilot: {lr_by_kind}; other parameters: '
      f'{lro_by_kind} (None: same as the constrained weight); --cap argument: {cap_by_kind} (graphs: kappa (1 - 1e-4) '
      f'in the code)')
LR_SEQ, LR_G = lr_by_kind['copy'][0], lr_by_kind['graph'][0]
assert all(v == [LR_SEQ] for k, v in lr_by_kind.items() if k != 'graph') and lr_by_kind['graph'] == [LR_G]
assert all(v == [1 - 1e-4] for k, v in cap_by_kind.items() if k != 'graph')
CAP_PILOT = 1 - 1e-4
# main study: CorrelationAdam 1e-2, Euclidean baselines 1e-3 (finished runs in results/seq and results/ucr)
main_lr = {}
for f in glob.glob(os.path.join(RAW, 'seq', '*.json')) + glob.glob(os.path.join(RAW, 'ucr', '*.json')):
    r = json.load(open(f))
    if r.get('done'): main_lr.setdefault(r['args']['method'], set()).add(r['args']['lr'])
print(f'  step sizes of the finished runs of the main study: { {m: sorted(v) for m, v in sorted(main_lr.items())} }')
assert main_lr['ours_noT'] == {1e-2} and main_lr['proj'] == {1e-3} and main_lr['sn'] == {1e-3}
RATIO = main_lr['ours_noT'].pop() / LR_SEQ
assert abs(RATIO - 10) < 1e-9
print(f'  pilot step size on the sequence tasks / main step size of CorrelationAdam: 1/{RATIO:g}; equal to the main '
      f'step size of projected Adam and spectral normalization: {LR_SEQ in main_lr["proj"] and LR_SEQ in main_lr["sn"]}')
var_rows = {v: [d['pdir'] + '/' + d['pre'] for d in DATA if v in d['runs']] for v in OURS}
var_started = {v: [d['pdir'] + '/' + d['pre'] for d in DATA if v in d['started']] for v in OURS}
print(f'  rows with a result of the frame (ours_noT): {var_rows["ours_noT"]}; started: {var_started["ours_noT"]}')
print(f'  rows with a result of the transport variant (ours): {var_rows["ours"]}; started: {var_started["ours"]}')
assert var_rows['ours_noT'] == ['pilot6/cora_0.005', 'pilot6/citeseer_0.005']
assert var_started['ours_noT'] == var_rows['ours_noT'] + ['pilot6/chains100']
NO_VARIANT = [d['pdir'] + '/' + d['pre'] for d in DATA if not any(v in d['runs'] for v in OURS)]
print(f'  rows without a result of either variant: {NO_VARIANT}')
assert NO_VARIANT == ['pilot4/etth1']
assert all(('ours' in d['started']) for d in DATA)                          # the transport variant was in every pilot
assert set(var_rows['ours']) == {d['pdir'] + '/' + d['pre'] for d in DATA} - set(NO_VARIANT)
ONLY_T = [d['pdir'] + '/' + d['pre'] for d in DATA if 'ours' in d['runs'] and 'ours_noT' not in d['runs']]
print(f'  rows in which the transport variant is the only variant with a result: {len(ONLY_T)} of {len(DATA)} '
      f'("in most rows"): {ONLY_T}')
assert 2 * len(ONLY_T) > len(DATA)
frame_runs = [d['runs']['ours_noT'] for d in DATA if 'ours_noT' in d['runs']]
FRAME_LAST = sorted(set(r['last'] for r in frame_runs)); FRAME_PLAN = sorted(set(r['planned'] for r in frame_runs))
assert len(FRAME_LAST) == 1 and len(FRAME_PLAN) == 1 and not any(r['done'] for r in frame_runs)
FRAME_LAST, FRAME_PLAN = FRAME_LAST[0], FRAME_PLAN[0]
print(f'  frame runs: last saved epoch {FRAME_LAST} of {FRAME_PLAN}, finished: none')
# why the runs without a result have none
NR = {}
for d in DATA:
    for m, t in d['nores'].items():
        NR[(d['pdir'] + '/' + d['pre'], m)] = 'empty log' if not t.strip() else t.strip().splitlines()[-1]
print(f'  runs without a result: {NR}')
assert NR[('pilot6/citeseer_0.005', 'proj')].startswith('EOFError') and 'Planetoid(' in tb_ign   # data loading failed
assert all(v == 'empty log' for k, v in NR.items() if k != ('pilot6/citeseer_0.005', 'proj'))

# =====================================================================================================================
section('(3) CHANCE LEVELS (from run_rnn.py)')
assert 'L = T + 20' in rnn and 'sym = torch.randint(1, 9, (n, 10), generator=g)' in rnn
assert 'x[:, T + 9] = 9' in rnn and 'y[:, -10:] = sym' in rnn
T_COPY = [d for d in DATA if d['kind'] == 'copy'][0]['args']['T']
assert all(d['args']['T'] == T_COPY for d in DATA if d['kind'] == 'copy')
L_COPY = T_COPY + 20
CE0 = 10 * math.log(8) / L_COPY
mix = np.array([(L_COPY - 10) / L_COPY] + [10 / L_COPY / 8] * 8)
CE_CONST = -float((mix * np.log(mix)).sum())
ACC0 = 100 / 8
print(f'  copy, T = {T_COPY}: L = T+20 = {L_COPY} outputs, of which the last 10 are the symbols (8 possible) and the '
      f'others blank; the cross-entropy is averaged over all {L_COPY} outputs.')
print(f'    the best prediction that ignores the symbols (blank up to the marker, then uniform over the 8 symbols) has '
      f'cross-entropy 10 ln 8 / {L_COPY} = {CE0:.6f} -> {CE0:.4f} on every sequence, and accuracy 1/8 = {ACC0:.2f}% '
      f'on the recalled symbols')
print(f'    a constant prediction (the same distribution at every output) has cross-entropy at least {CE_CONST:.4f}: the '
      f'losses near 0.173 are those of a model that knows when the marker came but not the symbols')
a_add = [d for d in DATA if d['kind'] == 'adding'][0]['args']
MSE0 = 1 / 6
print(f'  adding, T = {a_add["T"]}: target = sum of two U(0,1) values; predicting 1 (its mean) has expected MSE '
      f'Var = 2/12 = 1/6 = {MSE0:.4f}; standard error of a constant prediction\'s MSE over {a_add["nval"]} sequences '
      f'{math.sqrt(7 / 180 / a_add["nval"]):.4f}')
# regenerate the synthetic sequences as run_rnn.py does (same functions, seed and order of calls, on the CPU)
ns = {'torch': torch, 'F': F}
exec(rnn[rnn.index('def gen_copy'):rnn.index('def load_mnist')], ns)
assert "g = torch.Generator().manual_seed(20261206)" in rnn
assert "train, val, test = gen(args.ntrain), gen(args.nval), gen(args.ntest)" in rnn
g = torch.Generator().manual_seed(20261206)
a_cp = [d for d in DATA if d['kind'] == 'copy'][0]['args']
tr, va, te = (ns['gen_copy'](n, T_COPY, g) for n in (a_cp['ntrain'], a_cp['nval'], a_cp['ntest']))
ytr = tr[1][:, -10:].reshape(-1)
pf = torch.bincount(ytr, minlength=9).double() / ytr.numel()
for nm, dd in (('validation', va), ('test', te)):
    y = dd[1][:, -10:].reshape(-1)
    print(f'    copy, regenerated {nm} set (torch {torch.__version__}; the server\'s version is not recorded): '
          f'cross-entropy with the training symbol frequencies {-(torch.log(pf[y])).sum().item() / dd[1].numel():.5f}')
g = torch.Generator().manual_seed(20261206)
tr, va, te = (ns['gen_adding'](n, a_add['T'], g) for n in (a_add['ntrain'], a_add['nval'], a_add['ntest']))
mtr = tr[1].mean().item()
REG = {}
for nm, dd in (('validation', va), ('test', te)):
    REG[nm] = min(((dd[1] - mtr) ** 2).mean().item(), ((dd[1] - 1) ** 2).mean().item())
    print(f'    adding, regenerated {nm} set: MSE of the mean training target ({mtr:.4f}) '
          f'{((dd[1] - mtr) ** 2).mean().item():.4f}, of the constant 1 {((dd[1] - 1) ** 2).mean().item():.4f}')
CHANCE = dict(copy=CE0, adding=MSE0)

# =====================================================================================================================
section('(4) THE TABLE: values, bold, marks')
TEXROWS = []
GROUPS = dict(mem=f'Memory tasks: recurrent layer with 128 states, step size {sci(LR_SEQ, exact=True)}',
              ett=f'Forecasting with window 96 and horizon 96: linear state-space encoder with 64 states, step size '
                  f'{sci(LR_SEQ, exact=True)}',
              graph=f'Implicit graph layers with 128 channels, step size {sci(LR_G, exact=True)}, radius $\\kappa=0.95$ '
                    f'(first two rows) or 0.99')
# the group headers state settings: check them against the data. The earlier copy script (pilot1) did not record the
# cell; the later one records 'linear' (run_seq.py has no other cell: its encoder is linear in both versions)
for d in DATA:
    a = d['args']
    if d['grp'] == 'mem':
        assert a['hidden'] == 128 and a['lr'] == LR_SEQ
        assert a['cell'] == 'linear' if d['pdir'] != 'pilot1' else 'cell' not in a
    if d['grp'] == 'ett': assert a['hidden'] == 64 and a['lr'] == LR_SEQ and a['lookback'] == 96 and a['horizon'] == 96
    if d['grp'] == 'graph':
        assert a['hidden'] == 128 and a['lr'] == LR_G == 5e-3
        assert a['kappa'] == (0.95 if d['pdir'] == 'pilot2' else 0.99)
assert [d['pdir'] for d in DATA if d['grp'] == 'graph'][:2] == ['pilot2', 'pilot2']
NCOL = 4 + len(COLS)


def group_row(ncol, text):
    """A shaded group header across the whole table; zero colour overhang, so that it ends flush with the rules of
    a table with @{} edges (\\rowcolor would extend it by \\tabcolsep on both sides)."""
    return f'\\multicolumn{{{ncol}}}{{@{{}}>{{\\columncolor{{groupbg}}[0pt][0pt]}}l@{{}}}}{{\\emph{{{text}}}}}\\\\'


last_grp, zebra = None, 0
for d in DATA:
    kind, runs = d['kind'], d['runs']
    if d['grp'] != last_grp:
        TEXROWS.append(group_row(NCOL, GROUPS[d['grp']]))
        last_grp, zebra = d['grp'], 0
    rnd = {m: float(fmt(r['val'], kind)) for m, r in runs.items()}
    learned = kind not in CHANCE or any(r['vsel'] < CHANCE[kind] for r in runs.values())
    top = (max if HIGHER[kind] else min)(rnd.values())
    assert sum(v == top for v in rnd.values()) == 1                     # a unique best value in every row
    lasts = sorted(set(r['last'] for r in runs.values()))
    assert len(lasts) <= 2
    planned = sorted(set(r['planned'] for r in runs.values())); assert len(planned) == 1
    cells = []
    for m, _ in COLS:
        if m in runs:
            s = fmt(runs[m]['val'], kind)
            if learned and rnd[m] == top: s = f'\\textbf{{{s}}}'
            if len(lasts) == 2 and runs[m]['last'] == lasts[0]: s += '\\lowend'   # last saved at the lower end
        elif m in d['nores']: s = 'n/r'
        else: s = '\\nrun'                                                         # not run: a gray dash
        cells.append(('\\cellcolor{oursbg}' if m == 'ours_noT' else '') + s)
    ep = (f'{lasts[0]}' if len(lasts) == 1 else f'{lasts[0]}--{lasts[1]}') + f'/{planned[0]}'
    fin = f"{sum(r['done'] for r in runs.values())}/{len(d['started'])}"
    metric = {'copy': 'Acc.\\,$\\uparrow$', 'adding': 'MSE\\,$\\downarrow$', 'ett': 'MSE\\,$\\downarrow$',
              'graph': 'Acc.\\,$\\uparrow$'}[kind]
    TEXROWS.append(('\\rowcolor{zebrabg}' if zebra % 2 else '') + f"{d['label']} & {metric} & {ep} & " +
                   ' & '.join(cells) + f' & {fin}\\\\')
    zebra += 1
    d.update(top=top, learned=learned, ep=ep, fin=fin, lasts=lasts)
    print(f"  {d['pdir']}/{d['pre']:<15} epochs {ep:<12} finished {fin}  " +
          '  '.join(f"{m}={fmt(runs[m]['val'], kind)}" + ('[B]' if learned and rnd[m] == top else '') +
                    ('*' if len(lasts) == 2 and runs[m]['last'] == lasts[0] else '') for m, _ in COLS if m in runs) +
          (f"  n/r: {sorted(d['nores'])}" if d['nores'] else '') +
          ('' if learned else f'  (no bold: lowest validation loss {min(r["vsel"] for r in runs.values()):.5f} '
                              f'>= {CHANCE[kind]:.5f})'))
print('  [B] = bold (best value of the row); * = last saved at the lower end of the Epochs range')
NOBOLD = [d['pdir'] + '/' + d['pre'] for d in DATA if not d['learned']]
print(f'  rows without bold: {NOBOLD}')
assert NOBOLD == ['pilot1/copy100', 'pilot3/adding200']
# with the regenerated validation sets instead of the expected chance level, the adding row has no bold either
dA = [d for d in DATA if d['kind'] == 'adding'][0]
assert all(r['vsel'] > REG['validation'] for r in dA['runs'].values())
# in every row with bold, the bold value is a baseline: no variant of CorrelationAdam has the best value of a row
for d in DATA:
    if d['learned']:
        rnd = {m: float(fmt(r['val'], d['kind'])) for m, r in d['runs'].items()}
        assert all(rnd[v] != d['top'] for v in OURS if v in rnd)

# =====================================================================================================================
section('(5) CORRELATIONADAM AGAINST THE BEST BASELINE, ROW BY ROW (test value at the selected evaluation)')
ahead_any = False
for d in DATA:
    kind, runs = d['kind'], d['runs']
    bb = best_of({m: runs[m]['val'] for m in BASE if m in runs}, kind)
    d['bb'] = bb
    msg = []
    for v in OURS:
        if v in runs:
            ahead = better(runs[v]['val'], runs[bb]['val'], kind)
            ahead_any |= ahead
            msg.append(f"{v} {fmt(runs[v]['val'], kind)} (difference {runs[v]['val'] - runs[bb]['val']:+.4f}, "
                       f"ahead: {ahead})")
    print(f"  {d['pdir']}/{d['pre']:<15} best baseline {bb} {fmt(runs[bb]['val'], kind)}; " +
          ('; '.join(msg) if msg else 'no result of either variant'))
print(f'  a variant of CorrelationAdam ahead of the best baseline in some row: {ahead_any}')
assert not ahead_any                                                   # "In no pilot ... more accurate"
print('  within the epochs that every run of a row reached (rows whose runs ended at different epochs):')
COMMON = {}
for d in DATA:
    if len(d['lasts']) == 1: continue
    E, kind = d['lasts'][0], d['kind']
    sub = {m: value(select(r['log'], kind, E), kind) for m, r in d['runs'].items()}
    bb = best_of({m: sub[m] for m in BASE if m in sub}, kind)
    COMMON[d['pdir'] + '/' + d['pre']] = (E, sub, bb)
    print(f"    {d['pdir']}/{d['pre']:<15} up to epoch {E}: " +
          ', '.join(f'{m} {fmt(sub[m], kind)}' for m in sorted(sub, key=lambda m: -sub[m] if HIGHER[kind] else sub[m])) +
          f'; best baseline {bb}; variant ahead of it: '
          f"{[v for v in OURS if v in sub and better(sub[v], sub[bb], kind)]}")
    assert not any(better(sub[v], sub[bb], kind) for v in OURS if v in sub)

D = {d['pdir'] + '/' + d['pre']: d for d in DATA}
R = lambda k, m: D[k]['runs'][m]
# ---- copy
c1, c3 = D['pilot1/copy100'], D['pilot3/copy100']
print(f'  copy (pilot3): best validation cross-entropy against {CE0:.4f} without memory of the symbols:')
for m, r in sorted(c3['runs'].items(), key=lambda x: x[1]['vsel']):
    print(f"    {m:<9} {r['vsel']:.6f} ({r['vsel'] - CE0:+.5f} against no memory), test accuracy {pct(r['val'])}%, "
          f"selected epoch {r['sel']['epoch']}, last epoch {r['last']}")
c3o = R('pilot3/copy100', 'orth')
lo = c3o['log']
E100 = min(x['epoch'] for x in lo if x['val_metric'] >= 1.0)
assert all(x['val_metric'] == 1.0 for x in lo if x['epoch'] >= E100)
print(f'    orth: validation accuracy 100% at every evaluation from epoch {E100} on; test accuracy {pct(c3o["val"])}% at '
      f'validation cross-entropy {c3o["vsel"]:.3e}')
others3 = {m: r for m, r in c3['runs'].items() if m != 'orth'}
CP_VLO, CP_VHI = min(r['vsel'] for r in others3.values()), max(r['vsel'] for r in others3.values())
CP_ALO, CP_AHI = min(r['val'] for r in others3.values()), max(r['val'] for r in others3.values())
assert c3o['val'] == 100.0 and min(others3, key=lambda m: others3[m]['vsel']) == 'chart'
assert max(others3, key=lambda m: others3[m]['val']) == 'chart' and CP_AHI < 25
print(f"    without the orthogonal RNN: best validation CE {CP_VLO:.4f} (chart) to {CP_VHI:.4f}; test accuracies "
      f"{CP_ALO:.2f} to {CP_AHI:.2f}% (chance {ACC0:.2f}%); transport variant {pct(R('pilot3/copy100', 'ours')['val'])}%")
c1v = [x['val'] for x in c1['runs'].values()]
print(f'  copy (pilot1, earlier version): validation CE {min(r["vsel"] for r in c1["runs"].values()):.5f} to '
      f'{max(r["vsel"] for r in c1["runs"].values()):.5f} (all above {CE0:.5f}: '
      f'{all(r["vsel"] > CE0 for r in c1["runs"].values())}); test accuracies {min(c1v):.2f} to {max(c1v):.2f}%')
assert all(r['vsel'] > CE0 for r in c1['runs'].values()) and 'orth' in c1['runs']
# ---- adding
sel_ep = sorted(r['sel']['epoch'] for r in dA['runs'].values())
vb = [r['vsel'] for r in dA['runs'].values()]; tb = [r['val'] for r in dA['runs'].values()]
LAST_A = sorted(set(r['last'] for r in dA['runs'].values())); assert len(LAST_A) == 1
trl = [r['log'][-1]['train'] for r in dA['runs'].values()]; vl = [r['log'][-1]['val_loss'] for r in dA['runs'].values()]
print(f'  adding: selected epochs {sel_ep}; best validation MSE {min(vb):.4f} to {max(vb):.4f} (all above 1/6: '
      f'{all(v > MSE0 for v in vb)}); test MSE at the selected epochs {min(tb):.4f} to {max(tb):.4f}')
print(f'    at epoch {LAST_A[0]}: training MSE {min(trl):.3g} to {max(trl):.3g}, validation MSE {min(vl):.4f} to '
      f'{max(vl):.4f}')
for m, r in sorted(dA['runs'].items()):
    print(f"      {m:<6} epoch {LAST_A[0]}: training MSE {r['log'][-1]['train']:.4g}, validation MSE "
          f"{r['log'][-1]['val_loss']:.4f} (best {r['vsel']:.4f} at epoch {r['sel']['epoch']})")
assert all(v > MSE0 for v in vb) and max(sel_ep) <= 30
# overfitting: at the last epoch the training MSE is below a quarter of the validation MSE, which has risen by 40% or
# more above its best value
assert all(t < 0.25 * v and v > 1.4 * b for t, v, b in zip(trl, vl, vb)) and min(vl) > max(vb)
# ---- ETT
e1, e2, e0 = D['pilot5/ETTh1'], D['pilot5/ETTh2'], D['pilot4/etth1']
for d in (e1, e2):
    r = d['runs']
    print(f"  {d['pre']}: test MSE " + ', '.join(f"{m} {mse(r[m]['val'])}" for m in sorted(r, key=lambda m: r[m]['val'])) +
          '; validation MSE ' + ', '.join(f"{m} {r[m]['vsel']:.4f}@{r[m]['sel']['epoch']}" for m in
                                           sorted(r, key=lambda m: r[m]['vsel'])))
assert e1['bb'] == e2['bb'] == 'proj'
assert max(e1['runs'], key=lambda m: e1['runs'][m]['val']) == 'ours'          # highest test MSE on ETTh1
assert min(e1['runs'], key=lambda m: e1['runs'][m]['vsel']) == 'ours'         # lowest validation MSE on ETTh1
assert len(e1['runs']) == 4
print(f"  ETTh1 (pilot4, earlier version): test MSE " +
      ', '.join(f"{m} {mse(r['val'])}" for m, r in sorted(e0['runs'].items(), key=lambda x: x[1]['val'])) +
      f"; transport variant started, no result: {'ours' in e0['nores']}")
# ---- graphs
gr = {k: D[k] for k in ('pilot2/cora', 'pilot2/chains_50', 'pilot6/cora_0.005', 'pilot6/citeseer_0.005',
                        'pilot6/chains100')}
for k, d in gr.items():
    r = d['runs']
    print(f'  {k}: ' + ', '.join(f"{m} {pct(r[m]['val'])}" for m in sorted(r, key=lambda m: -r[m]['val'])) +
          f"; best baseline {d['bb']}")
assert gr['pilot2/cora']['bb'] == 'sn' and gr['pilot2/chains_50']['bb'] == 'ignn' and gr['pilot6/chains100']['bb'] == 'ignn'
assert gr['pilot6/cora_0.005']['bb'] == 'chart' and gr['pilot6/citeseer_0.005']['bb'] == 'ignn'
assert sorted(gr['pilot2/cora']['runs'], key=lambda m: -gr['pilot2/cora']['runs'][m]['val'])[1] == 'ours'   # second
# against the best of the baselines that bound sigma_1(W) (projected Adam, spectral normalization, fixed chart), all rows
SPEC_AHEAD = {}
for d in DATA:
    r = d['runs']
    bs = best_of({m: r[m]['val'] for m in SPEC if m in r}, d['kind'])
    ah = [v for v in OURS if v in r and better(r[v]['val'], r[bs]['val'], d['kind'])]
    SPEC_AHEAD[d['pdir'] + '/' + d['pre']] = (bs, ah)
    print(f"    {d['pdir']}/{d['pre']:<15} best of projected, spectral, chart: {bs} {fmt(r[bs]['val'], d['kind'])}; "
          f"variants ahead of it: {ah}")
SPEC_YES = [k for k, (_, ah) in SPEC_AHEAD.items() if ah]
assert SPEC_YES == ['pilot2/chains_50', 'pilot6/citeseer_0.005']
assert SPEC_AHEAD['pilot2/chains_50'] == ('chart', ['ours']) and SPEC_AHEAD['pilot6/citeseer_0.005'] == ('sn', ['ours_noT', 'ours'])
assert 'proj' in gr['pilot6/citeseer_0.005']['nores']
IG_MAX = {k: max(x['smax'] for x in d['runs']['ignn']['log']) for k, d in gr.items()}
print('  IGNN projection: largest singular value of W over all evaluations: ' +
      ', '.join(f'{k} {v:.4f}' for k, v in IG_MAX.items()) + f'; above one in every run: {all(v > 1 for v in IG_MAX.values())}')
assert all(v > 1 for v in IG_MAX.values())
IG_ALL = max(IG_MAX.values())
# test-set sizes: from the scripts (public split of Planetoid: 1000 test nodes; chains: 85% of 2 x 20 x L nodes) and
# from the granularity of the logged accuracies
NTEST = {}
for k, d in gr.items():
    accs = [x['test_acc'] for r in d['runs'].values() for x in r['log']]
    NTEST[k] = next(n for n in range(100, 5000) if all(abs(a * n - round(a * n)) < 2e-3 for a in accs))
print(f'  smallest test-set size consistent with every logged test accuracy: {NTEST}')
assert "ntr, nva = int(0.05 * n), int(0.10 * n)" in ign and "n_chain_per_class, ncls, fdim = 20, 2, 100" in ign
assert NTEST['pilot2/chains_50'] == 2 * 20 * 50 - int(0.05 * 2000) - int(0.10 * 2000)
assert NTEST['pilot6/chains100'] == 2 * 20 * 100 - int(0.05 * 4000) - int(0.10 * 4000)
assert NTEST['pilot2/cora'] == NTEST['pilot6/cora_0.005'] == NTEST['pilot6/citeseer_0.005'] == 1000
gaps, SES = {}, []
for k in ('pilot2/cora', 'pilot6/cora_0.005', 'pilot6/citeseer_0.005'):
    r = gr[k]['runs']; bb = gr[k]['bb']
    bv = max(r[v]['val'] for v in OURS if v in r)
    gaps[k] = r[bb]['val'] - bv
    SES += [100 * math.sqrt(r[m]['val'] / 100 * (1 - r[m]['val'] / 100) / NTEST[k]) for m in r]
    print(f'    {k}: best baseline {pct(r[bb]["val"])} - better variant {pct(bv)} = {gaps[k]:.2f} points')
print(f'    binomial standard errors of all accuracies of these three pilots: {min(SES):.2f} to {max(SES):.2f} points')
assert max(gaps.values()) < min(SES)
GAP_LO, GAP_HI = min(gaps.values()), max(gaps.values())
# the largest difference in test accuracy between two pMNIST runs with identical settings (Table tab:app-replicates),
# as make_app_replicates.py computes it: the configurations run both in the step-size pilot and for 2000 epochs,
# compared at the evaluations they share (epochs 10, 20, ... up to the last epoch of the pilot run), test accuracies
# as counts of correct examples among the 10000 test images
_pilot = {}
for _f in sorted(glob.glob(os.path.join(RAW, 'stepsize_pilot', '*.json'))):
    _r = json.load(open(_f)); _pilot[(_r['args']['method'], _r['args']['lr'])] = _r
_full = {}
for _f in sorted(glob.glob(os.path.join(RAW, 'seq', 'psmnist_*_[0-9]*.json'))):
    _r = json.load(open(_f))
    if _r.get('done'): _full[(_r['args']['method'], _r['args']['lr'])] = _r
_dt = []
for _k in sorted(set(_pilot) & set(_full)):
    _pe = {x['epoch']: x['test_acc'] for x in _pilot[_k]['log']}
    _fe = {x['epoch']: x['test_acc'] for x in _full[_k]['log']}
    _dt += [abs(round(_pe[e] * 10000) - round(_fe[e] * 10000)) / 100
            for e in range(10, _pilot[_k]['log'][-1]['epoch'] + 1, 10)]
REP_TEST_MAX = max(_dt)
print(f'    replicates (Table tab:app-replicates, make_app_replicates.py): test accuracies of two pMNIST runs differ by at '
      f'most {REP_TEST_MAX:.2f} points ({len(_dt)} shared evaluations of {len(set(_pilot) & set(_full))} configurations)')
assert GAP_HI < REP_TEST_MAX
# the lead of the better variant over the best baseline that bounds sigma_1 on CiteSeer, against the standard errors
_k = 'pilot6/citeseer_0.005'; _r = gr[_k]['runs']; _bs = SPEC_AHEAD[_k][0]
LEAD_V = max((v for v in OURS if v in _r), key=lambda v: _r[v]['val'])
LEAD_CS = _r[LEAD_V]['val'] - _r[_bs]['val']
SE_CS = {m: 100 * math.sqrt(_r[m]['val'] / 100 * (1 - _r[m]['val'] / 100) / NTEST[_k]) for m in (LEAD_V, _bs)}
print(f'    CiteSeer: lead of {LEAD_V} over {_bs}: {pct(_r[LEAD_V]["val"])} - {pct(_r[_bs]["val"])} = {LEAD_CS:.2f} points; '
      f'standard errors of the two accuracies {", ".join(f"{m} {s:.3f}" for m, s in SE_CS.items())} '
      f'(lead / standard error {min(LEAD_CS / s for s in SE_CS.values()):.2f} to {max(LEAD_CS / s for s in SE_CS.values()):.2f}: '
      f'"about as large as")')
assert _bs == 'sn' and LEAD_V == 'ours_noT' and all(abs(LEAD_CS / s - 1) < 0.1 for s in SE_CS.values())
assert min(SES) <= min(SE_CS.values()) and max(SE_CS.values()) <= max(SES)          # within the quoted range
CH_GAP = {k: gr[k]['runs'][gr[k]['bb']]['val'] - gr[k]['runs']['ours']['val'] for k in ('pilot2/chains_50', 'pilot6/chains100')}
print(f'    chains: IGNN minus transport variant: {CH_GAP}')
# the frame within the epochs it completed
for k in ('pilot6/cora_0.005', 'pilot6/citeseer_0.005'):
    E, sub, bb = COMMON[k]
    print(f'    {k} up to epoch {E}: best baseline {bb} {pct(sub[bb])}, frame {pct(sub["ours_noT"])}, '
          f'transport {pct(sub["ours"])}')
    assert bb == 'chart' and E == FRAME_LAST

# =====================================================================================================================
section('(6) THE CAP mu_i <= 7 IN THE PILOTS: largest singular value of the constrained runs relative to their radius')
T7 = math.tanh(7.0)
N_REC = {d['pdir'] + '/' + d['pre']: d['args']['hidden'] for d in DATA}
print(f'  with the cap, sigma_1(W) <= radius x tanh 7 = radius x (1 - {1 - T7:.3e}) in double precision, and rounding to '
      f'single precision adds at most 2^-24 sqrt(n) x radius ({F32_EPS * math.sqrt(128):.2e} x radius for n = 128)')
BOUND_MAX = T7 + F32_EPS * math.sqrt(max(N_REC.values()))
print(f'  so with the released implementation (double-precision copy and cap) sigma_1(W32)/radius <= tanh 7 + 2^-24 sqrt(n) '
      f'<= 1 - {1 - BOUND_MAX:.2e} < 1 for every pilot (n <= {max(N_REC.values())}): a run at or above its radius did not '
      f'run that implementation')
assert BOUND_MAX < 1
EXCEED, VARS = {}, {}
for d in DATA:
    for m, r in d['runs'].items():
        if m in ('adam', 'orth', 'ignn'): continue
        k = r['args'].get('kappa', 1.0)
        ratio = max(x['smax'] for x in r['log']) / k
        n = sum(x['smax'] >= k for x in r['log'])
        key = d['pdir'] + '/' + d['pre']
        if n: EXCEED[(key, m)] = (n, len(r['log']), ratio)
        if m in OURS: VARS[(key, m)] = ratio
        print(f"    {key:<21} {m:<9} max sigma_1/radius {ratio:.10f}; evaluations at or above the radius {n} of "
              f"{len(r['log'])}")
print(f'  runs at or above their radius: {EXCEED}')
assert set(EXCEED) == {('pilot2/cora', 'ours'), ('pilot2/chains_50', 'ours')}
N_BOUND = sum(1 for d in DATA for m in d['runs'] if m not in ('adam', 'orth', 'ignn'))
print(f'  runs of proj, sn, chart, ours and ours_noT (the methods that bound sigma_1): {N_BOUND}; at or above the radius at '
      f'some evaluation: {len(EXCEED)}; below it at every evaluation: {N_BOUND - len(EXCEED)}')
EXC_MAX = max(v[2] for v in EXCEED.values()) - 1
for (key, m), ratio in sorted(VARS.items()):
    bound = T7 + F32_EPS * math.sqrt(N_REC[key])
    print(f'    {key:<21} {m:<9} sigma_1/radius - tanh 7 = {ratio - T7:+.2e}; within the bound with the cap: {ratio <= bound}')
    assert (ratio <= bound) == (not key.startswith('pilot2/'))              # pilot 2 cannot have used the cap
P6_MAX = max(v for (key, m), v in VARS.items() if key.startswith('pilot6/'))
assert P6_MAX > T7 - 1e-8                                                  # pilot 6: the cap binds, up to rounding
print(f'  second graph pilot (pilot6): largest sigma_1/kappa of a variant {P6_MAX:.10f} = tanh 7 {P6_MAX - T7:+.1e}: the '
      f'cap binds there; first graph pilot (pilot2): up to 1 + {EXC_MAX:.2e}, beyond the bound: not the released '
      f'implementation')

# =====================================================================================================================
section('(6b) THE FIXED-POINT SOLVER OF THE IMPLICIT LAYERS: evaluations at which it used all of its allowed iterations')
# run_ignn.py: Picard iteration X <- relu(W X A + B) for at most max_iter steps, stopped early when the relative change
# falls below tol; the count is stored by the forward pass, and the logged 'iters' is that of the evaluation pass
assert "for k in range(args.max_iter):" in ign and "it_used = args.max_iter" in ign
assert "if err < args.tol:" in ign and "it_used = k + 1; break" in ign and "Implicit.fwd_iters = it_used" in ign
assert "r = evaluate(); r.update(epoch=ep, train_loss_step=loss.item(), time=time.time() - t0, **wstats())" in ign
assert "radius=radius0(W).item() if s.max() < 1 else float('inf'), iters=Implicit.fwd_iters)" in ign
SOLVER = sorted(set((r['args']['max_iter'], r['args']['tol']) for d in gr.values() for r in d['runs'].values()))
assert SOLVER == [(300, 3e-6)]
MAXIT, TOL = SOLVER[0]
SOLV = {}
for k, d in gr.items():
    for m, r in sorted(d['runs'].items(), key=lambda x: [c for c, _ in COLS].index(x[0])):
        nmax = sum(x['iters'] == MAXIT for x in r['log'])
        SOLV[(k, m)] = nmax / len(r['log'])
        print(f"  {k:<21} {m:<9} kappa {r['args']['kappa']}: all {MAXIT} iterations used at {nmax:>3} of "
              f"{len(r['log']):>3} evaluations ({100 * SOLV[(k, m)]:5.1f}%)")
assert all(v == 0 for (k, m), v in SOLV.items() if k.startswith('pilot2/'))          # kappa = 0.95: never
KAPPA_P6 = D['pilot6/chains100']['args']['kappa']
assert all(D[k]['args']['kappa'] == KAPPA_P6 for k in gr if k.startswith('pilot6/'))
SOLV_CH = [(k, m) for (k, m) in SOLV if k == 'pilot6/chains100']                     # every run on chains of length 100
SOLV_LAB = ('pilot6/cora_0.005', 'pilot6/citeseer_0.005')                           # 0.5% labels
SOLV_V = [(k, v) for k in SOLV_LAB for v in OURS if (k, v) in SOLV]                  # both variants
SOLV_B = [(k, m) for k in SOLV_LAB for m in BASE if (k, m) in SOLV]                  # every baseline
assert len(SOLV_V) == 4
SV_LO, SV_HI = min(SOLV[x] for x in SOLV_CH + SOLV_V), max(SOLV[x] for x in SOLV_CH + SOLV_V)
SB_LO, SB_HI = min(SOLV[x] for x in SOLV_B), max(SOLV[x] for x in SOLV_B)
assert SB_HI < min(SOLV[x] for x in SOLV_V)            # on Cora and CiteSeer, each variant more often than any baseline
print(f'  kappa = {KAPPA_P6}: all {MAXIT} iterations (tolerance {TOL:g}) used at {100 * SV_LO:.1f} to {100 * SV_HI:.1f}% '
      f'(-> {100 * SV_LO:.0f} to {100 * SV_HI:.0f}%) of the evaluations of every run on the chains of length 100 and of '
      f'both variants on Cora and CiteSeer with 0.5% labels; baselines on Cora and CiteSeer: {100 * SB_LO:.1f} to '
      f'{100 * SB_HI:.1f}% (-> {100 * SB_LO:.0f} to {100 * SB_HI:.0f}%); kappa = 0.95: at no evaluation of any run')

# =====================================================================================================================
section('(7) SYSTEM IDENTIFICATION (run_seq.py --task sysid_*, logs in pilot4) AND DaISy (run_daisy.py)')
sys_logs = sorted(glob.glob(os.path.join(PX, 'logs', '*', 'sysid_*.log')))
sys_json = sorted(glob.glob(os.path.join(RAW, '**', 'sysid_*.json'), recursive=True))
SYS_EMPTY = [f for f in sys_logs if not open(f).read().strip()]
SYS_TB = [f for f in sys_logs if 'Traceback' in open(f).read()]
meth = sorted(set(re.match(r'sysid_(?:normal|nonnormal)_(.+)_[0-9e\-]+\.log', os.path.basename(f)).group(1)
                  for f in sys_logs))
print(f'  {len(sys_logs)} logs (teachers normal and nonnormal; methods {meth}; step sizes 1e-3 and 1e-2), '
      f'{len(sys_json)} result files; empty logs {len(SYS_EMPTY)}; logs ending in a traceback {len(SYS_TB)}')
for f in SYS_TB:
    print(f'    {os.path.basename(f)}: {open(f).read().strip().splitlines()[-1][:110]}')
assert len(sys_logs) == 20 and not sys_json and len(SYS_EMPTY) == 19 and len(SYS_TB) == 1
assert 'non-finite' in open(SYS_TB[0]).read() and os.path.basename(SYS_TB[0]) == 'sysid_normal_adam_1e-2.log'
SYS_TB_LR = float(re.match(r'sysid_normal_adam_([0-9e\-]+)\.log$', os.path.basename(SYS_TB[0])).group(1))
print(f'  the run that ended in a traceback: unconstrained Adam, step size {SYS_TB_LR:g} (from the log name); its weights '
      f'became non-finite (linalg.svd on non-finite values in wstats)')
assert 'teacher-student identification of a stable linear system with long memories' in seq
assert 'tau = torch.logspace(0.3, 3.0, n_t, dtype=torch.float64)' in seq and 'Wt = (Q * lam) @ Q2.T' in seq
TAU_LO, TAU_HI = 10 ** 0.3, 10 ** 3.0
print(f'  teachers of run_seq.py: 32 states, timescales logspace(0.3, 3.0) = {TAU_LO:.2f} to {TAU_HI:g} steps (long '
      f'memories, not short ones); the nonnormal teacher has the same singular values with a second orthogonal factor')
daisy = glob.glob(os.path.join(RAW, '**', '*daisy*'), recursive=True) + \
        [f for f in glob.glob(os.path.join(RAW, '**', '*'), recursive=True)
         if any(s in os.path.basename(f) for s in ('exchanger', 'evaporator', 'steamgen', 'dryer', 'ballbeam', 'cstr',
                                                    'winding', 'glassfurnace', 'flutter', 'robot_arm', 'pHdata'))]
print(f'  DaISy: script run_daisy.py present: {os.path.exists(os.path.join(PILOT_SRC, "run_daisy.py"))}; logs or '
      f'results under results/: {len(daisy)}')
assert not daisy
print('  so no pilot on short-memory system identification has a result, and no statement of the appendix can rest on '
      'one')

# =====================================================================================================================
# (B) METHODS TABLE
# =====================================================================================================================
section('(8) METHODS TABLE: THE CODE (src/mbopt, experiments/run_smnist.py, experiments/run_ucr.py; pilots: '
        'run_ignn.py)')
sys.path.insert(0, CODE)
import scipy.linalg
from mbopt import (CorrelationAdam, project_spectral, spectral_soft, exp_chart, orthogonal_exp, log0, svd_parts, exp0,
                   mobius_add, distance)
import mbopt
assert os.path.dirname(os.path.dirname(os.path.abspath(mbopt.__file__))) == os.path.abspath(CODE)
smn, ucr, osrc = src(EXP, 'run_smnist.py'), src(EXP, 'run_ucr.py'), src(CODE, 'mbopt', 'optim.py')
CHECKS = [
    ("CorrelationAdam for 'ours', 'ours_noT', 'ours_elem' (both scripts)", "if m in ('ours', 'ours_noT', 'ours_elem'):", (smn, ucr)),
    ("transport except for 'ours_noT', scalar v except for 'ours_elem'", "second='elem' if m == 'ours_elem' else 'scalar', transport=(m != 'ours_noT')", (smn, ucr)),
    ('mu_max not passed: default 7 applies', "compute_device=torch.device('cpu'))", (smn, ucr)),
    ('every other method: torch Adam on its variable', 'opt_rec = torch.optim.Adam(rec, lr=args.lr)', (smn, ucr)),
    ('c = 1 - 1e-6', "ap.add_argument('--cap', type=float, default=1 - 1e-6)", (smn, ucr)),
    ('projected Adam: clip the singular values at c after the step', 'for p in rec: project_spectral(p, args.cap)', (smn, ucr)),
    ('spectral normalization: W = V min(1, c/sigma_1(V)) in float64', "if m == 'sn': return spectral_soft(self.Wr.cpu().double(), args.cap)", (smn, ucr)),
    ('fixed chart (also capped): W = Exp_0(V)', "if m in ('chart', 'chart_cap'): return exp_chart(self.V.cpu())", (smn, ucr)),
    ('capped chart: sigma_i(V) clipped at 7', 'if s_.max() > 7.0: p.copy_(((U_ * s_.clamp(max=7.0)) @ Vh_)', (smn, ucr)),
    ('orthogonal: W = expm(S - S^T)', "if m == 'orth': return orthogonal_exp(self.S)", (smn, ucr)),
    ('expm(S - S^T)', 'return torch.linalg.matrix_exp(S - S.mT)', (osrc,)),
    ('clipping in float64, result written to the float32 parameter', 'U, s, Vh = torch.linalg.svd(p.detach().double().cpu(), full_matrices=False)', (osrc,)),
    ('default cap mu_max = 7, float64 computations', 'compute_dtype=torch.float64, compute_device=None, mu_max=7.0', (osrc,)),
    ('float64 copy reused while the float32 parameter is unchanged', "if st.get('W64') is not None and torch.equal(st['W32'], W32):", (osrc,)),
    ('float64 copy stored', "st['W64'] = W1", (osrc,)),
    ('cap applied to the new iterate', "s_c = parts1['s'].clamp(max=math.tanh(self.mu_max))", (osrc,)),
    ('chart gradient xi = P^{1/2} G Q^{1/2}', "xi = parts['Ph'] @ G @ parts['Qh']", (osrc,)),
    ('scalar second moment: mean of xi^2', "st['v'].mul_(b2).add_((xi * xi).mean(), alpha=1 - b2)", (osrc,)),
    ('geodesic step: Exp_0 of the chart step, then Moebius addition', 'Z, (Uu, su, Vhu) = exp0(-lr * u)', (osrc,)),
    ('                                                           ', 'W1 = mobius_add(W, Z, parts)', (osrc,)),
    ('first moment rotated only with transport', "if g['transport']:", (osrc,)),
    ('                                        ', "st['m'] = Uk @ st['m'] @ Vk.mT", (osrc,)),
    ('IGNN (pilots): rows projected onto the l1 ball of radius kappa', 'def proj_linf_rows(p, kappa):', (ign,)),
]
for what, needle, texts in CHECKS:
    assert all(needle in t for t in texts), what
    print(f'  {what:<66} [{needle[:52]}]')
C = 1 - 1e-6
MU_CAP = 7.0
print(f'  c = 1 - 1e-6 = {C}; artanh c = {math.atanh(C):.4f}; cap mu_max = {MU_CAP:g}: sigma <= tanh 7 = '
      f'{math.tanh(MU_CAP):.9f} = 1 - {1 - math.tanh(MU_CAP):.3e}')

section('(9) METHODS TABLE: ONE STEP OF EVERY METHOD (n = 128, W0 = 0.9 Q as in run_smnist.py, loss <G, W>)')
n = 128
gq = torch.Generator().manual_seed(7)
Q, Rq = torch.linalg.qr(torch.randn(n, n, generator=gq, dtype=torch.float64)); Q = Q * torch.sign(torch.diagonal(Rq))
W0 = 0.9 * Q
GL = torch.randn(n, n, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
KAPPA = 0.99
exec(ign[ign.index('@torch.no_grad()\ndef proj_linf_rows'):ign.index('model = IGNN(')], ns)   # the pilot's projection
proj_linf_rows = ns['proj_linf_rows']
MKEYS = ['adam', 'proj', 'sn', 'chart', 'chart_cap', 'ours_noT', 'ours', 'ours_elem', 'orth', 'ignn']
OURS3 = ('ours_noT', 'ours', 'ours_elem')
S0 = 0.5 * torch.tensor(np.real(scipy.linalg.logm(Q.numpy())))   # initial S of the orthogonal map (computed once)


def build(m, lr, mu_max=MU_CAP):
    """The trained variable, its map to the model weight and its optimizer, as in run_smnist.py (IGNN: run_ignn.py)."""
    if m in ('chart', 'chart_cap'):
        th = torch.nn.Parameter(log0(W0).float()); Wf = lambda: exp_chart(th)
    elif m == 'orth':
        th = torch.nn.Parameter(S0.float()); Wf = lambda: orthogonal_exp(th)
    elif m == 'sn':
        th = torch.nn.Parameter(W0.float()); Wf = lambda: spectral_soft(th.double(), C).float()
    elif m == 'ignn':
        th = torch.nn.Parameter((0.5 * KAPPA * Q).float()); Wf = lambda: th
    else:
        th = torch.nn.Parameter(W0.float()); Wf = lambda: th
    if m in OURS3:
        opt = CorrelationAdam([th], lr=lr, second='elem' if m == 'ours_elem' else 'scalar',
                              transport=(m != 'ours_noT'), compute_device=torch.device('cpu'), mu_max=mu_max)
    else:
        opt = torch.optim.Adam([th], lr=lr)
    return th, Wf, opt


def post(m, th):
    with torch.no_grad():
        if m == 'proj': project_spectral(th, C)
        if m == 'chart_cap':
            U_, s_, Vh_ = torch.linalg.svd(th.detach().double().cpu(), full_matrices=False)
            if s_.max() > 7.0: th.copy_(((U_ * s_.clamp(max=7.0)) @ Vh_).to(th.dtype))
        if m == 'ignn': proj_linf_rows(th, KAPPA)


def step(m, lr, mu_max=MU_CAP, G=GL):
    th, Wf, opt = build(m, lr, mu_max)
    th0 = th.detach().clone()
    loss = (G.float() * Wf()).sum()
    opt.zero_grad(); loss.backward(); opt.step(); post(m, th)
    return th, Wf, opt, th0


def wmap(m, th):
    """The model weight for a value of the trained variable, in double precision."""
    th = th.double()
    if m in ('chart', 'chart_cap'): return exp_chart(th)
    if m == 'sn': return spectral_soft(th, C)
    if m == 'orth': return orthogonal_exp(th)
    return th


def smax(W): return torch.linalg.svdvals(W.detach().double()).max().item()


LRS = [1e-3, 1e-1, 1e1, 1e3]
res = {m: {} for m in MKEYS}
print('  largest singular value of the single-precision model weight after one step (computed in double precision):')
print(f"  {'method':<10}" + ''.join(f'{"lr=" + format(lr, "g"):>20}' for lr in LRS))
for m in MKEYS:
    res[m]['smax'] = [smax(step(m, lr)[1]()) for lr in LRS]
    print(f'  {m:<10}' + ''.join(f'{s:>20.12f}' for s in res[m]['smax']))
Wor = orthogonal_exp(S0)
print(f'  orth, initial weight expm(S0 - S0^T) in double precision: ||W^T W - I|| = '
      f'{(Wor.mT @ Wor - torch.eye(n, dtype=torch.float64)).abs().max().item():.1e} (orthogonal: every sigma_i = 1)')
for lr in (LRS[0], LRS[-1]):
    sv = torch.linalg.svdvals(step('orth', lr)[1]().double())
    print(f'  orth, lr={lr:g}: every singular value within {(sv - 1).abs().max().item():.1e} of 1 (orthogonal in exact '
          f'arithmetic, on the boundary of the ball; single-precision matrix exponential)')
# IGNN: the row-sum bound does not bound sigma_1: a gradient that pushes every row toward the same column
Gcol = torch.zeros(n, n, dtype=torch.float64); Gcol[:, 0] = -1.0
th_i = step('ignn', 1e3, G=Gcol)[0]
res['ignn']['col'] = (smax(th_i), th_i.detach().double().abs().sum(1).max().item())
print(f"  ignn after one step of 1e3 with a gradient on one column: ||W||_inf = {res['ignn']['col'][1]:.6f} "
      f"(<= kappa = {KAPPA}), sigma_1 = {res['ignn']['col'][0]:.4f} (kappa sqrt(n) = {KAPPA * math.sqrt(n):.4f})")
for m in OURS3:
    th, Wf, opt, _ = step(m, 1e3, mu_max=None)
    res[m]['smax_nocap'] = smax(Wf())
    th, Wf, opt, _ = step(m, 1e3)
    st = opt.state[th]
    res[m]['f64'] = st['W64'].dtype == torch.float64 and th.dtype == torch.float32 and torch.equal(st['W32'], th.detach())
    res[m]['cap'] = abs(torch.linalg.svdvals(st['W64']).max().item() - math.tanh(MU_CAP))
    print(f"  {m:<10} lr=1e3: float64 copy {st['W64'].dtype}, parameter {th.dtype}; |sigma_1(copy) - tanh 7| = "
          f"{res[m]['cap']:.1e}; without the cap (mu_max=None) the single-precision weight has sigma_1 = "
          f"{res[m]['smax_nocap']:.10f}")
thr = {}
for dt in (torch.float32, torch.float64):
    thr[dt] = min(x / 100 for x in range(100, 4000) if float(torch.tanh(torch.tensor(x / 100, dtype=torch.float64)).to(dt)) == 1.0)
print(f'  tanh(x) rounds to 1 from x = {thr[torch.float32]:.2f} on in single and {thr[torch.float64]:.2f} in double '
      f'precision: the fixed chart maps into the open ball in exact arithmetic only')

print('  geodesic, frame and second moment after one small step (lr 1e-3; no clip, rescaling, cap or projection acts '
      'except for IGNN):')
for m in MKEYS:
    lr = 1e-3
    th, Wf, opt, th0 = step(m, lr)
    st = opt.state[th]
    if m in OURS3:
        W = th0.double(); G = th.grad.double(); parts = svd_parts(W)
        xi = parts['Ph'] @ G @ parts['Qh']
        v = (xi * xi).mean() if m != 'ours_elem' else xi * xi
        u = xi / (v.sqrt() + 1e-8)                       # first step: the bias-corrected moments are xi and v
        W1 = st['W64']
        Wpred = mobius_add(W, exp0(-lr * u)[0], parts)
        Wh = mobius_add(W, exp0(-lr * u / 2)[0], parts)
        d01 = distance(W, W1).item()
        res[m]['pred'] = ((Wpred - W1).norm() / W1.norm()).item()
        res[m]['len'] = abs(d01 - (lr * u).norm().item()) / d01
        res[m]['defect'] = (distance(W, Wh) + distance(Wh, W1) - distance(W, W1)).item() / d01
        res[m]['frame_rot'] = ((st['m'] - (1 - 0.9) * xi).norm() / ((1 - 0.9) * xi).norm()).item()   # m_1 = (1-b1) xi
        res[m]['v_numel'] = st['v'].numel()
        print(f"  {m:<10} W1 vs W + Exp_0(-lr u) {res[m]['pred']:.1e} (relative); |d(W,W1) - lr ||u||_F| / d = "
              f"{res[m]['len']:.1e}; midpoint defect / d = {res[m]['defect']:.1e}; first moment vs (1-b1) xi "
              f"{res[m]['frame_rot']:.1e} (relative); second moment entries {res[m]['v_numel']}")
    elif m == 'orth':
        res[m].update(defect=float('nan'), v_numel=st['exp_avg_sq'].numel())
        print(f"  {m:<10} not in the open ball; Adam second moment entries {res[m]['v_numel']}")
    else:
        th1 = th.detach().clone()
        Wt = lambda t: wmap(m, th0 + t * (th1 - th0))
        if m != 'ignn':
            assert smax(Wt(1.0)) < 0.99                      # no clip, rescaling or cap acts
        else:
            Wt = lambda t: (1 - t) * th0.double() + t * th1.double()   # straight path from W0 to the projected W1
        d01 = distance(Wt(0.0), Wt(1.0)).item()
        res[m]['defect'] = (distance(Wt(0.0), Wt(0.5)) + distance(Wt(0.5), Wt(1.0))).item() / d01 - 1
        res[m]['v_numel'] = st['exp_avg_sq'].numel()
        res[m]['f64'] = any(torch.is_tensor(x) and x.dtype == torch.float64 for x in st.values())
        print(f"  {m:<10} straight step of the trained variable mapped to W: midpoint defect / d = "
              f"{res[m]['defect']:.1e} (not a geodesic); Adam second moment entries {res[m]['v_numel']}; float64 "
              f"tensor in the optimizer state: {res[m]['f64']}")

section('(10) METHODS TABLE: LARGEST SINGULAR VALUE LOGGED BY EVERY RUN IN results/seq AND results/ucr')
BENCH = ('smnist', 'psmnist', 'psfmnist', 'scifar', 'UWaveGestureLibraryAll')     # the five benchmarks of Table 2
LOGGED, CH5 = {}, dict(runs=[], ge1=[], max=0.0, lrs=set(), done=True)
for f in sorted(glob.glob(os.path.join(RAW, 'seq', '*.json')) + glob.glob(os.path.join(RAW, 'ucr', '*.json'))):
    b = os.path.basename(f)[:-5]
    mm = re.match(r'(.+?)_(adam|proj|sn|chart_cap|chart|ours_noT|ours_elem|ours|orth)_([0-9e.\-]+)$', b)
    assert mm, b
    task, m, lr = mm.groups()
    r = json.load(open(f))
    sm = [x['smax'] for x in r['log']]
    L = LOGGED.setdefault(m, dict(runs=0, ev=0, ge1=0, runs_ge1=[], max=0.0, lrs_ge1=set()))
    L['runs'] += 1; L['ev'] += len(sm); L['ge1'] += sum(s >= 1 for s in sm); L['max'] = max(L['max'], max(sm))
    if any(s >= 1 for s in sm): L['runs_ge1'].append(b); L['lrs_ge1'].add(float(lr))
    if m == 'chart' and task in BENCH:
        CH5['runs'].append(b); CH5['done'] &= bool(r.get('done'))
        if any(s >= 1 for s in sm): CH5['ge1'].append(b); CH5['lrs'].add(float(lr)); CH5['max'] = max(CH5['max'], max(sm))
for m, L in LOGGED.items():
    print(f"  {m:<10} runs {L['runs']:>3}, evaluations {L['ev']:>5}; largest sigma_1 {L['max']:.10f}; evaluations "
          f"with sigma_1 >= 1: {L['ge1']} in {len(L['runs_ge1'])} runs (step sizes {sorted(L['lrs_ge1'])})")
for m in ('proj', 'sn', 'chart_cap', 'ours_noT', 'ours', 'ours_elem'):
    assert LOGGED[m]['ge1'] == 0
INBALL_MAX = max(LOGGED[m]['max'] for m in ('proj', 'sn', 'chart_cap', 'ours_noT', 'ours', 'ours_elem'))
print(f'  largest sigma_1 of any run of projected Adam, spectral normalization, the capped chart and the three variants '
      f'of CorrelationAdam: {INBALL_MAX:.10f} (< 1)')
CHART_EXC = CH5['max'] - 1
print(f"  fixed chart on the five benchmarks of Table 2: {len(CH5['runs'])} runs (all finished: {CH5['done']}), "
      f"{len(CH5['ge1'])} with sigma_1 >= 1 at some evaluation ({sorted(CH5['ge1'])}), step sizes {sorted(CH5['lrs'])}, "
      f"largest sigma_1 {CH5['max']:.10f} = 1 + {CHART_EXC:.2e}")
assert len(CH5['runs']) == 15 and CH5['done'] and CH5['lrs'] == {3e-3, 1e-2} and CH5['max'] == LOGGED['chart']['max']

section('(11) METHODS TABLE: MARKS')
MARK = {}
for m in MKEYS:
    r = res[m]
    inside = all(s < 1 for s in r['smax']) and (m != 'ignn' or r['col'][0] < 1)   # IGNN: also the one-column step
    MARK[m] = dict(
        ball='v' if inside else ('vdag' if m == 'chart' else 'x'),
        geo='v' if m in OURS3 and r['pred'] < 1e-12 and r['len'] < 1e-9 and abs(r['defect']) < 1e-9 else 'x',
        frame='v' if m in OURS3 and r['frame_rot'] < 1e-12 else 'x',
        scalar='v' if m in OURS3 and r['v_numel'] == 1 else 'x',
        f64='v' if m in OURS3 and r['f64'] and r['cap'] < 1e-12 else 'x')
    if m not in OURS3 and m != 'orth': assert r['defect'] > 1e-7, m
    if m in OURS3: assert r['smax_nocap'] >= 1.0 - 1e-7          # the cap is what keeps the float32 weight inside
    if m in ('ours', 'ours_elem'): assert r['frame_rot'] > 1e-6     # transport turns the first moment
assert res['chart']['smax'][0] < 1 and res['chart']['smax'][-1] >= 1.0    # inside for small, on the wall for large steps
assert res['ignn']['col'][0] > 1 and res['ignn']['col'][1] <= KAPPA + 1e-6
EXPECT = dict(adam='xxxxx', proj='vxxxx', sn='vxxxx', chart='Dxxxx', chart_cap='vxxxx', ours_noT='vvvvv',
              ours='vvxvv', ours_elem='vvxxv', orth='xxxxx', ignn='xxxxx')
PROPS = ['ball', 'geo', 'frame', 'scalar', 'f64']
for m, e in EXPECT.items():
    got = ''.join(dict(v='v', x='x', vdag='D')[MARK[m][p]] for p in PROPS)
    assert got == e, (m, got, e)
print(f'  v = check, x = cross, vdag = check in exact arithmetic only; columns {PROPS}')
for m in EXPECT:
    print(f"    {m:<10} {' '.join(MARK[m][p] for p in PROPS)}")

# =====================================================================================================================
# WRITE THE SNIPPETS
# =====================================================================================================================
TEXM = dict(v='\\cmark', x='\\xmark', vdag='\\cmark\\rlap{\\textsuperscript{\\dag}}')
MROWS = [('group', 'Methods of Table~\\ref{tab:sequence}'),
         ('adam', 'Unconstrained Adam', '$W$', 'Adam on $W$', 'No constraint'),
         ('proj', 'Projected Adam', '$W$', 'Adam on $W$, then $\\sigma_i(W)$ clipped at $c$',
          'Euclidean step,\\newline then projection'),
         ('sn', 'Spectral normalization', '$V\\min(1,c/\\sigma_1(V))$', 'Adam on $V$', 'Euclidean step,\\newline rescaled weight'),
         ('chart', 'Fixed exponential chart', '$\\Exp_0(V)$', 'Adam on $V$', 'Ball geometry\\newline at the origin'),
         ('ours_noT', '\\our{}', '$W$', 'Algorithm~\\ref{alg:ours}', 'Ball geometry\\newline at the iterate'),
         ('group', 'Variants of \\our{} (Table~\\ref{tab:ablation}) and the capped chart (Table~\\ref{tab:chartcap})'),
         ('ours', 'Parallel transport', '$W$', 'Algorithm~\\ref{alg:ours}, $m_t$ transported', 'Ablation of the frame'),
         ('ours_elem', 'Transport + entrywise moment', '$W$', 'As above, entrywise $v_t$',
          'Ablation of frame and scalar $v_t$'),
         ('chart_cap', 'Fixed chart, capped', '$\\Exp_0(V)$', 'Adam on $V$, then $\\sigma_i(V)$ clipped at 7',
          'Control for the cap'),
         ('group', 'Step-size pilot only (Table~\\ref{tab:app-pilot})'),
         ('orth', 'Orthogonal (expRNN)', '$\\exp(S-S^\\top)$', 'Adam on $S$', 'Orthogonal weight')]
mrows, k = [], 0
for row in MROWS:
    if row[0] == 'group':
        mrows.append(f'\\rowcolor{{groupbg}}\\multicolumn{{9}}{{@{{}}l@{{}}}}{{\\emph{{{row[1]}}}}}\\\\'); k = 0; continue
    m, name, wt, upd, role = row
    pre = '\\rowcolor{oursbg}' if m == 'ours_noT' else ('\\rowcolor{zebrabg}' if k % 2 else '\\rowcolor{otherbg}')
    k += 1
    mrows.append(f'{pre}{name} & {wt} & {upd} & {role} & ' + ' & '.join(TEXM[MARK[m][p]] for p in PROPS) + '\\\\')
# every tested method has a row, except the IGNN projection, which only the pilots outside the paper used
assert sorted(r[0] for r in MROWS if r[0] != 'group') == sorted(m for m in MKEYS if m != 'ignn')
N_CH_GE1, N_CH = len(CH5['ge1']), len(CH5['runs'])
lrs_tex = ' or '.join(sci(x, exact=True) for x in sorted(CH5['lrs']))
methods_tex = rf"""% Compared methods (Table tab:exp-methods of Appendix app:exp-methods).
%   Written in full by figures/make_app_pilots_extra.py (do not edit by hand: edit the script and rerun it), which
%   checks every mark against the code (src/mbopt, experiments/run_smnist.py, experiments/run_ucr.py) by one step of
%   every method on a 128 x 128 weight at step sizes 1e-3 to 1e3 and against the largest singular values logged in
%   results/{{seq,ucr}}, and prints the numbers that the text of Appendix app:exp-methods quotes about the fixed chart.
\begin{{table}}[!htbp]
\centering
\caption{{\textbf{{Compared methods.}} Weight used by the model, update of the trained variable, and the properties of
\our{{}}: Ball, $\opnorm{{W}}<1$ after every step (\dag: in exact arithmetic only); Geodesic, steps along geodesics;
Frame, first moment in the M\"obius frame; Scalar $v_t$, one second moment per matrix; Cap, double-precision copy
with $\mu_i\le{MU_CAP:g}$.}}
\label{{tab:exp-methods}}
\colortables
\small
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}>{{\bandL\raggedright\arraybackslash}}p{{86pt}} l >{{\raggedright\arraybackslash\hsize=1.04\hsize}}X >{{\raggedright\arraybackslash\hsize=0.96\hsize}}X cccc>{{\bandR}}c@{{}}}}
\toprule
\rowcolor{{headbg}} Method & Weight & Update & Role & Ball & Geodesic & Frame & Scalar $v_t$ & Cap\\
\midrule
""" + '\n'.join(mrows) + r"""
\bottomrule
\end{tabularx}
\end{table}
"""

# ---- the pilot snippet
c3c, c3p, c3t = R('pilot3/copy100', 'chart'), R('pilot3/copy100', 'proj'), R('pilot3/copy100', 'ours')
cora_t, cora_s = R('pilot2/cora', 'ours')['val'], R('pilot2/cora', 'sn')['val']
ch50_t, ch50_i, ch50_c = R('pilot2/chains_50', 'ours')['val'], R('pilot2/chains_50', 'ignn')['val'], R('pilot2/chains_50', 'chart')['val']
ch100_t, ch100_i = R('pilot6/chains100', 'ours')['val'], R('pilot6/chains100', 'ignn')['val']
c5 = D['pilot6/cora_0.005']['runs']; s5 = D['pilot6/citeseer_0.005']['runs']
E200c, subc, _ = COMMON['pilot6/cora_0.005']; E200s, subs, _ = COMMON['pilot6/citeseer_0.005']
assert E200c == E200s == FRAME_LAST
exc = sorted(EXCEED.items(), key=lambda x: -x[1][0])
assert [kk for (kk, _), _ in exc] == ['pilot2/chains_50', 'pilot2/cora'] and exc[0][1][1] == exc[1][1][1]
EXC_CH, EXC_CORA, EXC_N = EXCEED[('pilot2/chains_50', 'ours')][0], EXCEED[('pilot2/cora', 'ours')][0], exc[0][1][1]
KAPPA_P2 = D['pilot2/cora']['args']['kappa']
assert KAPPA_P2 == D['pilot2/chains_50']['args']['kappa'] == 0.95
assert all(D[k]['args']['kappa'] != KAPPA_P2 for k in D if D[k]['kind'] == 'graph' and not k.startswith('pilot2/'))
e1o, e1p = R('pilot5/ETTh1', 'ours')['val'], R('pilot5/ETTh1', 'proj')['val']
e2o, e2p = R('pilot5/ETTh2', 'ours')['val'], R('pilot5/ETTh2', 'proj')['val']
pilots_tex = rf"""% Pilot experiments outside the main study. Written in full by figures/make_app_pilots_extra.py (do not edit by
%   hand: edit the script and rerun it), which reads results/pilots (results and logs) and the pilot scripts in
%   experiments/pilots (method keys, metrics, selection rules), recomputes every selected evaluation, the chance levels
%   of the copy and adding tasks and every comparison of the text, and prints every number of the table, caption and
%   text.
% Placement: last subsection of Appendix app:exp-results, after the step-size pilot; the sentence on pilots in
%   'Scope of the gains' of Appendix app:limitations should cite it as Appendix~\ref{{app:res-pilots-extra}}.
\providecommand{{\citep}}[1]{{\cite{{#1}}}}% natbib defines \citep in the paper; this fallback serves stand-alone test builds
\providecommand{{\nrun}}{{{{\color{{black!40}}--}}}}% not run: a gray dash
\providecommand{{\lowend}}{{\rlap{{\textsuperscript{{*}}}}}}% last saved at the lower end of the range of epochs
\subsection{{Pilot Experiments outside the Main Study}}
\label{{app:res-pilots-extra}}

\begin{{table}}[!htbp]
\centering
\caption{{\textbf{{Pilot experiments outside the main study.}} One run per method, with one step size for the constrained
weight shared by all methods of a row. Value: the test metric at the evaluation that the pilot script selects on the
validation set (copy and adding: lowest validation loss; forecasting: lowest validation MSE; graphs: highest validation
accuracy, ties broken by the lower validation loss). Copy: accuracy (\%) on the ten recalled symbols, chance
{pct(ACC0)}; adding: MSE, 1/6\,$\approx$\,{MSE0:.4f} in expectation for the constant prediction 1; forecasting: MSE of
the standardized series; graphs: accuracy (\%) on the test nodes. Frame: \our{{}}; Transport: its variant with
parallel transport; Projected: projected Adam; Spectral: spectral normalization; Chart: fixed exponential chart;
Unconstr.: unconstrained Adam; Orth.: orthogonal RNN of expRNN; IGNN: projection onto $\norm{{W}}_\infty\le\kappa$
(Table~\ref{{tab:exp-methods}}). --: not run; n/r: started, no result saved (CiteSeer, projected Adam: the data failed to
load). Epochs: last saved evaluation, out of the planned epochs; *: last saved at the lower end of this range.
Finished: runs that completed the planned epochs, out of those started. Bold: the best value of a row, omitted where
no run has a lower validation loss than a prediction that recalls nothing (copy: blanks, then uniform over the eight
symbols, cross-entropy 10\,ln\,8/{L_COPY}\,=\,{CE0:.4f}; adding: the constant 1, MSE 1/6). \dag: earlier version of the
script, which did not record some options of the later one (copy: cell and readout; ETTh1: head, RevIN and weight
decay; graphs: label rate).}}
\label{{tab:app-pilots-extra}}
\colortables
\small
\setlength{{\tabcolsep}}{{3.1pt}}
\begin{{tabular}}{{@{{}}>{{\bandL}}lcccccccccc>{{\bandR}}c@{{}}}}
\toprule
\rowcolor{{headbg}} & & & \multicolumn{{2}}{{c}}{{\our{{}}}} & \multicolumn{{6}}{{c}}{{Baselines}} & \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-11}}
\rowcolor{{headbg}} Task & Metric & Epochs & {' & '.join(h for _, h in COLS)} & Finished\\
\midrule
""" + '\n'.join(TEXROWS) + rf"""
\bottomrule
\end{{tabular}}
\end{{table}}

\textbf{{These pilots are single short runs with settings that were not tuned, and we report them for completeness.}} They
cover the copy and adding tasks \citep{{hochreiter1997lstm,arjovsky2016unitary}}, forecasting on ETTh1 and ETTh2
\citep{{zhou2021informer}}, and implicit graph layers \citep{{gu2020implicit}} on Cora and CiteSeer
\citep{{sen2008collective}} and on synthetic chains; their scripts are in \texttt{{experiments/pilots}} of the released code.
Each pilot used one step size for the constrained weight: {sci(LR_SEQ, exact=True)} on the copy, adding and forecasting
tasks, the step size of the Euclidean baselines in Section~\ref{{sec:exp-sequence}} and a tenth of that of \our{{}}, and
{sci(LR_G, exact=True)} on graphs. Projected Adam and spectral normalization bounded $\sigma_1(W)$ by
1\,$-$\,{sci(1 - CAP_PILOT, exact=True)} (graphs: $\kappa$ times this) instead of 1\,$-$\,{sci(1 - C, exact=True)}. In
{len(ONLY_T)} of the {len(DATA)} rows, the only variant of \our{{}} with a result is the one with parallel transport:
\our{{}} itself has results only on Cora and CiteSeer with 0.5\% of the nodes labelled, where its last saved evaluation
is at epoch {FRAME_LAST} of {FRAME_PLAN}, and on ETTh1\textsuperscript{{\dag}} neither variant has one. Of the {nstart} runs
in the table, {nres} left a result; the {nfin} that finished are all on graphs, and the copy, adding and forecasting runs saved
their last evaluation at epoch {seq_last[0]} to {seq_last[-1]} of {seq_plan[0]}. With $\kappa={KAPPA_P2:g}$, the weight of the
transport variant was at or above $\kappa$ at {EXC_CH} of {EXC_N} evaluations on the chains of length 50 and at {EXC_CORA} on
Cora, by at most a relative {sci(EXC_MAX)}; the cap $\mu_i\le{MU_CAP:g}$ of Appendix~\ref{{app:exp-methods}}, applied in
double precision, rules this out even after rounding to single precision, so these two runs did not use the released
implementation of the optimizer. In all other runs of projected Adam, spectral normalization, the fixed chart and the two
variants, $\sigma_1(W)$ stayed below the radius. With $\kappa={KAPPA_P6:g}$, the fixed-point solver of the implicit layer
used all {MAXIT} iterations it was allowed at {100 * SV_LO:.0f} to {100 * SV_HI:.0f}\% of the evaluations of every run on
the chains of length 100 and of both variants of \our{{}} on Cora and CiteSeer with 0.5\% of the nodes labelled,
against {100 * SB_LO:.0f} to {100 * SB_HI:.0f}\% for the baselines on Cora and CiteSeer. A pilot on identifying linear
systems from normal
and non-normal teachers left no result ({len(SYS_EMPTY)} of its {len(sys_logs)} runs left empty logs, and unconstrained
Adam with step size {sci(SYS_TB_LR, exact=True)} stopped when its weights became non-finite), and for a pilot on the DaISy
benchmarks of system identification there is a script but no log or result.

\textbf{{In no pilot was a variant of \our{{}} more accurate than the best baseline.}} On the copy task, only the
orthogonal RNN solved it, recalling {pct(c3o['val'])}\% of the test symbols at validation cross-entropy
{sci(c3o['vsel'])}. The other methods reached validation cross-entropies between {CP_VLO:.4f} and {CP_VHI:.4f}, against
{CE0:.4f} for a prediction that outputs blanks until the marker and then guesses among the eight symbols, and recalled
{pct(CP_ALO)}\% to {pct(CP_AHI)}\% of the test symbols, the transport variant {pct(c3t['val'])}\%; with the earlier version
of the script, no method, the orthogonal RNN included, got below {CE0:.4f}. On the adding task, every method with a
result had its lowest validation MSE within the first {max(sel_ep)} epochs, between {min(vb):.4f} and {max(vb):.4f}, above
the MSE of 1/6 that the constant prediction 1 has in expectation, and then overfitted: at epoch {LAST_A[0]} its training
MSE was {sci(min(trl))} to {sci(max(trl))} and its validation MSE {min(vl):.2f} to {max(vl):.2f}. On ETTh1 and ETTh2, the
transport variant had test MSE {mse(e1o)} and {mse(e2o)}, against {mse(e1p)} and {mse(e2p)} for projected Adam, the best
baseline on both; on ETTh1 it had the lowest validation MSE and the highest test MSE of the four methods. On graphs, it
was second on Cora with the public split ({pct(cora_t)}\% against {pct(cora_s)}\% for spectral normalization) and behind
the IGNN projection on the chains of length 50 and 100 ({pct(ch50_t)}\% and {pct(ch100_t)}\% against {pct(ch50_i)}\% and
{pct(ch100_i)}\%); that projection bounds the row sums of $|W|$ but not $\sigma_1(W)$, which reached
{IG_MAX['pilot2/chains_50']:.2f} and {IG_MAX['pilot6/chains100']:.2f} in these two runs. With 0.5\% of the nodes
labelled, the transport variant and \our{{}} reached {pct(c5['ours']['val'])}\% and {pct(c5['ours_noT']['val'])}\% on Cora,
against {pct(c5['chart']['val'])}\% for the fixed chart, and {pct(s5['ours']['val'])}\% and {pct(s5['ours_noT']['val'])}\% on
CiteSeer, against {pct(s5['ignn']['val'])}\% for the IGNN projection; up to epoch {E200c}, the last saved evaluation of
\our{{}}, the fixed chart led on both ({pct(subc['chart'])}\% and {pct(subs['chart'])}\%). Against the best of projected
Adam, spectral normalization and the fixed chart, which bound $\sigma_1(W)$, a variant of \our{{}} was ahead only on the
chains of length 50 ({pct(ch50_t)}\% against {pct(ch50_c)}\% for the fixed chart) and on CiteSeer
({pct(s5['ours_noT']['val'])}\% and {pct(s5['ours']['val'])}\% against {pct(s5['sn']['val'])}\% for spectral normalization;
projected Adam has no result there). On Cora and CiteSeer, the better variant of \our{{}} trailed the best baseline by
{GAP_LO:.2f} to {GAP_HI:.2f} points, within the differences between two pMNIST runs with identical settings (up to
{REP_TEST_MAX:.2f} points in test accuracy, Table~\ref{{tab:app-replicates}}). The pilots thus show no gain of \our{{}} on these tasks,
but they cannot rule one out: each used one untuned step size, {nstart - nfin} of the {nstart} runs stopped before the
planned epochs, and in {len(ONLY_T)} of the {len(DATA)} rows \our{{}} is represented only by its transport variant.
"""
open(OUT_M, 'w').write(methods_tex)
open(OUT_P, 'w').write(pilots_tex)

section('(12) NUMBERS OF THE SNIPPETS, IN ORDER (pilot table caption, pilot paragraphs 1 and 2, methods caption)')
print(f'  pilot caption: chance {pct(ACC0)}%; 1/6 = {MSE0:.4f}; 10 ln 8 / {L_COPY} = {CE0:.4f}')
print(f'  table group headers: step size {LR_SEQ:g} (memory tasks, forecasting), {LR_G:g} (graphs); 128 states (memory), '
      f'64 states, window 96, horizon 96 (forecasting); 128 channels, kappa 0.95 (pilot2) or 0.99 (pilot6) (graphs)')
print(f'  P1: step sizes {LR_SEQ:g} (copy, adding, ETT; Section 5: Euclidean baselines {LR_SEQ:g}, CorrelationAdam '
      f'{LR_SEQ * RATIO:g} = {RATIO:g} times larger: "a tenth"), {LR_G:g} (graphs); pilot clip 1 - {1 - CAP_PILOT:.0e} '
      f'instead of 1 - {1 - C:.0e}; rows in which the transport variant is the only variant with a result: '
      f'{len(ONLY_T)} of {len(DATA)}; CorrelationAdam (frame) on Cora and CiteSeer 0.5% labels: last saved epoch '
      f'{FRAME_LAST} of {FRAME_PLAN}; ETTh1 (dagger): neither variant; runs started {nstart}, with a result {nres}, '
      f'finished {nfin} (graphs only); copy/adding/ETT last saved at epoch {seq_last[0]} to {seq_last[-1]} of '
      f'{seq_plan[0]}; kappa = {KAPPA_P2:g}: transport variant at or above kappa at {EXC_CH} of {EXC_N} evaluations '
      f'(chains of length 50) and {EXC_CORA} of {EXC_N} (Cora, public split), by at most a relative {EXC_MAX:.2e} '
      f'({sci(EXC_MAX)}); cap mu <= {MU_CAP:g} in double precision: '
      f'sigma_1/radius <= 1 - {1 - BOUND_MAX:.2e} after rounding; kappa = {KAPPA_P6:g}: fixed-point solver at its limit '
      f'of {MAXIT} iterations at {100 * SV_LO:.0f} to {100 * SV_HI:.0f}% of the evaluations (every run on chains of '
      f'length 100, both variants on Cora and CiteSeer 0.5%), baselines on Cora and CiteSeer {100 * SB_LO:.0f} to '
      f'{100 * SB_HI:.0f}%; system identification: {len(SYS_EMPTY)} of '
      f'{len(sys_logs)} empty logs, unconstrained Adam {SYS_TB_LR:g} non-finite; DaISy: script, no log or result')
print(f'  P2: copy: orth {pct(c3o["val"])}% at validation CE {c3o["vsel"]:.3e} ({sci(c3o["vsel"])}); others '
      f'{CP_VLO:.4f} to {CP_VHI:.4f}; blanks-then-uniform prediction {CE0:.4f}; recalled {pct(CP_ALO)} to '
      f'{pct(CP_AHI)}%; transport {pct(c3t["val"])}%; earlier version: none below {CE0:.4f}')
print(f'  P2: adding: every method with a result ({len(dA["runs"])}; orth n/r) had its lowest validation MSE within the '
      f'first {max(sel_ep)} epochs, {min(vb):.4f} to {max(vb):.4f} '
      f'(1/6 = {MSE0:.4f}); epoch {LAST_A[0]}: training MSE {min(trl):.3g} to {max(trl):.3g} ({sci(min(trl))} to '
      f'{sci(max(trl))}), validation MSE {min(vl):.2f} to {max(vl):.2f}')
print(f"  P2: ETT: transport {mse(e1o)} and {mse(e2o)}; projected {mse(e1p)} and {mse(e2p)}")
print(f'  P2: graphs: Cora {pct(cora_t)} vs {pct(cora_s)}; chains 50 and 100: {pct(ch50_t)} and {pct(ch100_t)} vs '
      f'{pct(ch50_i)} and {pct(ch100_i)}; IGNN sigma_1 up to {IG_MAX["pilot2/chains_50"]:.2f} and '
      f'{IG_MAX["pilot6/chains100"]:.2f}; Cora 0.5%: {pct(c5["ours"]["val"])}, {pct(c5["ours_noT"]["val"])} vs '
      f'{pct(c5["chart"]["val"])}; CiteSeer 0.5%: {pct(s5["ours"]["val"])}, {pct(s5["ours_noT"]["val"])} vs '
      f'{pct(s5["ignn"]["val"])}; up to epoch {E200c}: chart {pct(subc["chart"])} and {pct(subs["chart"])}; ahead of '
      f'the sigma_1-bounding baselines only on chains 50 ({pct(ch50_t)} vs {pct(ch50_c)}) and CiteSeer '
      f'({pct(s5["ours_noT"]["val"])}, {pct(s5["ours"]["val"])} vs {pct(s5["sn"]["val"])}); test nodes '
      f'{NTEST["pilot2/cora"]}; standard errors {min(SES):.1f} to {max(SES):.1f}; gaps {GAP_LO:.2f} to {GAP_HI:.2f}')
print(f'  P2 (last sentence): runs that stopped before the planned epochs {nstart - nfin} of {nstart} (no result '
      f'{nstart - nres}, unfinished with a result {nres - nfin}); rows with only the transport variant {len(ONLY_T)} of '
      f'{len(DATA)}')
print(f'  methods text (Appendix app:exp-methods): c = 1 - 1e-6; chart runs on the five benchmarks reaching '
      f'sigma_1 >= 1: {N_CH_GE1} of {N_CH} '
      f'(step sizes {sorted(CH5["lrs"])}), up to 1 + {CHART_EXC:.2e} ({sci(CHART_EXC)}); mu_max = {MU_CAP:g}; '
      f'artanh c = {math.atanh(C):.4f}; IGNN sigma_1 up to {IG_ALL:.4f} in the pilots')

section('(13) THE GENERATED SNIPPETS')
print(f'---- {os.path.relpath(OUT_P, ROOT)}\n{pilots_tex}\n---- {os.path.relpath(OUT_M, ROOT)}\n{methods_tex}')
