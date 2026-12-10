"""Appendix table: the step-size pilot on permuted MNIST (results/stepsize_pilot). For every method and step size: the
last evaluated epoch, the best validation accuracy and its epoch, and the validation accuracy at epochs 50 and 100 when
the run got there (Appendix app:res-pilot). Writes the table rows to figures/out/tables/appx_nonnormal_pilot_rows.tex
(in the paper they sit inline in the table, because an \\input at the start of a table row breaks \\rowcolor) and
prints every number used in the text and caption."""
import glob, json, math, os
from style import NAME
from paths import ROOT, results_path, TABLES

OUT = os.path.join(TABLES, 'appx_nonnormal_pilot_rows.tex')
AT = (50, 100)                    # epochs at which the pilot compared step sizes (Appendix app:exp-sequence)
# data key -> label; 'ours' is the variant with parallel transport, 'ours_elem' adds the entrywise second moment,
# 'ours_noT' is CorrelationAdam; variant labels as in Table tab:ablation and Figure fig:teacher-ablation
METHODS = [('proj', NAME['proj']), ('sn', NAME['sn']), ('chart', NAME['chart']), ('orth', NAME['orth']),
           ('ours', 'Parallel transport'), ('ours_elem', 'Transport + entrywise moment'), ('ours_noT', '\\our{}')]


def lr_tex(lr):
    e = int(math.floor(math.log10(lr) + 1e-9)); c = lr / 10 ** e
    return f'$10^{{{e}}}$' if abs(c - 1) < 1e-9 else f'${c:g}{{\\cdot}}10^{{{e}}}$'


def acc(v, bold=False):
    s = f'{v:.2f}'
    return f'$\\mathbf{{{s}}}$' if bold else f'${s}$'


runs = {}
for f in sorted(glob.glob(results_path('stepsize_pilot', '*.json'))):
    r = json.load(open(f)); a = r['args']; log = r['log']
    assert a['task'] == 'psmnist'
    va = {x['epoch']: 100 * x['val_acc'] for x in log}
    # the stored best is the highest logged validation accuracy (first epoch on ties)
    top = max(va.values()); first = min(e for e, v in va.items() if v == top)
    assert abs(100 * r['best']['val'] - top) < 1e-9 and r['best']['epoch'] == first, f
    runs.setdefault(a['method'], []).append(dict(
        lr=a['lr'], last=log[-1]['epoch'], planned=a['epochs'], every=a['eval_every'], done=bool(r.get('done')),
        best=100 * r['best']['val'], best_ep=r['best']['epoch'], at={e: va.get(e) for e in AT}, file=os.path.basename(f)))
unknown = set(runs) - {m for m, _ in METHODS}
assert not unknown, unknown

rows, shade = [], 0
for m, name in METHODS:
    rs = sorted(runs.get(m, []), key=lambda d: d['lr'])
    if not rs: continue
    # bold: the best step size of the method at an epoch that at least two of its runs reached
    win = {}
    for e in AT:
        vs = [d['at'][e] for d in rs if d['at'][e] is not None]
        win[e] = max(vs) if len(vs) > 1 else None
    if m == 'ours_noT': pre = '\\rowcolor{oursbg}'
    else: pre = '\\rowcolor{zebrabg}' if shade % 2 else '\\rowcolor{otherbg}'; shade += 1
    for i, d in enumerate(rs):
        lab = (f'\\multirow{{-{len(rs)}}}{{*}}{{{name}}}' if len(rs) > 1 else name) if i == len(rs) - 1 else ''
        cells = [lab, lr_tex(d['lr']), f"${d['last']}$", acc(d['best']), f"${d['best_ep']}$"]
        cells += [acc(d['at'][e], win[e] is not None and abs(d['at'][e] - win[e]) < 1e-9) if d['at'][e] is not None
                  else '--' for e in AT]
        rows.append(f'{pre} ' + ' & '.join(cells) + '\\\\')
open(OUT, 'w').write('\n'.join(rows) + '\n')

# ---- every number of the table, caption and text
allr = [d for rs in runs.values() for d in rs]
print(f'{len(allr)} pilot runs on pMNIST; planned epochs {sorted(set(d["planned"] for d in allr))}; '
      f'evaluated every {sorted(set(d["every"] for d in allr))} epochs; finished (done) {sum(d["done"] for d in allr)}; '
      f'last evaluated epochs {sorted(set(d["last"] for d in allr))}')
print(f'runs ending before the planned {allr[0]["planned"]} epochs: {sum(d["last"] < d["planned"] for d in allr)} '
      f'(after {sorted(set(d["last"] for d in allr if d["last"] < d["planned"]))} epochs)')
print('methods without a pilot run:', [k for k in ['adam', 'proj', 'sn', 'chart', 'ours_noT'] if k not in runs])
print(f'\n{"method":<30}{"lr":>8}{"epochs":>8}{"done":>6}{"best":>8}{"@ep":>5}' + ''.join(f'{"ep" + str(e):>8}' for e in AT))
for m, name in METHODS:
    for d in sorted(runs.get(m, []), key=lambda d: d['lr']):
        print(f'{name:<30}{d["lr"]:>8g}{d["last"]:>8}{str(d["done"]):>6}{d["best"]:>8.2f}{d["best_ep"]:>5}' +
              ''.join(f'{d["at"][e]:>8.2f}' if d['at'][e] is not None else f'{"--":>8}' for e in AT))

print('\nwhich step size is ahead at each comparison epoch (runs that reached it):')
for m, name in METHODS:
    rs = runs.get(m, [])
    for e in AT:
        vs = sorted([(d['at'][e], d['lr']) for d in rs if d['at'][e] is not None], reverse=True)
        if len(vs) > 1:
            print(f'  {name:<30} epoch {e:>3}: ' + ', '.join(f'{lr:g} -> {v:.2f}' for v, lr in vs) +
                  f'   (lead {vs[0][0] - vs[1][0]:.2f} points)')
    if len(rs) > 1:
        bs = sorted([(d['best'], d['lr'], d['last']) for d in rs], reverse=True)
        print(f'  {name:<30} best over run: ' + ', '.join(f'{lr:g} -> {v:.2f} (of {n} epochs)' for v, lr, n in bs))

# best validation accuracy up to a common epoch, for the claim "compared after the same number of epochs"
print('\nbest validation accuracy up to the last epoch that all runs of a method reached:')
for m, name in METHODS:
    rs = runs.get(m, [])
    if len(rs) < 2: continue
    common = min(d['last'] for d in rs)
    for d in sorted(rs, key=lambda d: d['lr']):
        log = json.load(open(results_path('stepsize_pilot', d['file'])))['log']
        b = max((100 * x['val_acc'], -x['epoch']) for x in log if x['epoch'] <= common)
        print(f'  {name:<30} lr {d["lr"]:g}: {b[0]:.2f} at epoch {-b[1]} (up to epoch {common})')

# step sizes of the 2000-epoch pMNIST runs, for comparison with the pilot
print('\nstep sizes of the 2000-epoch pMNIST runs (results/seq), finished runs only:')
for m, name in METHODS + [('adam', NAME['adam'])]:
    lrs = sorted(json.load(open(f))['args']['lr'] for f in glob.glob(results_path('seq', f'psmnist_{m}_[0-9]*.json'))
                 if json.load(open(f)).get('done'))
    print(f'  {name:<30} {lrs}')
print('\nwrote', os.path.relpath(OUT, ROOT))
