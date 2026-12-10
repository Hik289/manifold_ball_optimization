"""Write the main results table and number macros used in the text, from the raw JSON results.
Each method uses its step size with the best validation accuracy; test accuracy at the best validation epoch."""
import json, glob, math
SEQ = [('smnist', 'sMNIST', 'SM'), ('psmnist', 'pMNIST', 'PM'), ('psfmnist', 'pFMNIST', 'PF'), ('scifar', 'sCIFAR', 'SC')]
UCR = [('UWaveGestureLibraryAll', 'UWave', 'UW')]
METHODS = [('adam', 'Unconstrained Adam', 'Adam'), ('proj', 'Projected Adam', 'Proj'), ('sn', 'Spectral normalization', 'SN'),
           ('chart', 'Fixed exponential chart', 'Chart'), ('ours_noT', '\\our{} (ours)', 'Ours')]
import os
from paths import results_path, TABLES
def diverged(group, task, method):
    # a run whose weights became non-finite stops with a LinAlgError before writing its JSON
    f = results_path(group, f'{task}_{method}_1e-3.log')
    return os.path.exists(f) and 'non-finite' in open(f).read()
def best_run(group, task, method):
    # only finished 2000-epoch runs count; test accuracy rounded to the two decimals that are printed
    best = None
    for f in glob.glob(results_path(group, f'{task}_{method}_[0-9]*.json')):
        r = json.load(open(f)); b = r['best']
        if 'test_acc' not in b or not r.get('done', False): continue
        if best is None or b['val'] > best[0]: best = (b['val'], round(100 * b['test_acc'], 2), True)
    return best
cols = [('seq',) + c for c in SEQ] + [('ucr',) + c for c in UCR]
vals = {(c[1], m): best_run(c[0], c[1], m) for c in cols for m, _, _ in METHODS}
avail = [c for c in cols if vals[(c[1], 'ours_noT')] is not None and any(vals[(c[1], m)] for m, _, _ in METHODS[:-1])]
macros, rows = [], []
for m, name, tag in METHODS:
    cells = []
    for c in avail:
        v = vals[(c[1], m)]
        if v is None and diverged(c[0], c[1], m): cells.append('\\textit{diverged}'); continue
        if v is None: cells.append('\\textit{running}'); continue
        allv = [vals[(c[1], mm)][1] for mm, _, _ in METHODS if vals[(c[1], mm)]]
        s = f'{v[1]:.2f}'
        if abs(v[1] - max(allv)) < 1e-9: s = f'\\textbf{{{s}}}'
        cells.append(s)
        macros.append(f'\\newcommand{{\\R{c[3]}{tag}}}{{{v[1]:.2f}}}')
    pre = '\\rowcolor{oursbg}' if m == 'ours_noT' else '\\rowcolor{otherbg}'
    rows.append(f'{pre} {name} & ' + ' & '.join(cells) + '\\\\')
THRESH = 3.0   # accuracy points: a single-run margin above this counts as a gain (the pMNIST replicates differ by up to 2.90)
red, nbig = [], 0
for c in avail:
    o = vals[(c[1], 'ours_noT')][1]; b = max(vals[(c[1], mm)][1] for mm, _, _ in METHODS[:-1] if vals[(c[1], mm)])
    r = 100 * ((100 - b) - (100 - o)) / (100 - b)
    nbig += (o - b) > THRESH
    red.append(f'\\gainval{{{r:.0f}\\%}}' if o - b > THRESH else f'{{\\color{{gray}}{r:.0f}\\%$^\\dagger$}}')
    macros.append(f'\\newcommand{{\\Red{c[3]}}}{{{r:.0f}}}')
    macros.append(f'\\newcommand{{\\Gain{c[3]}}}{{{o - b:.2f}}}')
rows.append('\\rowcolor{oursbg} \\emph{Fewer test errors than the best baseline} & ' + ' & '.join(red) + '\\\\')
reds = [round(100 * ((100 - max(vals[(c[1], mm)][1] for mm, _, _ in METHODS[:-1] if vals[(c[1], mm)])) - (100 - vals[(c[1], 'ours_noT')][1]))
              / (100 - max(vals[(c[1], mm)][1] for mm, _, _ in METHODS[:-1] if vals[(c[1], mm)]))) for c in avail]
macros.append(f'\\newcommand{{\\RedMin}}{{{min(reds)}}}')
macros.append(f'\\newcommand{{\\RedMax}}{{{max(reds)}}}')
LONG = {'pMNIST': 'permuted', 'sMNIST': 'sequential', 'pFMNIST': 'permuted Fashion-MNIST', 'sCIFAR': 'sequential CIFAR-10',
        'UWave': 'the UWave series'}
names = [c[2] for c in avail]
parts = []
mn = [n for n in names if n in ('pMNIST', 'sMNIST')]
if mn: parts.append(' and '.join(LONG[n] for n in mn) + ' pixel MNIST')
parts += [LONG[n] for n in names if n not in ('pMNIST', 'sMNIST')]
bench = ', '.join(parts[:-1]) + ' and ' + parts[-1] if len(parts) > 1 else parts[0]
macros.append(f'\\newcommand{{\\BenchList}}{{{bench}}}')
WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven']
chart_best = sum(1 for c in avail if vals[(c[1], 'chart')] and vals[(c[1], 'chart')][1] >= max(vals[(c[1], mm)][1] for mm, _, _ in METHODS[:-1] if vals[(c[1], mm)]) - 1e-9)
macros.append(f'\\newcommand{{\\NumBench}}{{{WORDS[len(avail)]}}}')
macros.append(f'\\newcommand{{\\NumBigGain}}{{{WORDS[nbig]}}}')
macros.append(f'\\newcommand{{\\ChartBest}}{{{("all " + WORDS[len(avail)] + " benchmarks") if chart_best == len(avail) else (WORDS[chart_best] + " of the " + WORDS[len(avail)] + " benchmarks")}}}')
for c in cols:
    if c not in avail:   # keep the text compilable while runs are still missing
        macros.append(f'\\newcommand{{\\Red{c[3]}}}{{??}}')
        macros.append(f'\\newcommand{{\\Gain{c[3]}}}{{??}}')
open(os.path.join(TABLES, 'results_table_rows.tex'), 'w').write('\n'.join(rows) + '\n')
open(os.path.join(TABLES, 'results_macros.tex'), 'w').write('\n'.join(macros) + '\n')
open(os.path.join(TABLES, 'results_table_cols.tex'), 'w').write(' & '.join(c[2] for c in avail) + '\n')
print('columns:', [c[2] for c in avail]); print('\n'.join(rows))
