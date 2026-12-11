<div align="center">
  <h1>CorrelationAdam: Optimizing Long-Memory Models in the Geometry of Canonical Correlations</h1>
  <p align="center">
    <a href="#-citation"><img alt="Paper: ICML 2027 (under review)" src="https://img.shields.io/badge/Paper-ICML%202027%20(under%20review)-4B6EAF.svg"></a>
    <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.x" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg"></a>
  </p>
  <p>Official code for CorrelationAdam, an Adam-type optimizer that keeps weight matrices strictly contractive by moving in the geometry of canonical correlations.</p>
  <p align="center">
    <a href="#-at-a-glance"><b>At a Glance</b></a> &nbsp;·&nbsp;
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-experiments"><b>Reproducing Experiments</b></a> &nbsp;·&nbsp;
    <a href="#-tests"><b>Tests</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Long memories need singular values close to one, where a projected or normalized Euclidean step can change a
> memory timescale by an arbitrary factor. CorrelationAdam runs Adam in the invariant geometry of the strict
> contractions, the matrix ball, whose boundary is infinitely far away: every iterate stays contractive for any step
> size, and a step of length $`h`$ changes every memory timescale by at most a factor $`e^{2h}`$.

<p align="center">
  <img src="assets/correlationadam_overview.png" width="100%" alt="One CorrelationAdam iteration: the contractive weight and its square-root factors, the chart gradient, the Möbius-frame moments, an exact geodesic step at the origin and Möbius addition back to the current point; below, why the matrix-ball geometry is used, the Möbius frame, and the guarantees proved in the paper">
</p>
<p align="center"><sub><b>One CorrelationAdam iteration.</b> Top: from the current contractive weight and its square-root factors to the chart gradient (1), the Möbius-frame moments (2), the exact geodesic step at the origin (3) and Möbius addition back to the current point (4). Bottom: why this geometry, the Möbius frame that carries the first moment, and the guarantees proved in the paper.</sub></p>

## 📌 At a Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Train weights that must stay strict contractions, $`\lVert W\rVert_2\lt 1`$ (recurrent networks, state-space models, implicit layers), when long memories need singular values close to one. |
| **Method** | CorrelationAdam: Adam in the Möbius chart of the current iterate, with the first moment in a path-independent Möbius frame, a scalar second moment, an exact geodesic step and Möbius addition back to the current point. |
| **Guarantees** | Every iterate is strictly contractive for any step size; a step of length $`h`$ changes every timescale by at most a factor $`e^{2h}`$; sign descent learns a memory $`\tau`$ in $`O(\log\tau)`$ steps, where projected sign descent with a constant step needs $`\Omega(\tau)`$; with a horizon-dependent $`\beta_2`$ the stationarity rate is $`O(T^{-1/2})`$. |
| **Evidence** | Teacher recurrences with real modes and memories of 3000 steps learned to double precision, where projection fails at 100; 14–62% fewer test errors than the best constraint-handling baseline on five long-sequence benchmarks, with accuracy gains above 3 points on four. |
| **Cost** | Two thin SVDs per step: 2.7 ms for a $`128\times128`$ weight on one CPU thread, about twice projected Adam. |
| **Fast check** | `python -m pytest tests -q` (18 tests, a few seconds on a CPU) |
| **Paper-scale runs** | `bash scripts/run_teacher.sh`, `bash scripts/run_pixel.sh`, `bash scripts/run_ucr.sh`; every figure and table from the stored results with `bash scripts/make_figures.sh` |

## 🧩 Method

<p align="center">
  <img src="assets/correlationadam_intuition.png" width="86%" alt="Two disks: the contractions in Euclidean coordinates, where the timescale rings crowd at the wall and a fixed step overshoots it, and the same set in memory coordinates, where the rings are nearly evenly spaced, the wall is infinitely far and equal geodesic steps move from ring to ring">
</p>
<p align="center"><sub><b>Left:</b> in Euclidean coordinates the rings of the timescales τ = 10, 10², 10³ crowd against the wall ‖W‖₂ = 1 (radii schematic), and a step of fixed size overshoots it and is projected back. <b>Right:</b> in memory coordinates μ = artanh σ, the geometry of the matrix ball, the rings are nearly evenly spaced, the wall is infinitely far away, and a geodesic step of length δ changes every timescale by at most a factor e<sup>2δ</sup>.</sub></p>

The strict contractions form the **matrix ball** $`\mathcal B=\{W\in\mathbb R^{m\times n}:\lVert W\rVert_2\lt 1\}`$, a Riemannian
symmetric space. With $`P=I-WW^\top`$ and $`Q=I-W^\top W`$, its invariant metric and the matrix Möbius addition are

```math
g_W(X,Y)=\mathrm{tr}\big(P^{-1}XQ^{-1}Y^\top\big),\qquad
W\oplus Z=W+P^{1/2}Z\,(I+W^\top Z)^{-1}Q^{1/2}.
```

Distances from the origin are measured in **memory coordinates**, half the logarithms of the symmetric timescales,

```math
\mu_i(W)=\mathrm{artanh}\,\sigma_i(W)=\tfrac12\log\tilde\tau_i,\qquad
\tilde\tau_i=\frac{1+\sigma_i}{1-\sigma_i},\qquad
d(0,W)=\lVert\mu(W)\rVert_2,
```

so the wall $`\lVert W\rVert_2=1`$ lies at infinite distance. **Statistically**, $`W`$ lies in the ball exactly when it is
the cross-correlation matrix of a whitened Gaussian pair with a nondegenerate joint law: its singular values are the
canonical correlations of the pair, $`\mu_i`$ is Fisher's $`z`$-transform of the $`i`$-th one, and with $`M`$ samples the
Cramér–Rao covariance of the memory coordinates is $`M^{-1}I`$. For a linear recurrence, $`\mu_i`$ grows like half the
logarithm of a memory timescale.

One CorrelationAdam step for a weight with Euclidean gradient $`G_t`$, constraint radius $`\rho`$ and
$`\hat W_t=W_t/\rho`$ (with $`P_t,Q_t`$ computed from $`\hat W_t`$, and $`N=mn`$) reads, with the steps numbered as in the figure at the top,

```math
\begin{aligned}
\xi_t &= \rho\,P_t^{1/2}\,G_t\,Q_t^{1/2} &&\text{(1) chart gradient}
\\ m_t &= \beta_1 m_{t-1}+(1-\beta_1)\,\xi_t &&\text{(2) moments}
\\ v_t &= \beta_2 v_{t-1}+(1-\beta_2)\,\lVert\xi_t\rVert_F^2/N
\\ u_t &= \hat m_t\big/\big(\sqrt{\hat v_t}+\epsilon\big)=U\Sigma V^\top
\\ Z_t &= \mathrm{Exp}_0(-\eta_t\,u_t)=-U\tanh(\eta_t\Sigma)\,V^\top &&\text{(3) geodesic step}
\\ \hat W_{t+1} &= \hat W_t\oplus Z_t,\qquad W_{t+1}=\rho\,\hat W_{t+1} &&\text{(4) Möbius addition}
\end{aligned}
```

The step is a geodesic of length exactly $`h_t=\eta_t\lVert u_t\rVert_F`$ in the invariant metric. Because the wall is
infinitely far away, every iterate stays inside the ball, and because the memory coordinates are 1-Lipschitz, every
timescale changes by a bounded factor:

```math
\lVert W_{t+1}\rVert_2\lt \rho,\qquad
e^{-2h_t}\le\frac{\tilde\tau_i(\hat W_{t+1})}{\tilde\tau_i(\hat W_t)}\le e^{2h_t}
\quad\text{for every } i .
```

The first moment is kept in the Möbius frame $`\Theta_{A\to B}(X)=P_B^{1/2}P_A^{-1/2}XQ_A^{-1/2}Q_B^{1/2}`$, which is
isometric, rotation equivariant and path independent ($`\Theta_{B\to C}\circ\Theta_{A\to B}=\Theta_{A\to C}`$), so the
momentum gathered along a slow mode keeps pointing along it; a parallel-transport variant is available with
`transport=True`. A step costs two thin SVDs, $`O(Np)`$ operations with $`p=\min(m,n)`$. The small matrix computations
run in float64 on a master copy of the weight, and a cap $`\mu_i\le 7`$ on the memory coordinates (`mu_max`) keeps
the stored weight strictly contractive in single precision.

## 📦 Repository Scope

- `src/mbopt/`: the installable package: CorrelationAdam, the geometry of the matrix ball (square-root factors,
  $`\mathrm{Exp}_0`$ and $`\mathrm{Log}_0`$, Möbius chart and addition, invariant distance), a Riemannian heavy-ball
  method and the constraint-handling baselines (projection, spectral normalization, fixed exponential chart).
- `experiments/`: the training and evaluation scripts behind the results of the paper, the simulations and numerical
  checks of the theory, and the per-step cost benchmark.
- `scripts/`: shell entry points for every experiment family and for all figures and tables.
- `figures/`: the plotting and table scripts (output in `figures/out/`, not tracked) and the scripts of the two
  README figures.
- `results/`: the raw results of the runs reported in the paper. Each JSON file stores the arguments, the validation
  and test curves and the best-validation epoch of a run, and the runs of unconstrained Adam keep their training
  logs, which record where they diverged; every figure and table can be regenerated without training.
- `tests/`: fast checks of the geometry and of the optimizer.

Datasets, checkpoints and new runs (`data/`, `runs/`) are not tracked.

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_ball_optimization.git
cd manifold_ball_optimization

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .                  # the optimizer: torch and numpy
python -m pip install -r requirements.txt   # experiments, figures and tests
```

Requires Python 3.9+ and PyTorch 2.x; `pip install -e .` alone is enough for the optimizer and the Quick Start.
Figure 1 (`figures/fig_method.py`, also the overview at the top) sets its text with LaTeX and needs TeX with
dvipng; the other figures use matplotlib's own fonts. Data for the experiments:

- **MNIST, Fashion-MNIST, CIFAR-10** are downloaded by torchvision into `data/` on first use.
- **UWave** (`UWaveGestureLibraryAll` from the UCR time-series archive): place `UWaveGestureLibraryAll_TRAIN.txt` and
  `UWaveGestureLibraryAll_TEST.txt` (whitespace separated, class label in the first column) in
  `data/ucr/UWaveGestureLibraryAll/`.
- The teacher recurrences and the numerical checks need no data.

## 🚀 Quick Start

CorrelationAdam is a drop-in `torch.optim.Optimizer` for the constrained matrices; train all other parameters with any
optimizer. The snippet below identifies a teacher recurrence with memories of up to 316 steps (a few seconds on a CPU):

```python
import torch
from mbopt import CorrelationAdam

n, T = 16, 64

# teacher: a stable linear recurrence with memories from 3 to 316 steps
Q, _ = torch.linalg.qr(torch.randn(n, n))
W_star = Q @ torch.diag(1 - 1 / torch.logspace(0.5, 2.5, n)) @ Q.T


def run(W, x):  # all states of h_{t+1} = W h_t + x_t
    h, hs = torch.zeros(x.shape[0], n), []
    for t in range(x.shape[1]):
        h = h @ W.T + x[:, t]
        hs.append(h)
    return torch.stack(hs, 1)


W = torch.nn.Parameter(0.5 * torch.eye(n))  # student, starts inside the ball
opt = CorrelationAdam([W], lr=1e-2)         # Möbius frame, scalar second moment

for step in range(1000):
    x = torch.randn(32, T, n)
    loss = ((run(W, x) - run(W_star, x)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()                              # every iterate keeps ||W||_2 < 1

s = torch.linalg.matrix_norm(W.detach(), 2).item()  # largest singular value
tau = 1 / (1 - s)                                   # its memory, in steps
print(f"loss {loss.item():.1e}, ||W||_2 = {s:.5f}, longest memory {tau:.0f} steps")
# loss 2.5e-13, ||W||_2 = 0.99684, longest memory 316 steps  (the loss varies slightly)
```

Main options: `radius` (the constraint $`\lVert W\rVert_2\lt \rho`$), `transport=True` (parallel-transported first moment),
`second='elem'` (entrywise second moment), `mu_max` (cap on the memory coordinates, `None` to disable) and
`compute_device` (for example `torch.device('cpu')` to keep the small SVDs off the GPU, as in the paper). The geometry
is available as functions in `mbopt.ball`: `exp0`, `log0`, `mobius_add`, `mobius_chart`, `distance`, `radius0` and
`svd_parts`.

## 🧪 Reproducing Experiments

All commands run from the repository root. The shell scripts set `PYTHONPATH=src`, use `$PYTHON` (default `python`),
write new runs to `runs/`, and skip runs that have already finished.

| Paper result | Command | Compute |
| :-- | :-- | :-- |
| Numerical checks of the theory (Figure 2, appendix table of checks) and the per-step cost | `bash scripts/run_theory.sh` | CPU, minutes |
| Teacher recurrences (Figure 3, appendix teacher figures and tables) | `JOBS=16 bash scripts/run_teacher.sh` | 630 CPU runs of 2000 steps |
| Pixel-level MNIST, Fashion-MNIST, CIFAR-10 (Table 2, Figures 4 and 5) | `GPUS=0,1 bash scripts/run_pixel.sh` | GPU, 2000 epochs per run |
| UWave (Table 2, Figures 4 and 5) | `JOBS=12 bash scripts/run_ucr.sh` | CPU, 2000 epochs per run |
| Step-size pilot on permuted MNIST (appendix) | `bash scripts/run_stepsize_pilot.sh` | GPU, 200 epochs per run |
| Every figure and table from the stored results | `bash scripts/make_figures.sh` | CPU, about a minute |

`make_figures.sh` writes the figures to `figures/out/`, the LaTeX tables to `figures/out/tables/` and the printed
output of every script, including the numbers quoted in the paper and the checks of its claims, to
`figures/out/logs/`. To rebuild them from your own runs instead of `results/`, set `MBOPT_RESULTS=runs`. The two README
figures are redrawn with `python figures/readme_overview.py` and `python figures/readme_intuition.py`.

Method keys used by the scripts and in `results/`:

| Key | Method |
| :-- | :-- |
| `ours_noT` | **CorrelationAdam** as in the paper (Möbius frame, scalar second moment) |
| `ours`, `ours_elem` | variants: parallel-transported first moment; the same with an entrywise second moment |
| `proj` | projected Adam (singular values clipped after each step) |
| `sn` | spectral normalization, $`W=V\min(1,c/\sigma_1(V))`$ |
| `chart`, `chart_cap` | fixed exponential chart $`W=\mathrm{Exp}_0(V)`$ trained with Adam; the same with the cap of CorrelationAdam |
| `adam` | unconstrained Adam |

Settings of the paper: step size $`10^{-2}`$ for CorrelationAdam and $`10^{-3}`$ for the Euclidean baselines, chosen in
the step-size pilot; the fixed chart is run at $`10^{-3}`$, $`3\cdot10^{-3}`$ and $`10^{-2}`$ and the run with the best
validation accuracy is kept; all other parameters use AdamW with step $`10^{-3}`$.

### Expected results

Test accuracy (%) at the epoch with the best validation accuracy, one run of 2000 epochs per method and benchmark;
every method trains the same recurrent layer (128 states for the pixel tasks, 64 for UWave).

| Method | sMNIST | pMNIST | pFMNIST | sCIFAR | UWave |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Unconstrained Adam | diverged | 89.98 | 79.00 | diverged | diverged |
| Projected Adam | 41.38 | 90.91 | 79.28 | 25.50 | 52.68 |
| Spectral normalization | 42.41 | 87.67 | 77.85 | 25.39 | 59.69 |
| Fixed exponential chart (best baseline) | 83.04 | 93.25 | 79.71 | 27.21 | 65.52 |
| **CorrelationAdam** | **93.51** | **94.51** | **82.82** | **37.53** | **77.69** |
| *Fewer test errors than the best baseline* | *62%* | *19%*&#8224; | *15%* | *14%* | *35%* |

&#8224; within run-to-run variation. *diverged*: non-finite weights within 100 epochs.

**Teacher recurrences** with real modes (exact population loss; lowest relative error over the last 20 of 2000 steps,
each method at its best step size):

| Longest memory $`\tau_\star`$ | 10 | 100 | 1000 | 3000 |
| :-- | :-: | :-: | :-: | :-: |
| Projected Adam | $`3\cdot10^{-16}`$ | 0.11 | 0.94 | 0.97 |
| Spectral normalization | $`4\cdot10^{-16}`$ | 0.11 | 0.62 | 0.61 |
| Fixed exponential chart | $`2\cdot10^{-7}`$ | $`2\cdot10^{-5}`$ | 0.06 | 0.49 |
| **CorrelationAdam** | $`\mathbf{4\cdot10^{-17}}`$ | $`\mathbf{5\cdot10^{-16}}`$ | $`\mathbf{1\cdot10^{-14}}`$ | $`\mathbf{3\cdot10^{-14}}`$ |

## ✅ Tests

```bash
python -m pytest tests -q
```

The 18 tests check that

- one step $`\hat W\oplus\mathrm{Exp}_0(-u)`$ is a geodesic of length $`\lVert u\rVert_F`$, and the Möbius chart recovers the step;
- a step of length $`\delta`$ moves every memory coordinate by at most $`\delta`$, so every timescale changes by at most a factor $`e^{2\delta}`$, also along an optimizer run;
- the memory coordinates are 1-Lipschitz and the wall $`\lVert W\rVert_2=1`$ is at infinite distance;
- every iterate stays strictly inside the ball under a loss that pulls it outside with a large step size, in float32 and float64 and for two radii;
- the Möbius frame is path independent, isometric and rotation equivariant;
- on a rotation-invariant loss, CorrelationAdam reduces to Adam with a scalar second moment on the memory coordinates;
- the fixed-chart baseline $`W=\mathrm{Exp}_0(V)`$ has a correct backward pass.

## 📁 Repository Structure

```text
.
├── src/mbopt/
│   ├── ball.py                 Exp_0, Log_0, Möbius chart and addition, distance
│   └── optim.py                CorrelationAdam, Riemannian heavy ball, baselines
├── experiments/
│   ├── run_teacher.py          teacher recurrences (population loss in teacher_pop.py)
│   ├── run_smnist.py           pixel-level MNIST, Fashion-MNIST, CIFAR-10
│   ├── run_ucr.py              UCR time series
│   ├── theory_sims.py          simulations behind Figure 2 (no training)
│   ├── theory_checks.py        numerical checks of the theory (no training)
│   ├── cost_bench.py           per-step cost of every method
│   └── jobqueue.py             small GPU job queue
├── scripts/
│   ├── run_theory.sh  run_teacher.sh  run_pixel.sh  run_ucr.sh  run_stepsize_pilot.sh
│   └── make_figures.sh         every figure and table from results/
├── figures/
│   ├── fig_*.py                figures (fig_method.py draws Figure 1)
│   ├── make_*.py               tables
│   ├── claims_check.py         checks the statements on the experiments
│   ├── readme_overview.py      assets/correlationadam_overview.png
│   ├── readme_intuition.py     assets/correlationadam_intuition.png
│   └── paths.py  style.py      input and output folders (MBOPT_RESULTS); plot style
├── results/
│   ├── teacher/  seq/  ucr/  stepsize_pilot/
│   └── theory_sims.json  theory_checks.json  cost_bench.json
├── tests/
├── assets/
├── CITATION.cff
├── pyproject.toml
└── requirements.txt
```

## 📝 Citation

```bibtex
@misc{anonymous2027correlationadam,
  title  = {CorrelationAdam: Optimizing Long-Memory Models
            in the Geometry of Canonical Correlations},
  author = {Anonymous Authors},
  year   = {2027},
  note   = {Under review at ICML 2027}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
