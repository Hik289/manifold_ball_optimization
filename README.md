<div align="center">
  <h1>MöbiusAdam: Adaptive Optimization on the Matrix Ball for Long-Memory Models</h1>
  <p align="center">
    <a href="#-citation"><img alt="Paper: ICML 2027 (under review)" src="https://img.shields.io/badge/Paper-ICML%202027%20(under%20review)-4B6EAF.svg"></a>
    <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
    <a href="https://pytorch.org"><img alt="PyTorch 2.x" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg"></a>
  </p>
  <p>Official code for MöbiusAdam, an Adam-type optimizer that keeps weight matrices strictly contractive by moving along the geometry of the matrix ball.</p>
  <p align="center">
    <a href="#-at-a-glance"><b>At a Glance</b></a> &nbsp;·&nbsp;
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-experiments"><b>Reproducing Experiments</b></a> &nbsp;·&nbsp;
    <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Long memories push contractive weights toward the wall $`\lVert W\rVert_2=1`$, where a projected or
> normalized Euclidean step can change a memory timescale by an arbitrary factor. MöbiusAdam runs Adam in
> the Möbius chart of the current iterate and moves along exact geodesics of the matrix ball, where the wall
> is infinitely far away: every iterate stays strictly contractive for any step size, and a step of length
> $`\delta`$ changes every memory timescale by at most a factor $`e^{2\delta}`$.

<p align="center">
  <img src="assets/mobiusadam_intuition.png" width="88%" alt="Two disks: the set of contractions in Euclidean coordinates, with timescale rings crowded at the wall, and the same set as the matrix ball, with nearly equally spaced rings and geodesic steps">
</p>
<p align="center"><sub><b>(a)</b> In Euclidean coordinates the rings of timescales τ = 10, 10², 10³ crowd against the wall ‖W‖₂ = 1, and a fixed-size step overshoots and is projected back. <b>(b)</b> In the geometry of the matrix ball used by MöbiusAdam the wall is infinitely far away, the rings are nearly equally spaced, and a geodesic step of length δ changes every timescale by at most a factor e<sup>2δ</sup>.</sub></p>

## 📌 At a Glance

| Question | Answer |
| :-- | :-- |
| **Problem** | Train weights that must stay strict contractions, $`\lVert W\rVert_2\lt 1`$ (stable linear recurrences, state-space layers, implicit layers), when long memories need singular values close to one. |
| **Method** | MöbiusAdam: Adam in the Möbius chart of the current iterate, first moment in a path-independent Möbius frame, a scalar second moment, an exact geodesic step, and Möbius addition back to the current point. |
| **Guarantees** | Every iterate is strictly contractive for any step size; a step of length $`\delta`$ changes every memory timescale by a factor in $`[e^{-2\delta},e^{2\delta}]`$; the wall lies at infinite invariant distance. |
| **Evidence** | Teacher recurrences with real modes recovered to double precision for memories up to 3000 steps (projection and spectral normalization fail from about 100); 14–62% fewer test errors than the best constraint-handling baseline on five long-sequence benchmarks. |
| **Fast check** | `python -m pytest tests -q` (18 tests, a few seconds on a CPU) |
| **Paper-scale runs** | `bash scripts/run_teacher.sh`, `bash scripts/run_pixel.sh`, `bash scripts/run_ucr.sh`; all figures and tables from the stored results with `bash scripts/make_figures.sh` |

## 🧩 Method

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

so the wall $`\lVert W\rVert_2=1`$ lies at infinite distance. One MöbiusAdam step for a weight with Euclidean gradient $`G_t`$
(constraint radius $`\rho`$, the weight divided by $`\rho`$) reads

```math
\begin{aligned}
\xi_t &= \rho\,P_t^{1/2}\,G_t\,Q_t^{1/2} &&\text{chart gradient}
\\ m_t &= \beta_1 m_{t-1}+(1-\beta_1)\,\xi_t,\qquad v_t=\beta_2 v_{t-1}+(1-\beta_2)\,\lVert\xi_t\rVert_F^2/(mn) &&\text{Möbius-frame moments}
\\ u_t &= \hat m_t\big/\big(\sqrt{\hat v_t}+\epsilon\big)=U\Sigma V^\top &&\text{normalized direction}
\\ Z_t &= \mathrm{Exp}_0(-\eta\,u_t)=-U\tanh(\eta\Sigma)\,V^\top &&\text{exact geodesic step at the origin}
\\ W_{t+1} &= W_t\oplus Z_t &&\text{back to the current point}
\end{aligned}
```

The step has length exactly $`\delta=\eta\lVert u_t\rVert_F`$ in the invariant metric. Because the wall is infinitely far
away, every iterate stays inside the ball, and because the memory coordinates are 1-Lipschitz, every timescale changes
by a bounded factor:

```math
\lVert W_{t+1}\rVert_2\lt 1,\qquad
e^{-2\delta}\le\frac{\tilde\tau_i(W_{t+1})}{\tilde\tau_i(W_t)}\le e^{2\delta}\quad\text{for every } i .
```

The first moment is kept in the Möbius frame $`\Theta_{A\to B}(X)=P_B^{1/2}P_A^{-1/2}XQ_A^{-1/2}Q_B^{1/2}`$, which is
path independent ($`\Theta_{B\to C}\circ\Theta_{A\to B}=\Theta_{A\to C}`$) and rotation equivariant; a parallel-transport
variant is available with `transport=True`. A step costs two thin SVDs; the small matrix computations run in float64,
and a cap $`\mu_i\le 7`$ on the memory coordinates (`mu_max`) guards against round-off at the wall.

## 📦 Repository Scope

```text
.
├── src/mbopt/                     optimizer and geometry (pip install -e .)
│   ├── ball.py                    Exp_0 / Log_0, Möbius chart and addition, invariant distance
│   └── optim.py                   MobiusAdam, Riemannian heavy ball, constraint-handling baselines
├── experiments/                   scripts behind every result of the paper
│   ├── run_teacher.py             teacher recurrences (exact population loss; uses teacher_pop.py)
│   ├── run_smnist.py              pixel-level MNIST, Fashion-MNIST, CIFAR-10
│   ├── run_ucr.py                 UCR long time series
│   ├── theory_sims.py             simulations behind the theory figure (no training)
│   ├── theory_checks.py           numerical checks of the main results (no training)
│   ├── cost_bench.py              per-step cost of every method
│   ├── jobqueue.py                small GPU job queue
│   └── pilots/                    pilot studies, not in the paper's tables
│       ├── run_daisy.py           system identification on DaISy benchmarks
│       ├── run_seq.py             state-space encoders: system identification, ETT forecasting
│       ├── run_ignn.py            implicit graph layers
│       └── run_rnn.py             copy and adding tasks
├── scripts/                       shell entry points (relative paths; new runs go to runs/)
├── figures/                       plotting and table scripts (output in figures/out/)
├── results/                       raw results of every run in the paper
├── tests/                         fast checks of the geometry and the optimizer
└── assets/                        README figure
```

Datasets, checkpoints and new runs are not tracked. The JSON files in `results/` store the arguments, the
validation and test curves, and the best-validation epoch of every run (plus the logs of the unconstrained-Adam runs,
which record their divergence), so all figures and tables of the paper can be regenerated without training.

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

Requires Python 3.9+ and PyTorch 2.x. Data for the experiments:

- **MNIST, Fashion-MNIST, CIFAR-10** are downloaded by torchvision into `data/` on first use.
- **UCR series** (UWaveGestureLibraryAll, FordA, StarLightCurves, MixedShapesRegularTrain, HandOutlines): place
  `<Name>_TRAIN.txt` and `<Name>_TEST.txt` from the UCR time-series archive (whitespace separated, class label in the
  first column) in `data/ucr/<Name>/`.
- **Pilots only:** DaISy systems as `data/daisy/<name>.dat`, ETT as `data/ett/ETTh1.csv`, Planetoid graphs through
  `torch_geometric`.

## 🚀 Quick Start

MöbiusAdam is a drop-in `torch.optim.Optimizer` for the constrained matrices; train all other parameters with any
optimizer. The snippet below identifies a teacher recurrence with memories of up to 316 steps (a few seconds on a CPU):

```python
import torch
from mbopt import MobiusAdam

torch.manual_seed(0)
n, T = 16, 64

# teacher: a stable linear recurrence with memories from 3 to 316 steps
Q, _ = torch.linalg.qr(torch.randn(n, n))
W_star = Q @ torch.diag(1 - 1 / torch.logspace(0.5, 2.5, n)) @ Q.T


def run(W, x):                                    # h_{t+1} = W h_t + x_t, all states
    h, hs = torch.zeros(x.shape[0], n), []
    for t in range(x.shape[1]):
        h = h @ W.T + x[:, t]
        hs.append(h)
    return torch.stack(hs, 1)


W = torch.nn.Parameter(0.5 * torch.eye(n))       # student, starts inside the ball
opt = MobiusAdam([W], lr=1e-2)                   # Möbius frame + scalar second moment, as in the paper

for step in range(1000):
    x = torch.randn(32, T, n)
    loss = ((run(W, x) - run(W_star, x)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()                                   # every iterate keeps ||W||_2 < 1

s_max = torch.linalg.matrix_norm(W.detach(), 2).item()
print(f"loss {loss.item():.1e}, ||W||_2 = {s_max:.5f}, longest memory {1 / (1 - s_max):.0f} steps")
# loss 2.5e-13, ||W||_2 = 0.99684, longest memory 316 steps   (last digits vary across machines)
```

Main options: `radius` (the constraint $`\lVert W\rVert_2\lt \rho`$), `transport=True` (parallel-transported first moment),
`second='elem'` (entrywise second moment), `mu_max` (cap on the memory coordinates), and `compute_device`
(for example `torch.device('cpu')` to keep the small SVDs off the GPU, as in the paper). The geometry is available
as functions: `exp0`, `log0`, `mobius_add`, `mobius_chart`, `distance`, `radius0` and `svd_parts` in `mbopt.ball`.

## 🧪 Reproducing Experiments

All commands run from the repository root. The shell scripts set `PYTHONPATH=src`, use `$PYTHON` (default `python`),
write new runs to `runs/`, and skip runs whose result file already exists.

| Paper result | Command | Compute |
| :-- | :-- | :-- |
| Numerical checks of the theory (sign and gradient descent, Fisher's $`z`$, table of checks), per-step cost | `bash scripts/run_theory.sh` | CPU, minutes |
| Teacher recurrences (figure, appendix tables, step-size and ablation figures) | `JOBS=16 bash scripts/run_teacher.sh` | 630 CPU runs of 2000 steps |
| Pixel-level MNIST, Fashion-MNIST, CIFAR-10 (main table, memory coordinates, training curves) | `GPUS=0,1 bash scripts/run_pixel.sh` | GPU, 2000 epochs per run |
| UCR series (main table, limitations) | `JOBS=12 bash scripts/run_ucr.sh` | CPU, 2000 epochs per run |
| Step-size pilot on permuted MNIST | `bash scripts/run_stepsize_pilot.sh` | GPU |
| Every figure and table from the stored results | `bash scripts/make_figures.sh` | CPU, about a minute |

To rebuild figures and tables from your own runs instead of `results/`, set `MBOPT_RESULTS=runs`. Method keys used
by the scripts and in `results/`:

| Key | Method |
| :-- | :-- |
| `ours_noT` | **MöbiusAdam** as in the paper (Möbius frame, scalar second moment) |
| `ours`, `ours_elem` | ablations: parallel-transported first moment; the same with an entrywise second moment |
| `proj` | projected Adam (singular values clipped after each step) |
| `sn` | spectral normalization, $`W=V\min(1,c/\sigma_1(V))`$ |
| `chart`, `chart_cap` | fixed exponential chart $`W=\mathrm{Exp}_0(V)`$ trained with Adam; with the cap of MöbiusAdam |
| `adam` | unconstrained Adam |

Settings of the paper: step size $`10^{-2}`$ for MöbiusAdam and $`10^{-3}`$ for the Euclidean baselines (from the pilot);
the fixed chart is run at $`10^{-3}`$, $`3\cdot10^{-3}`$ and $`10^{-2}`$ and the run with the best validation accuracy is
kept; all other parameters use AdamW with step $`10^{-3}`$. The pilot studies in `scripts/pilots/` (system
identification, implicit graph layers, copy and adding tasks) are included for completeness; they are not part of the
paper's tables.

## 📊 Results

Test accuracy (%) of one run of 2000 epochs per method, at the epoch with the best validation accuracy; every method
uses the same recurrent layer (128 states for the pixel tasks, 64 for UWave).

| Method | sMNIST | pMNIST | pFMNIST | sCIFAR | UWave |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Unconstrained Adam | diverged | 89.98 | 79.00 | diverged | diverged |
| Projected Adam | 41.38 | 90.91 | 79.28 | 25.50 | 52.68 |
| Spectral normalization | 42.41 | 87.67 | 77.85 | 25.39 | 59.69 |
| Fixed exponential chart (best baseline) | 83.04 | 93.25 | 79.71 | 27.21 | 65.52 |
| **MöbiusAdam** | **93.51** | **94.51** | **82.82** | **37.53** | **77.69** |
| *Fewer test errors than the best baseline* | *62%* | *19%* | *15%* | *14%* | *35%* |

**Teacher recurrences** with real modes (exact population loss; lowest relative error over the last 20 of 2000 steps,
best of five step sizes):

| Longest memory $`\tau_\star`$ | 10 | 100 | 1000 | 3000 |
| :-- | :-: | :-: | :-: | :-: |
| Projected Adam | $`3\cdot10^{-16}`$ | 0.11 | 0.94 | 0.97 |
| Spectral normalization | $`4\cdot10^{-16}`$ | 0.11 | 0.62 | 0.61 |
| Fixed exponential chart | $`2\cdot10^{-7}`$ | $`2\cdot10^{-5}`$ | 0.06 | 0.49 |
| **MöbiusAdam** | $`\mathbf{4\cdot10^{-17}}`$ | $`\mathbf{5\cdot10^{-16}}`$ | $`\mathbf{1\cdot10^{-14}}`$ | $`\mathbf{3\cdot10^{-14}}`$ |

**Where it does not help.** On non-normal teachers, whose singular values are close to one but whose memory is short,
every baseline ends lower once $`\tau_\star\ge300`$. On three further UCR series MöbiusAdam is less accurate than the
best baseline (FordA 83.86 vs 84.32, StarLightCurves 84.11 vs 88.50, MixedShapesRegularTrain 67.09 vs 74.23), and the
pilots on short-memory system identification and implicit graph layers showed no consistent gain over the fixed
exponential chart. A step costs about twice the time of projected Adam (2.7 ms vs 1.4 ms for a 128 × 128 weight on one
CPU thread). All numbers in this section come from the files in `results/`; `bash scripts/make_figures.sh` rebuilds the
paper's tables from them.

## 📝 Citation

```bibtex
@misc{anonymous2027mobiusadam,
  title  = {M{\"o}biusAdam: Adaptive Optimization on the Matrix Ball for Long-Memory Models},
  author = {Anonymous Authors},
  year   = {2027},
  note   = {Under review at ICML 2027}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
