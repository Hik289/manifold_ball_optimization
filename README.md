<div align="center">
  <h1>BALM: Learning Long Memories in the Geometry of Canonical Correlations</h1>
  <p>Official code for <b>BALM</b> (boundary-aware long-memory optimization), an adaptive optimizer that keeps weight
  matrices strictly contractive by moving in the geometry of canonical correlations.</p>
  <p>
    <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
    <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
    <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
    <a href="#-reproducing-experiments"><b>Reproducing Experiments</b></a> &nbsp;·&nbsp;
    <a href="#-citation"><b>Citation</b></a>
  </p>
</div>

> Long memories need singular values close to one, where a Euclidean step can change a memory timescale by an
> arbitrary factor or leave the stable set. BALM follows the invariant geometry of the strict contractions, in which
> the wall $`\lVert W\rVert_2=1`$ is infinitely far away: every iterate stays contractive for any step size, and a
> step of length $`h`$ changes every timescale by at most a factor $`e^{2h}`$.

<p align="center">
  <a href="#-citation"><img alt="Paper: ICML 2027 (under review)" src="https://img.shields.io/badge/Paper-ICML%202027%20(under%20review)-4B6EAF.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
</p>

<p align="center">
  <img src="assets/balm_overview.png" width="100%" alt="Overview of BALM on an exact two-dimensional slice of the strict contractions. (a) Disks of equal geodesic radius cover equal ranges of the memory coordinate, and the rim is infinitely far. (b) One step: the gradient and the step are taken at the origin, and Möbius addition carries the step to the current iterate. (c) Around a loop, the Möbius frame keeps the momentum, while parallel transport turns it by the holonomy. (d) Geodesic steps of any length stay inside; a Euclidean step leaves.">
</p>

## 📌 At A Glance

| Topic | Summary |
| :-- | :-- |
| **Problem** | Train weights that must stay strict contractions, $`\lVert W\rVert_2\lt 1`$ (recurrent networks, state-space models, implicit layers), when long memories need singular values close to one. |
| **Idea** | Strict contractions are exactly the cross-correlation matrices of whitened Gaussian pairs. Their invariant geometry, the matrix ball, measures each singular value by Fisher's $`z`$ of a canonical correlation, which grows like the logarithm of the memory timescale. |
| **Method** | BALM: Adam-type moments in the Möbius chart of the current iterate, with the first moment in a path-independent Möbius frame, a scalar second moment, an exact geodesic step and Möbius addition. |
| **Guarantees** | Strictly contractive iterates for any step size; bounded changes of every timescale per step; a memory $`\tau`$ learned in $`O(\log\tau)`$ steps where projected sign descent needs $`\Omega(\tau)`$; the optimal stationarity rate $`O(T^{-1/2})`$. |
| **Evidence** | Teacher recurrences with memories of 3000 steps learned to double precision; 14–62% fewer test errors than the best constraint-handling baseline on five long-sequence benchmarks. |
| **Cost** | Two thin SVDs per step: 2.7 ms for a $`128\times128`$ weight on one CPU thread, about twice projected Adam. |
| **Fast check** | `python -m pytest tests -q` (18 tests, a few seconds on a CPU) |

## 🧩 Method

The strict contractions form the **matrix ball** $`\mathcal B=\{W\in\mathbb R^{m\times n}:\lVert W\rVert_2\lt 1\}`$, a
Riemannian symmetric space. With $`P=I-WW^\top`$ and $`Q=I-W^\top W`$, its invariant metric and its Möbius addition are

```math
\begin{aligned}
g_W(X,Y)&=\mathrm{tr}\big(P^{-1}XQ^{-1}Y^\top\big),\\
W\oplus Z&=W+P^{1/2}Z\,(I+W^\top Z)^{-1}Q^{1/2}.
\end{aligned}
```

Distances from the origin are measured in **memory coordinates**. A singular value $`\sigma_i`$ of a linear
recurrence carries a memory of $`\tau_i=1/(1-\sigma_i)`$ steps, and

```math
\begin{aligned}
\mu_i(W)&=\mathrm{artanh}\,\sigma_i(W)=\tfrac12\log(2\tau_i-1),\\
d(0,W)&=\lVert\mu(W)\rVert_2,
\end{aligned}
```

so the wall $`\lVert W\rVert_2=1`$ lies at infinite distance. Statistically, $`\sigma_i`$ is a canonical correlation
and $`\mu_i`$ its Fisher $`z`$-transform: from $`M`$ samples the memory coordinates have the Cramér–Rao covariance
$`M^{-1}I`$ whatever their size, and a correlation close to one is as easy to estimate as a small one.

One BALM step for a weight $`W_t`$ with Euclidean gradient $`G_t`$, with $`P_t,Q_t`$ computed from $`W_t`$ and
$`N=mn`$, has the four parts of the figure: (1) chart gradient, (2) moments, (3) geodesic step at the origin and
(4) Möbius addition.

```math
\begin{aligned}
\xi_t &= P_t^{1/2}\,G_t\,Q_t^{1/2} &&\text{(1)}\\
m_t &= \beta_1 m_{t-1}+(1-\beta_1)\,\xi_t &&\text{(2)}\\
v_t &= \beta_2 v_{t-1}+(1-\beta_2)\,\lVert\xi_t\rVert_F^2/N\\
u_t &= \hat m_t\big/\big(\sqrt{\hat v_t}+\epsilon\big)=U\Sigma V^\top\\
Z_t &= \mathrm{Exp}_0(-\eta_t u_t)=-U\tanh(\eta_t\Sigma)\,V^\top &&\text{(3)}\\
W_{t+1} &= W_t\oplus Z_t &&\text{(4)}
\end{aligned}
```

Each step is a geodesic of length exactly $`h_t=\eta_t\lVert u_t\rVert_F`$. Because the wall is infinitely far away
and the memory coordinates are 1-Lipschitz, for every $`i`$

```math
\lVert W_{t+1}\rVert_2\lt 1,
\qquad
\bigl|\log\tau_i(W_{t+1})-\log\tau_i(W_t)\bigr|\le 2h_t .
```

The first moment lives in the Möbius frame, which carries a tangent vector at $`W`$ to $`W'`$ by

```math
\Theta_{W\to W'}(X)=P_{W'}^{1/2}P_W^{-1/2}\,X\,Q_W^{-1/2}Q_{W'}^{1/2}.
```

The frame is isometric, rotation equivariant and path independent, $`\Theta_{W'\to W''}\circ\Theta_{W\to W'}=\Theta_{W\to W''}`$.
It keeps chart coordinates fixed, so the momentum gathered along a slow mode keeps pointing along it; a parallel-transport variant is
available with `transport=True`.

## 📦 Repository Scope

- `src/mbopt/`: the installable package: `BALM`, the geometry of the matrix ball (square-root factors,
  $`\mathrm{Exp}_0`$ and $`\mathrm{Log}_0`$, Möbius chart and addition, invariant distance), a Riemannian heavy-ball
  method and the constraint-handling baselines (projection, spectral normalization, fixed exponential chart).
- `experiments/`: the training scripts behind the results of the paper, the simulations and numerical checks of the
  theory, and the per-step cost benchmark.
- `scripts/`: shell entry points for every experiment family and for all figures and tables.
- `figures/`: the plotting and table scripts; output goes to `figures/out/`.
- `results/`: the raw results of every run reported in the paper, from which every figure and table is rebuilt.
- `tests/`: fast checks of the geometry and of the optimizer.

## 💻 Installation

```bash
git clone https://github.com/Hik289/manifold_ball_optimization.git
cd manifold_ball_optimization

python -m venv .venv
source .venv/bin/activate
python -m pip install -e .                  # the optimizer: torch and numpy
python -m pip install -r requirements.txt   # experiments, figures and tests
```

Requires Python 3.9+ and PyTorch 2.x; `pip install -e .` alone is enough for the optimizer and the Quick Start.

- **MNIST, Fashion-MNIST, CIFAR-10** are downloaded by torchvision into `data/` on first use.
- **UWave**: place `UWaveGestureLibraryAll_TRAIN.txt` and `UWaveGestureLibraryAll_TEST.txt` from the UCR archive in
  `data/ucr/UWaveGestureLibraryAll/`.
- The teacher recurrences and the checks of the theory need no data.

## 🚀 Quick Start

BALM is a drop-in `torch.optim.Optimizer` for the constrained matrices; train all other parameters with any optimizer.
The snippet below identifies a teacher recurrence with memories of up to 316 steps (a few seconds on a CPU):

```python
import torch
from mbopt import BALM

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
opt = BALM([W], lr=1e-2)                    # Möbius frame, scalar second moment

for step in range(1000):
    x = torch.randn(32, T, n)
    loss = ((run(W, x) - run(W_star, x)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()                              # every iterate keeps ||W||_2 < 1

s = torch.linalg.matrix_norm(W.detach(), 2).item()  # largest singular value
tau = 1 / (1 - s)                                   # its memory, in steps
print(f"loss {loss.item():.1e}, ||W||_2 = {s:.5f}, longest memory {tau:.0f} steps")
# loss 2.4e-13, ||W||_2 = 0.99684, longest memory 316 steps  (the loss varies)
```

Main options: `radius` (the constraint $`\lVert W\rVert_2\lt\rho`$), `transport=True` (parallel-transported first
moment), `second='elem'` (entrywise second moment), `mu_max` (cap on the memory coordinates, `None` to disable) and
`compute_device` (for example `torch.device('cpu')` to keep the small SVDs off the GPU, as in the paper). The geometry
is available in `mbopt.ball`: `exp0`, `log0`, `mobius_add`, `mobius_chart`, `distance`, `radius0` and `svd_parts`.

## 🧪 Reproducing Experiments

All commands run from the repository root. The shell scripts set `PYTHONPATH=src`, use `$PYTHON` (default `python`),
write new runs to `runs/`, and skip runs that have already finished.

| Paper result | Command |
| :-- | :-- |
| Theory checks and cost (Figure 2) | `bash scripts/run_theory.sh` |
| Teacher recurrences (Figure 3, Table 3) | `bash scripts/run_teacher.sh` |
| Pixel benchmarks (Table 2, Figures 4–5) | `bash scripts/run_pixel.sh` |
| UWave (Table 2, Figures 4–5) | `bash scripts/run_ucr.sh` |
| Step-size pilot (pMNIST) | `bash scripts/run_stepsize_pilot.sh` |
| All figures and tables | `bash scripts/make_figures.sh` |

`JOBS` sets the number of CPU workers and `GPUS` the GPU ids, for example

```bash
JOBS=16 bash scripts/run_teacher.sh    # 630 CPU runs of 2000 steps
GPUS=0,1 bash scripts/run_pixel.sh     # 2000 epochs per run
JOBS=12 bash scripts/run_ucr.sh        # 2000 epochs per run, on CPUs
```

Method keys used by the scripts and in `results/`:

| Key | Method |
| :-- | :-- |
| `ours_noT` | **BALM** as in the paper (Möbius frame, scalar second moment) |
| `ours` | variant with a parallel-transported first moment |
| `ours_elem` | `ours` with an entrywise second moment |
| `proj` | projected Adam (singular values clipped after each step) |
| `sn` | spectral normalization, $`W=V\min\{1,(1-10^{-6})/\sigma_1(V)\}`$ |
| `chart` | fixed exponential chart, $`W=\mathrm{Exp}_0(V)`$ |
| `chart_cap` | `chart` with the cap of BALM on the memory coordinates |
| `adam` | unconstrained Adam |

**Expected results.** Test accuracy (%) at the epoch with the best validation accuracy, one run of 2000 epochs per
method; every method trains the same recurrent layer (128 states for the pixel tasks, 64 for UWave).

| Method | sMNIST | pMNIST | pFMNIST | sCIFAR | UWave |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Unconstrained Adam | diverged | 89.98 | 79.00 | diverged | diverged |
| Projected Adam | 41.38 | 90.91 | 79.28 | 25.50 | 52.68 |
| Spectral normalization | 42.41 | 87.67 | 77.85 | 25.39 | 59.69 |
| Fixed exponential chart | 83.04 | 93.25 | 79.71 | 27.21 | 65.52 |
| **BALM** | **93.51** | **94.51** | **82.82** | **37.53** | **77.69** |
| *Error reduction* | *62%* | *19%*&#8224; | *15%* | *14%* | *35%* |

*Error reduction*: fewer test errors than the best baseline. *diverged*: non-finite weights within 100 epochs.
&#8224; Within run-to-run variation.

Teacher recurrences with real modes: the lowest relative error over the last 20 of 2000 steps, each method at its
best step size, for teachers whose longest memory is $`\tau_\star`$ steps.

| Method | $`\tau_\star=10`$ | $`\tau_\star=100`$ | $`\tau_\star=1000`$ | $`\tau_\star=3000`$ |
| :-- | :-: | :-: | :-: | :-: |
| Projected Adam | $`3\cdot10^{-16}`$ | 0.11 | 0.94 | 0.97 |
| Spectral normalization | $`4\cdot10^{-16}`$ | 0.11 | 0.62 | 0.61 |
| Fixed exponential chart | $`2\cdot10^{-7}`$ | $`2\cdot10^{-5}`$ | 0.06 | 0.49 |
| **BALM** | $`\mathbf{4\cdot10^{-17}}`$ | $`\mathbf{5\cdot10^{-16}}`$ | $`\mathbf{1\cdot10^{-14}}`$ | $`\mathbf{3\cdot10^{-14}}`$ |

## ✅ Tests

```bash
python -m pytest tests -q
```

The 18 tests check that

- one step is a geodesic of the predicted length, and the Möbius chart recovers it;
- a step of length $`\delta`$ moves every memory coordinate by at most $`\delta`$, and the memory coordinates are
  1-Lipschitz;
- every iterate stays strictly inside the ball under a loss that pulls it out with a large step, in float32 and
  float64;
- the Möbius frame is path independent, isometric and rotation equivariant;
- on a rotation-invariant loss, BALM reduces to Adam on the memory coordinates;
- the fixed-chart baseline has a correct backward pass.

## 📁 Repository Structure

```text
.
├── src/mbopt/
│   ├── ball.py                 Exp_0, Log_0, Möbius chart and addition, distance
│   └── optim.py                BALM, Riemannian heavy ball, baselines
├── experiments/
│   ├── run_teacher.py          teacher recurrences (population loss in teacher_pop.py)
│   ├── run_smnist.py           pixel-level MNIST, Fashion-MNIST, CIFAR-10
│   ├── run_ucr.py              UCR time series
│   ├── theory_sims.py          simulations behind Figure 2
│   ├── theory_checks.py        numerical checks of the theory
│   ├── cost_bench.py           per-step cost of every method
│   └── jobqueue.py             small GPU job queue
├── scripts/
│   ├── run_*.sh                one entry point per experiment family
│   └── make_figures.sh         every figure and table from results/
├── figures/
│   ├── fig_*.py  make_*.py     figures and tables (fig_method.py draws Figure 1)
│   ├── claims_check.py         checks the statements on the experiments
│   ├── readme_overview.py      assets/balm_overview.png
│   └── paths.py  style.py      input and output folders; plot style
├── results/                    teacher/  seq/  ucr/  stepsize_pilot/  *.json
├── tests/
├── assets/
├── CITATION.cff
├── pyproject.toml
└── requirements.txt
```

## 📋 Artifact Notes

- Each JSON file in `results/` stores the arguments, the validation and test curves and the best-validation epoch of
  one run; the runs of unconstrained Adam keep the training logs that record where they diverged.
- `scripts/make_figures.sh` writes the figures to `figures/out/`, the LaTeX tables to `figures/out/tables/`, and the
  printed output of every script, including the numbers quoted in the paper and the checks of its claims, to
  `figures/out/logs/`. Set `MBOPT_RESULTS=runs` to rebuild them from your own runs.
- Figure 1 is drawn in TikZ by `figures/fig_method.py` and needs `pdflatex`; `python figures/readme_overview.py`
  redraws the figure at the top of this page.
- Datasets, checkpoints and new runs (`data/`, `runs/`) are not tracked.

## 🔁 Reproducibility Notes

- **Settings.** Step size $`10^{-2}`$ for BALM and $`10^{-3}`$ for the Euclidean baselines, chosen in the step-size
  pilot; the fixed chart is run at $`10^{-3}`$, $`3\cdot10^{-3}`$ and $`10^{-2}`$ and keeps its best validation run;
  all other parameters use AdamW with step $`10^{-3}`$.
- **Precision.** The small matrix computations of BALM run in float64 on a master copy of the weight, and the cap
  $`\mu_i\le 7`$ (`mu_max`) keeps float32 weights strictly inside the ball.
- **Runs.** Start with the tests and the Quick Start, then `scripts/run_theory.sh`, before the full grids.

## 📝 Citation

```bibtex
@misc{anonymous2027balm,
  title  = {BALM: Learning Long Memories
            in the Geometry of Canonical Correlations},
  author = {Anonymous Authors},
  year   = {2027},
  note   = {Under review at ICML 2027}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
