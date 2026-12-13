<div align="center">

<h1>BALM: Learning Long Memories<br>in the Geometry of Canonical&nbsp;Correlations</h1>

<p>Official PyTorch implementation of <b>BALM</b>, an adaptive optimizer for strictly&nbsp;contractive&nbsp;weights.</p>

<p>
  <a href="#citation"><img alt="ICML 2027, under review" src="https://img.shields.io/badge/ICML%202027-under%20review-1a9447?style=flat-square"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.x" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=flat-square&logo=pytorch&logoColor=white"></a>
  <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776ab?style=flat-square&logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-dfb317?style=flat-square"></a>
</p>

<p>
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#reproducing-the-experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="assets/balm_overview.png" width="100%" alt="One step of BALM: the current weight W_t is recentered at the origin by a Möbius map, the moments are updated in the Möbius frame, an exact geodesic step is taken at the origin, and Möbius addition returns it to W_{t+1}, which stays a strict contraction for every step size, while a Euclidean step can leave the set.">
</p>

<p align="center"><sub><b>Figure 1.</b> One step of BALM, clockwise from the current weight: recenter it at the origin, update the moments in the Möbius frame, take a geodesic step and return by Möbius addition. The new weight is a strict contraction for every step size; a Euclidean step can leave the set.</sub></p>

## Overview

Many layers behave well only while a weight matrix is a strict contraction, $`\lVert W\rVert_2<1`$. This keeps
recurrent networks and state-space models stable, makes implicit layers well posed and bounds the Lipschitz constant
of the layer. A memory of $`\tau`$ steps needs a singular value near $`1-1/\tau`$, so long memories sit at the edge of
this set. There, Euclidean optimizers are poorly scaled: a small step can change a timescale by an arbitrary factor
or leave the set altogether.

Strict contractions are exactly the cross-correlation matrices of whitened Gaussian pairs, and their singular values
are canonical correlations. Their invariant geometry measures each singular value by Fisher's $`z`$-transform, which
grows like the logarithm of the memory, and puts the boundary infinitely far away. **BALM** (boundary-aware
long-memory optimization) runs Adam in this geometry: it takes exact geodesic steps and keeps its momentum in a
path-independent frame. Every iterate stays a strict contraction for any step size, and long memories are learned
exponentially faster than with projected steps. On five long-sequence benchmarks, BALM makes 14–62% fewer test
errors than the best constraint-handling baseline.

## Method

**Geometry.** The strict contractions form the matrix ball $`\mathbb B=\{W\in\mathbb R^{m\times n}:\lVert W\rVert_2<1\}`$.
With $`P=I-WW^\top`$ and $`Q=I-W^\top W`$, its invariant metric and its Möbius addition are

```math
\begin{aligned}
g_W(X,Y)&=\mathrm{tr}\big(P^{-1}XQ^{-1}Y^\top\big),\\
W\oplus Z&=W+P^{1/2}Z\,(I+W^\top Z)^{-1}Q^{1/2}.
\end{aligned}
```

A singular value $`\sigma_i`$ of a linear recurrence carries a memory of $`\tau_i=1/(1-\sigma_i)`$ steps. The
geometry measures it by its memory coordinate, which is Fisher's $`z`$ of a canonical correlation:

```math
\begin{aligned}
\mu_i&=\mathrm{artanh}\,\sigma_i=\tfrac12\log(2\tau_i-1),\\
d(0,W)&=\lVert\mu(W)\rVert_2 .
\end{aligned}
```

The boundary is thus infinitely far away, and from $`M`$ samples every memory coordinate has the Cramér–Rao
variance $`1/M`$: a correlation close to one is as easy to estimate as a small one.

**Update.** With $`G_t`$ the Euclidean gradient at $`W_t`$, $`P_t=P_{W_t}`$, $`Q_t=Q_{W_t}`$ and $`N=mn`$, one step
follows the four stages of Figure 1:

```math
\begin{aligned}
\xi_t&=P_t^{1/2}\,G_t\,Q_t^{1/2} &&(1)\\
m_t&=\beta_1m_{t-1}+(1-\beta_1)\,\xi_t &&(2)\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)\,\lVert\xi_t\rVert_F^2/N\\
u_t&=\hat m_t/(\sqrt{\hat v_t}+\epsilon)=U\Sigma V^\top &&(3)\\
Z_t&=\mathrm{Exp}_0(-\eta_tu_t)=-U\tanh(\eta_t\Sigma)V^\top\\
W_{t+1}&=W_t\oplus Z_t &&(4)
\end{aligned}
```

The first moment stays in the Möbius frame, which carries a tangent vector at $`W`$ to $`W'`$ by

```math
\Theta_{W\to W'}(X)=P_{W'}^{1/2}P_W^{-1/2}\,X\,Q_W^{-1/2}Q_{W'}^{1/2} .
```

The frame is isometric, rotation equivariant and path independent. Unlike parallel transport, it does not rotate the
first moment, so momentum gathered along a slow mode keeps pointing along that mode. The second moment is one scalar
per matrix, which keeps the update rotation equivariant. A step costs two thin SVDs: 2.7 ms for a
$`128\times128`$ weight on one CPU thread, about twice projected Adam.

**Guarantees.** Each step is a geodesic of length exactly $`h_t=\eta_t\lVert u_t\rVert_F`$. With $`\tau_\star`$ the
memory of a teacher, $`\varepsilon`$ an accuracy and $`M`$ a sample size, the main results are:

| Property | Result |
| :-- | :-- |
| Stability | $`\lVert W_t\rVert_2<1`$ for every step size |
| Memory control | $`\lvert\Delta\log\tau_i\rvert\le 2h_t`$ for every timescale $`\tau_i`$ |
| Long memories | $`O(\log\tau_\star/\varepsilon)`$ sign steps on $`\mu`$, against $`\Omega(\tau_\star/\varepsilon)`$ projected |
| Gradient steps | $`O(\tau_\star+\log(1/\varepsilon))`$ steps on $`\mu`$, against $`\Omega(\tau_\star^3)`$ Euclidean |
| Convergence | the optimal stationarity rate $`O(T^{-1/2})`$ |
| Generalization | a gap of $`O\big(\sqrt{\log(\tau M)/M}\big)`$ for memories up to $`\tau`$ |

## Results

**Teacher recurrences.** A student fits a teacher $`h_{t+1}=W_\star h_t+x_t`$ whose timescales are spread
logarithmically up to $`\tau_\star`$, and every method gets the same budget of 2000 full-batch steps. BALM reaches
double precision up to $`\tau_\star=3000`$, where projection and spectral normalization are left with errors of
order one, and a single step size serves every memory.

<p align="center">
  <img src="assets/balm_teacher.png" width="100%" alt="Teacher recurrences: relative error against the teacher timescale for real and oscillatory modes, relative error against the step size, and the steps needed to reach an error of 1e-3, for projected Adam, spectral normalization, the fixed exponential chart and BALM.">
</p>

<p align="center"><sub><b>Figure 2.</b> (a, b) Lowest relative error over the last 20 of 2000 steps, each method at its best step size. (c) The same error against the step size, real modes at timescale 10³. (d) Steps until the error first falls below 10⁻³. Gray band: double precision; crosses: not reached.</sub></p>

**Long-sequence benchmarks.** A dense linear recurrent layer reads each sequence, and only its last state enters a
small MLP, so the layer must carry the whole sequence in its memory. Every method trains the same layer from
the same initial value; the methods differ only in how they keep $`\lVert W\rVert_2<1`$. Test accuracy (%) at the
epoch with the best validation accuracy, one run of 2000 epochs per method:

| Method | sMNIST | pMNIST | pFMNIST | sCIFAR | UWave |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Unconstrained Adam | diverged | 89.98 | 79.00 | diverged | diverged |
| Projected Adam | 41.38 | 90.91 | 79.28 | 25.50 | 52.68 |
| Spectral normalization | 42.41 | 87.67 | 77.85 | 25.39 | 59.69 |
| Fixed exponential chart | 83.04 | 93.25 | 79.71 | 27.21 | 65.52 |
| **BALM** | **93.51** | **94.51** | **82.82** | **37.53** | **77.69** |
| *Fewer test errors* | *62%* | *19%*&dagger; | *15%* | *14%* | *35%* |

<sub>Sequence length 784 for MNIST and Fashion-MNIST, 1024 for CIFAR-10 and 945 for UWave; 128 states (64 for UWave).
Last row: fewer test errors than the best baseline. <i>diverged</i>: non-finite weights within 100 epochs.
&dagger;&nbsp;Within run-to-run variation.</sub>

## Installation

```bash
git clone https://github.com/Hik289/manifold_ball_optimization.git
cd manifold_ball_optimization
python -m venv .venv && source .venv/bin/activate
pip install -e .                  # the optimizer: torch and numpy
pip install -r requirements.txt   # experiments and tests
```

The code needs Python 3.9+ and PyTorch 2.x, and `pip install -e .` alone is enough for the optimizer and the quick
start. MNIST, Fashion-MNIST and CIFAR-10 are downloaded by torchvision into `data/` on first use. For UWave, put
`UWaveGestureLibraryAll_TRAIN.txt` and `UWaveGestureLibraryAll_TEST.txt` from the UCR archive into
`data/ucr/UWaveGestureLibraryAll/`. The teachers and the checks of the theory need no data.

## Quick start

`BALM` is a `torch.optim.Optimizer` for the constrained matrices; any optimizer can train the other parameters. The
example fits a teacher recurrence whose memories reach 316 steps, in a few seconds on a CPU.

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


W = torch.nn.Parameter(0.5 * torch.eye(n))  # student, a strict contraction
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
# loss 2.5e-13, ||W||_2 = 0.99684, longest memory 316 steps  (the loss varies)
```

Besides `lr`, `betas` and `eps`, as in Adam, `BALM` takes:

| Argument | Default | Meaning |
| :-- | :-- | :-- |
| `radius` | `1.0` | the constraint $`\lVert W\rVert_2<\rho`$ |
| `transport` | `False` | `True` uses parallel transport instead of the Möbius frame |
| `second` | `'scalar'` | `'elem'` for an entrywise second moment |
| `mu_max` | `7.0` | cap on the memory coordinates; `None` disables it |
| `weight_decay` | `0.0` | $`\lambda`$ in the penalty $`\tfrac\lambda2\lVert\mu(W)\rVert_2^2`$ |
| `compute_dtype` | `torch.float64` | precision of the SVDs and of the master copy of $`W`$ |
| `compute_device` | `None` | `torch.device('cpu')` keeps the SVDs off the GPU |

The geometry is in `mbopt.ball`, with `exp0`, `log0`, `mobius_add`, `mobius_chart` and `distance`.

## Reproducing the experiments

Run the scripts from the repository root. Each one sets `PYTHONPATH=src`, uses `$PYTHON` (default `python`), writes
new runs to `runs/` and skips runs that have already finished; `JOBS` sets the number of CPU workers and `GPUS` the
GPU ids.

```bash
bash scripts/run_theory.sh            # checks of the theory, per-step cost
JOBS=16 bash scripts/run_teacher.sh   # teachers: 630 CPU runs of 2000 steps
GPUS=0,1 bash scripts/run_pixel.sh    # MNIST, Fashion-MNIST, CIFAR-10: 2000 epochs
JOBS=12 bash scripts/run_ucr.sh       # UWave: 2000 epochs on CPUs
bash scripts/run_stepsize_pilot.sh    # step-size pilot on pMNIST
```

Method keys in the scripts and in `results/`:

| Key | Method |
| :-- | :-- |
| `ours_noT` | **BALM** as in the paper: Möbius frame, scalar second moment |
| `ours` | BALM with a parallel-transported first moment |
| `ours_elem` | `ours` with an entrywise second moment |
| `proj` | projected Adam: singular values clipped after each step |
| `sn` | spectral normalization, $`W=V\min\{1,(1-10^{-6})/\sigma_1(V)\}`$ |
| `chart` | fixed exponential chart, $`W=\mathrm{Exp}_0(V)`$ |
| `chart_cap` | `chart` with the cap of BALM on the memory coordinates |
| `orth` | orthogonal weights, $`W=\exp(S-S^\top)`$ (step-size pilot) |
| `adam` | unconstrained Adam |

**Settings.** BALM runs at step size $`10^{-2}`$ and the Euclidean baselines at $`10^{-3}`$, as chosen by the
step-size pilot. The fixed chart runs at $`10^{-3}`$, $`3\cdot10^{-3}`$ and $`10^{-2}`$ and keeps its best
validation run, and all other parameters use AdamW with step size $`10^{-3}`$. BALM does its small matrix
computations in float64 on a master copy of the weight, and the cap $`\mu_i\le 7`$ keeps float32 weights strictly
inside the ball. Start with the tests, the quick start and `scripts/run_theory.sh` before the full grids.

**Files.** Each JSON file in `results/` holds the arguments, the validation and test curves and the selected epoch of
one run; the runs of unconstrained Adam keep the training logs that show where they diverged. Datasets, checkpoints
and new runs (`data/`, `runs/`) are not tracked.

## Tests

```bash
python -m pytest tests -q    # 18 tests, a few seconds on a CPU
```

The tests check that

- a step is a geodesic of the predicted length, and the Möbius chart recovers it;
- the memory coordinates are 1-Lipschitz, and the boundary is at infinite distance;
- a step of length $`\delta`$ changes every timescale by at most a factor $`e^{2\delta}`$;
- every iterate stays strictly inside the ball, in float32 and float64, under a loss that pulls it out with a large
  step;
- the Möbius frame is path independent, isometric and rotation equivariant;
- on a rotation-invariant loss, BALM reduces to Adam with a scalar second moment on the memory coordinates;
- the fixed-chart baseline has a correct backward pass.

## Repository layout

```text
.
├── src/mbopt/
│   ├── ball.py             Exp_0, Log_0, Möbius chart and addition, distance
│   └── optim.py            BALM, Riemannian heavy ball, baselines
├── experiments/
│   ├── run_teacher.py      teacher recurrences (exact loss in teacher_pop.py)
│   ├── run_smnist.py       pixel-level MNIST, Fashion-MNIST, CIFAR-10
│   ├── run_ucr.py          UCR time series
│   ├── theory_sims.py      simulations of three theorems
│   ├── theory_checks.py    numerical checks of the theory
│   ├── cost_bench.py       per-step cost of every method
│   ├── jobqueue.py         small GPU job queue
│   └── pilots/             pilot studies outside the paper's tables
├── scripts/                one entry point per experiment family
├── results/                raw results of every reported run
├── tests/                  checks of the geometry and of the optimizer
└── assets/                 the figures of this page
```

## Citation

```bibtex
@misc{anonymous2027balm,
  title  = {{BALM}: Learning Long Memories
            in the Geometry of Canonical Correlations},
  author = {Anonymous Authors},
  year   = {2027},
  note   = {Under review at ICML 2027}
}
```

## License

Released under the MIT License; see [`LICENSE`](LICENSE).
