"""CorrelationAdam: strict feasibility, the path-independent Moebius frame, and the reduction to Adam on memory
coordinates."""
import math

import pytest
import torch

from conftest import DT, memory, rand_ball, rand_orth
from mbopt import CorrelationAdam, exp_chart
from mbopt.ball import distance, svd_parts


def g_norm2(W, X):
    """Invariant metric g_W(X, X) = tr(P^{-1} X Q^{-1} X^T)."""
    m, n = W.shape
    P = torch.eye(m, dtype=DT) - W @ W.T
    Q = torch.eye(n, dtype=DT) - W.T @ W
    return torch.trace(torch.linalg.solve(P, X) @ torch.linalg.solve(Q, X.T))


def frame(A, B, X):
    """Moebius frame Theta_{A->B}(X) = P_B^{1/2} P_A^{-1/2} X Q_A^{-1/2} Q_B^{1/2}."""
    pa, pb = svd_parts(A), svd_parts(B)
    return pb['Ph'] @ pa['Pih'] @ X @ pa['Qih'] @ pb['Qh']


@pytest.mark.parametrize("radius", [1.0, 0.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_iterates_stay_strictly_inside_the_ball(radius, dtype, gen):
    """A loss that pulls W far outside the ball, with a large step size: every iterate has ||W||_2 < radius."""
    m, n = 6, 4
    W = torch.nn.Parameter((0.5 * radius * rand_ball(m, n, 1.0, gen)).to(dtype))
    target = 3.0 * torch.randn(m, n, generator=gen, dtype=DT).to(dtype)
    opt = CorrelationAdam([W], lr=0.5, radius=radius)
    for _ in range(150):
        opt.zero_grad()
        ((W - target) ** 2).sum().backward()
        opt.step()
        smax = torch.linalg.matrix_norm(W.detach().double(), 2).item()
        assert math.isfinite(smax) and smax < radius


def test_steps_have_bounded_effect_on_timescales(gen):
    """Along an optimizer run, every step changes each memory coordinate by at most its geodesic length."""
    m, n = 5, 5
    W = torch.nn.Parameter(rand_ball(m, n, 3.0, gen))
    target = rand_ball(m, n, 6.0, gen)
    opt = CorrelationAdam([W], lr=0.05, mu_max=None)
    for _ in range(60):
        before = W.detach().clone()
        opt.zero_grad()
        ((W - target) ** 2).sum().backward()
        opt.step()
        delta = distance(before, W.detach()).item()
        assert (memory(W.detach()) - memory(before)).abs().max().item() <= delta * (1 + 1e-7) + 1e-12


def test_moebius_frame_is_path_independent(gen):
    """Theta_{B->C} o Theta_{A->B} = Theta_{A->C}; the frame is an isometry and commutes with rotations."""
    m, n = 6, 4
    for _ in range(20):
        A, B, C = (rand_ball(m, n, 4.0, gen) for _ in range(3))
        X = torch.randn(m, n, generator=gen, dtype=DT)
        direct = frame(A, C, X)
        assert torch.linalg.norm(frame(B, C, frame(A, B, X)) - direct) <= 1e-9 * torch.linalg.norm(direct)
        assert math.isclose(g_norm2(B, frame(A, B, X)).item(), g_norm2(A, X).item(), rel_tol=1e-9)
        U, V = rand_orth(m, gen), rand_orth(n, gen)
        lhs = frame(U @ A @ V.T, U @ B @ V.T, U @ X @ V.T)
        assert torch.linalg.norm(lhs - U @ frame(A, B, X) @ V.T) <= 1e-9 * torch.linalg.norm(lhs)


def test_reduces_to_scalar_adam_on_memory_coordinates(gen):
    """On a rotation-invariant loss, CorrelationAdam is Adam with a scalar second moment on the signed memory
    coordinates x: the singular values of W_t equal |tanh(x_t)| at every step."""
    m, n, p, T, lr = 6, 4, 4, 300, 0.05
    O1, O2 = rand_orth(m, gen), rand_orth(n, gen)
    x = torch.tensor([0.3, -0.8, 1.5, 0.1], dtype=DT)
    D = torch.zeros(m, n, dtype=DT)
    D[:p, :p] = torch.diag(torch.tanh(x))
    W = torch.nn.Parameter(O1 @ D @ O2.T)
    opt = CorrelationAdam([W], lr=lr, mu_max=None)
    a_t = 0.8
    xs, mm, vv = x.clone(), torch.zeros(p, dtype=DT), torch.tensor(0.0, dtype=DT)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, T + 1):
        opt.zero_grad()
        ((torch.linalg.svdvals(W) ** 2 - a_t) ** 2).sum().backward()
        opt.step()
        xg = xs.clone().requires_grad_(True)
        ((torch.tanh(xg) ** 2 - a_t) ** 2).sum().backward()
        g = xg.grad
        mm = b1 * mm + (1 - b1) * g
        vv = b2 * vv + (1 - b2) * (g * g).sum() / (m * n)
        xs = xs - lr * (mm / (1 - b1 ** t)) / (torch.sqrt(vv / (1 - b2 ** t)) + eps)
        s_w = torch.sort(torch.linalg.svdvals(W.detach()), descending=True).values
        s_x = torch.sort(torch.abs(torch.tanh(xs)), descending=True).values
        assert torch.max(torch.abs(s_w - s_x)).item() < 1e-9


def test_fixed_chart_gradient(gen):
    """The baseline W = Exp_0(V) = V g(V^T V) has a correct custom backward pass."""
    V = (0.7 * torch.randn(5, 3, generator=gen, dtype=DT)).requires_grad_(True)
    assert torch.autograd.gradcheck(exp_chart, (V,), eps=1e-6, atol=1e-6)
    assert torch.linalg.matrix_norm(exp_chart(V.detach()), 2) < 1
