"""Geometry of the matrix ball: exact geodesic steps, memory coordinates, and the boundary at infinite distance."""
import math

import pytest
import torch

from conftest import DT, memory, rand_ball
from mbopt.ball import distance, exp0, mobius_add, mobius_chart, radius0, svd_parts

SHAPES = [(6, 6), (8, 5), (5, 8)]


def step(W, u):
    """One exact geodesic step W (+) Exp_0(-u)."""
    Z, _ = exp0(-u)
    return mobius_add(W, Z, svd_parts(W)), Z


@pytest.mark.parametrize("shape", SHAPES)
def test_geodesic_step_has_the_predicted_length(shape, gen):
    """d(W, W (+) Exp_0(-u)) = ||u||_F, and the Moebius chart of W recovers the step Z."""
    m, n = shape
    for _ in range(25):
        W = rand_ball(m, n, 4.0, gen)
        L = 10 ** (3.5 * torch.rand(1, generator=gen).item() - 3)          # step length in [1e-3, 3]
        u = torch.randn(m, n, generator=gen, dtype=DT)
        u = u / torch.linalg.norm(u) * L
        W1, Z = step(W, u)
        assert abs(distance(W, W1).item() - L) <= 1e-8 * L
        assert torch.linalg.norm(mobius_chart(W, W1, svd_parts(W)) - Z) <= 1e-8 * torch.linalg.norm(Z)


@pytest.mark.parametrize("shape", SHAPES)
def test_step_changes_every_timescale_by_at_most_exp_2delta(shape, gen):
    """A step of length delta moves every memory coordinate by at most delta, so every symmetric timescale
    (1 + sigma_i) / (1 - sigma_i) = exp(2 mu_i) changes by a factor in [exp(-2 delta), exp(2 delta)]."""
    m, n = shape
    worst = 0.0
    for _ in range(25):
        W = rand_ball(m, n, 5.0, gen)
        delta = 10 ** (3 * torch.rand(1, generator=gen).item() - 3)        # in [1e-3, 1]
        u = torch.randn(m, n, generator=gen, dtype=DT)
        W1, _ = step(W, u / torch.linalg.norm(u) * delta)
        log_ratio = 2 * (memory(W1) - memory(W))                              # log of the timescale ratios
        worst = max(worst, (log_ratio.abs().max() / (2 * delta)).item())
    assert worst <= 1 + 1e-7


@pytest.mark.parametrize("shape", SHAPES)
def test_memory_coordinates_are_1_lipschitz(shape, gen):
    """||mu(A) - mu(B)||_2 <= d(A, B), with equality for two points of one maximal flat."""
    m, n = shape
    for _ in range(25):
        A, B = rand_ball(m, n, 5.0, gen), rand_ball(m, n, 5.0, gen)
        assert torch.linalg.norm(memory(A) - memory(B)) <= distance(A, B) * (1 + 1e-9)
    p = min(m, n)
    U = torch.linalg.qr(torch.randn(m, p, generator=gen, dtype=DT))[0]
    V = torch.linalg.qr(torch.randn(n, p, generator=gen, dtype=DT))[0]
    x = torch.sort(4 * torch.rand(p, generator=gen, dtype=DT), descending=True).values
    y = torch.sort(4 * torch.rand(p, generator=gen, dtype=DT), descending=True).values
    A, B = (U * torch.tanh(x)) @ V.T, (U * torch.tanh(y)) @ V.T
    assert torch.isclose(distance(A, B), torch.linalg.norm(x - y), rtol=1e-8)


def test_boundary_is_at_infinite_distance():
    """d(0, W) = ||artanh sigma(W)||_2, which grows without bound as ||W||_2 -> 1."""
    E = torch.zeros(3, 4, dtype=DT)
    E[0, 0] = 1.0
    for r in [0.5, 2.0, 5.0, 8.0]:
        assert math.isclose(radius0(math.tanh(r) * E).item(), r, rel_tol=1e-9)
    dists = [radius0((1 - 10.0 ** -k) * E).item() for k in range(1, 9)]
    assert all(b > a + 1.0 for a, b in zip(dists, dists[1:]))               # +log(10)/2 per decade
    assert dists[-1] > 9.0
