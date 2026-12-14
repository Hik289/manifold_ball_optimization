import os
import sys

import pytest
import torch

# the tests run without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

DT = torch.float64


def rand_orth(k, gen):
    q, r = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=DT))
    return q * torch.sign(torch.diagonal(r))


def rand_ball(m, n, mu_max, gen):
    """A point of the ball with random singular vectors and memory coordinates in [0, mu_max]."""
    p = min(m, n)
    mu = mu_max * torch.rand(p, generator=gen, dtype=DT)
    U = rand_orth(m, gen)[:, :p]
    V = rand_orth(n, gen)[:, :p]
    return (U * torch.tanh(mu)) @ V.T


def memory(W):
    """Memory coordinates mu_i = artanh sigma_i(W), sorted in decreasing order."""
    return torch.atanh(torch.linalg.svdvals(W).clamp(max=1 - 1e-15))


@pytest.fixture
def gen():
    return torch.Generator().manual_seed(0)
