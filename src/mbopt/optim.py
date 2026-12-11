"""Optimizers on the matrix ball and constraint-handling baselines."""
import math
import torch
from .ball import svd_parts, exp0, mobius_add, transport_rotations, eye_like


class BALM(torch.optim.Optimizer):
    """BALM (boundary-aware long-memory optimization): Adam-type moments in the Moebius chart of the
    current iterate on the matrix ball {W : ||W||_2 < radius}.

    One step for a weight W (divided by the radius rho) with Euclidean gradient G:
      1. chart gradient    xi = rho P^{1/2} G Q^{1/2},  P = I - W W^T,  Q = I - W^T W
      2. moments           m <- b1 m + (1 - b1) xi                 (first moment, Moebius frame)
                           v <- b2 v + (1 - b2) ||xi||_F^2 / (mn)  (scalar second moment)
      3. geodesic step     u = m_hat / (sqrt(v_hat) + eps) = U S V^T,  Z = Exp_0(-lr u) = -U tanh(lr S) V^T
      4. Moebius addition  W <- W (+) Z = W + P^{1/2} Z (I + W^T Z)^{-1} Q^{1/2}
    Every iterate satisfies ||W||_2 < rho for any step size.

    Options beyond those of torch.optim.Adam:
      radius     the constraint radius rho
      transport  False (default, the method of the paper): the first moment stays in the
                 path-independent Moebius frame; True: it is parallel-transported along each step
      second     'scalar' (default, rotation invariant) or 'elem' (entrywise, an ablation)
      mu_max     cap on the memory coordinates mu_i = artanh sigma_i(W) (default 7); None disables it
      compute_dtype, compute_device
                 the small matrix computations run in this precision (float64) and on this device;
                 a float64 master copy of W is kept between steps
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, radius=1.0,
                 second='scalar', transport=False, weight_decay=0.0,
                 compute_dtype=torch.float64, compute_device=None, mu_max=7.0):
        defaults = dict(lr=lr, betas=betas, eps=eps, radius=radius, second=second,
                        transport=transport, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.cdt = compute_dtype
        self.cdev = compute_device
        self.mu_max = mu_max

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, (b1, b2), eps, rho = g['lr'], g['betas'], g['eps'], g['radius']
            for p in g['params']:
                if p.grad is None:
                    continue
                dev = self.cdev or p.device
                st = self.state[p]
                G = (p.grad.detach() * rho).to(dev, self.cdt)
                W32 = p.detach()
                if st.get('W64') is not None and torch.equal(st['W32'], W32):
                    W = st['W64']; parts = st['parts']          # float64 master copy
                else:
                    W = (W32 / rho).to(dev, self.cdt); parts = svd_parts(W)
                xi = parts['Ph'] @ G @ parts['Qh']
                if g['weight_decay'] > 0:
                    xi = xi + g['weight_decay'] * (parts['U'] * torch.atanh(parts['s'])) @ parts['Vh']
                if 't' not in st:
                    st['t'] = 0
                    st['m'] = torch.zeros_like(xi)
                    st['v'] = torch.zeros_like(xi) if g['second'] == 'elem' else torch.zeros((), dtype=self.cdt, device=dev)
                st['t'] += 1
                t = st['t']
                st['m'].mul_(b1).add_(xi, alpha=1 - b1)
                if g['second'] == 'elem':
                    st['v'].mul_(b2).addcmul_(xi, xi, value=1 - b2)
                else:
                    st['v'].mul_(b2).add_((xi * xi).mean(), alpha=1 - b2)
                mhat = st['m'] / (1 - b1 ** t)
                vhat = st['v'] / (1 - b2 ** t)
                u = mhat / (vhat.sqrt() + eps)
                Z, (Uu, su, Vhu) = exp0(-lr * u)
                W1 = mobius_add(W, Z, parts)
                parts1 = svd_parts(W1)
                if g['transport']:
                    Uk, Vk = transport_rotations(W, Z, (Uu, su, Vhu), parts, parts1, reortho=False)
                    st['m'] = Uk @ st['m'] @ Vk.mT
                    if g['second'] == 'elem':   # diagonal transport of the entrywise second moment
                        st['v'] = (Uk * Uk) @ st['v'] @ (Vk * Vk).mT
                if self.mu_max is not None and parts1['s'].max() > math.tanh(self.mu_max):
                    s_c = parts1['s'].clamp(max=math.tanh(self.mu_max))
                    W1 = (parts1['U'] * s_c) @ parts1['Vh']; parts1 = svd_parts(W1)
                st['W64'] = W1
                st['parts'] = parts1
                p.copy_((W1 * rho).to(p.device, p.dtype))
                st['W32'] = p.detach().clone()
        return loss


class BallRSGD(torch.optim.Optimizer):
    """Riemannian heavy-ball on the matrix ball (exact geodesic + parallel transport)."""

    def __init__(self, params, lr=1e-2, momentum=0.9, radius=1.0, compute_dtype=torch.float64):
        super().__init__(params, dict(lr=lr, momentum=momentum, radius=radius))
        self.cdt = compute_dtype

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            rho = g['radius']
            for p in g['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                W = (p.detach() / rho).to(self.cdt)
                G = (p.grad.detach() * rho).to(self.cdt)
                parts = svd_parts(W)
                xi = parts['Ph'] @ G @ parts['Qh']
                if 'm' not in st:
                    st['m'] = torch.zeros_like(xi)
                st['m'].mul_(g['momentum']).add_(xi)
                Z, (Uu, su, Vhu) = exp0(-g['lr'] * st['m'])
                W1 = mobius_add(W, Z, parts)
                parts1 = svd_parts(W1)
                Uk, Vk = transport_rotations(W, Z, (Uu, su, Vhu), parts, parts1)
                st['m'] = Uk @ st['m'] @ Vk.mT
                p.copy_((W1 * rho).to(p.dtype))


# ---------------------------------------------------------------- baselines
@torch.no_grad()
def project_spectral(p, cap):
    """Euclidean projection onto {||W||_2 <= cap} (clip singular values)."""
    U, s, Vh = torch.linalg.svd(p.detach().double().cpu(), full_matrices=False)
    p.copy_(((U * s.clamp(max=cap)) @ Vh).to(p.device, p.dtype))


def spectral_soft(V, cap):
    """i-ResNet style spectral normalization: W = V * min(1, cap / sigma_max(V))."""
    smax = torch.linalg.matrix_norm(V, 2)
    return V * torch.clamp(cap / smax, max=1.0)


class _SymFun(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, f, fp):
        w, Q = torch.linalg.eigh(M)
        fw = f(w)
        ctx.save_for_backward(w, Q, fw)
        ctx.fp = fp
        return (Q * fw) @ Q.mT

    @staticmethod
    def backward(ctx, gout):
        w, Q, fw = ctx.saved_tensors
        dw = w[:, None] - w[None, :]
        df = fw[:, None] - fw[None, :]
        same = dw.abs() < 1e-9 * (1 + w.abs().max())
        F = torch.where(same, ctx.fp(w)[:, None].expand_as(dw),
                        df / torch.where(same, torch.ones_like(dw), dw))
        G = Q.mT @ ((gout + gout.mT) / 2) @ Q
        return Q @ (F * G) @ Q.mT, None, None


def _g(x):
    r = torch.sqrt(torch.clamp(x, min=0))
    small = r < 1e-4
    rs = torch.where(small, torch.ones_like(r), r)
    return torch.where(small, 1 - x / 3 + 2 * x * x / 15, torch.tanh(rs) / rs)


def _gp(x):
    r = torch.sqrt(torch.clamp(x, min=0))
    small = r < 1e-3
    rs = torch.where(small, torch.ones_like(r), r)
    th = torch.tanh(rs)
    val = (rs * (1 - th * th) - th) / (2 * rs ** 3)
    return torch.where(small, -1.0 / 3 + 4 * x / 15, val)


def exp_chart(V):
    """Fixed exponential chart onto the ball: W = Exp_0(V) = V g(V^T V)."""
    Vd = V.double()
    return (Vd @ _SymFun.apply(Vd.mT @ Vd, _g, _gp)).to(V.dtype)


def orthogonal_exp(S):
    """expRNN-style orthogonal map W = expm(S - S^T)."""
    return torch.linalg.matrix_exp(S - S.mT)


# Earlier versions of this code called the optimizer MobiusAdam and CorrelationAdam; both names are kept as aliases.
CorrelationAdam = BALM
MobiusAdam = BALM
