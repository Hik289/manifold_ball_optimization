"""Geometry of the matrix ball B = {W in R^{m x n}: ||W||_2 < 1}.

The ball is the Riemannian symmetric space SO_0(m,n)/(SO(m) x SO(n)) with the
invariant metric g_W(X,Y) = tr[(I - W W^T)^{-1} X (I - W^T W)^{-1} Y^T].
Notation: P = I - W W^T, Q = I - W^T W.
"""
import torch

CAP = 1 - 1e-9


def eye_like(k, ref):
    return torch.eye(k, dtype=ref.dtype, device=ref.device)


def svd_parts(W, cap=CAP):
    """Thin SVD of W with singular values capped below 1, plus the four
    square-root factors P^{1/2}, Q^{1/2}, P^{-1/2}, Q^{-1/2}."""
    m, n = W.shape
    U, s, Vh = torch.linalg.svd(W, full_matrices=False)
    s = s.clamp(max=cap)
    c = torch.sqrt((1 - s) * (1 + s))
    V = Vh.mT
    Ph = eye_like(m, W) + (U * (c - 1)) @ U.mT
    Qh = eye_like(n, W) + (V * (c - 1)) @ V.mT
    Pih = eye_like(m, W) + (U * (1 / c - 1)) @ U.mT
    Qih = eye_like(n, W) + (V * (1 / c - 1)) @ V.mT
    return dict(U=U, s=s, Vh=Vh, Ph=Ph, Qh=Qh, Pih=Pih, Qih=Qih)


def exp0(X):
    """Riemannian exponential at the origin: U tanh(S) V^T."""
    U, s, Vh = torch.linalg.svd(X, full_matrices=False)
    return (U * torch.tanh(s)) @ Vh, (U, s, Vh)


def log0(W, cap=CAP):
    U, s, Vh = torch.linalg.svd(W, full_matrices=False)
    return (U * torch.atanh(s.clamp(max=cap))) @ Vh


def radius0(W, cap=CAP):
    """Geodesic distance d(0, W) = ||artanh sigma(W)||_2."""
    s = torch.linalg.svdvals(W).clamp(max=cap)
    return torch.linalg.vector_norm(torch.atanh(s))


def mobius_add(W, Z, parts):
    """phi_{-W}(Z) = W + P^{1/2} Z (I + W^T Z)^{-1} Q^{1/2} (inverse-free)."""
    n = W.shape[1]
    return W + parts['Ph'] @ Z @ torch.linalg.solve(eye_like(n, W) + W.mT @ Z, parts['Qh'])


def mobius_chart(A, W, partsA):
    """phi_A(W) = P_A^{-1/2} (W - A) (I - A^T W)^{-1} Q_A^{1/2}: isometry with phi_A(A) = 0."""
    n = A.shape[1]
    return partsA['Pih'] @ (W - A) @ torch.linalg.solve(eye_like(n, A) - A.mT @ W, partsA['Qh'])


def distance(A, B):
    pA = svd_parts(A)
    return radius0(mobius_chart(A, B, pA))


def transport_rotations(W0, Z, Zsvd, parts0, parts1, reortho=True):
    """Orthogonal (U_k, V_k) with dk(X) = U_k X V_k^T: parallel transport along the
    geodesic from W0 to W1 = phi_{-W0}(Z), written in the Moebius origin charts."""
    m, n = W0.shape
    Uz, sz, Vhz = Zsvd  # Z = Uz tanh(sz) Vhz up to sign handled by caller
    tz = torch.tanh(sz).clamp(max=CAP)
    cz = 1 / torch.sqrt((1 - tz) * (1 + tz))
    PihZ = eye_like(m, W0) + (Uz * (cz - 1)) @ Uz.mT
    Vz = Vhz.mT
    QihZ = eye_like(n, W0) + (Vz * (cz - 1)) @ Vz.mT
    Uk = parts1['Ph'] @ parts0['Pih'] @ (eye_like(m, W0) + W0 @ Z.mT) @ PihZ
    Vk = parts1['Qh'] @ parts0['Qih'] @ (eye_like(n, W0) + W0.mT @ Z) @ QihZ
    if reortho:
        a, _, b = torch.linalg.svd(Uk); Uk = a @ b
        a, _, b = torch.linalg.svd(Vk); Vk = a @ b
    return Uk, Vk
