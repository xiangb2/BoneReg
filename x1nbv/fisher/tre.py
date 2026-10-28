"""Target registration error from a pose covariance (brief Section 5.6) and from estimated poses.

Body k with perturbation xi_k = (omega, t) about its centroid c moves a target q by
omega x (q - c) + t = A_q xi_k to first order, A_q = [-[q - c]_x, I_3]. With Sigma_kk the 6 x 6
covariance block, Cov_q = A_q Sigma_kk A_q^T and the predicted RMS TRE at q is sqrt(tr Cov_q)
(times the calibration alpha, applied by the caller).
"""

from __future__ import annotations

import torch

from ..reg.pose import hat, pivot_transform


def point_jacobian(q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """(M, 3) targets, (3,) pivot -> (M, 3, 6) = [-[q - c]_x, I]."""
    A = torch.zeros(q.shape[0], 3, 6, dtype=q.dtype, device=q.device)
    A[:, :, :3] = -hat(q - c)
    A[:, :, 3:] = torch.eye(3, dtype=q.dtype, device=q.device)
    return A


def target_covariances(sigma_kk: torch.Tensor, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """(6, 6), (M, 3), (3,) -> (M, 3, 3)."""
    A = point_jacobian(q, c.to(q))
    return A @ sigma_kk.to(q) @ A.transpose(1, 2)


def mean_square_tre(sigma_kk: torch.Tensor, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Mean over targets of tr(Cov_q): the predicted mean squared TRE of the body (mm^2)."""
    return torch.diagonal(target_covariances(sigma_kk, q, c), dim1=-2, dim2=-1).sum(-1).mean()


def tre_metric(q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """(6, 6) M = mean over targets of A_q^T A_q: a pose error xi gives mean squared TRE xi^T M xi
    (first order), so the predicted mean squared TRE is tr(M Sigma_kk)."""
    A = point_jacobian(q, c.to(q))
    return (A.transpose(1, 2) @ A).mean(0)


def mean_square_tre_rel_se(sigma_kk: torch.Tensor, q: torch.Tensor, c: torch.Tensor, n: int) -> torch.Tensor:
    """Relative standard error of an n-draw empirical mean squared TRE when xi ~ N(0, sigma_kk).

    Var(xi^T M xi) = 2 tr((M Sigma)^2), so se / mean = sqrt(2 tr((M Sigma)^2) / n) / tr(M Sigma):
    the sampling spread of a Monte Carlo msTRE ratio if the prediction were exact.
    """
    MS = tre_metric(q, c) @ sigma_kk.to(q)
    return torch.sqrt(2 * torch.trace(MS @ MS) / n) / torch.trace(MS)


def rms_tre(sigma_kk: torch.Tensor, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """(M,) predicted RMS TRE per target, sqrt(tr Cov_q)."""
    return torch.diagonal(target_covariances(sigma_kk, q, c), dim1=-2, dim2=-1).sum(-1).sqrt()


def pose_tre(T_est: torch.Tensor, T_true: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Exact TRE per target, |T_est q - T_true q|: (4, 4), (4, 4), (M, 3) reference-frame targets -> (M,)."""
    D = (T_est - T_true).to(q)
    return (q @ D[:3, :3].T + D[:3, 3]).norm(dim=-1)


def displacement(xi: torch.Tensor, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exact displacement of targets under xi about c: (..., 6), (M, 3), (3,) -> (..., M, 3)."""
    T = pivot_transform(xi[..., :3], xi[..., 3:], c.to(xi))  # (..., 4, 4)
    q = q.to(xi)
    moved = torch.einsum("...ab,mb->...ma", T[..., :3, :3], q) + T[..., None, :3, 3]
    return moved - q
