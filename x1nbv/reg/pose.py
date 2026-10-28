"""Per-fragment rigid pose parameterization (brief Section 5.1).

xi_k = (omega_k, t_k) in R^6 (radians, mm) is a left perturbation about the pivot c_k in world:
    T_k = P(c_k) [R(omega_k), t_k] P(c_k)^{-1} T_k^0 = [R, c_k + t_k - R c_k] T_k^0,
with R = exp([omega]_x) (Rodrigues). The rotation and translation are decoupled (not the se(3)
exponential), so the pivot moves by exactly t_k and a point q moves to first order by
omega x (q - c_k) + t_k, matching A_q = [-[q - c_k]_x, I_3] in the TRE model (5.6). When T_k^0 is not
the identity, pass the pivot at its current position (T_k^0 applied to the reference centroid).
"""

from __future__ import annotations

import torch


def hat(w: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix [w]_x."""
    z = torch.zeros_like(w[..., 0])
    return torch.stack(
        [
            torch.stack([z, -w[..., 2], w[..., 1]], -1),
            torch.stack([w[..., 2], z, -w[..., 0]], -1),
            torch.stack([-w[..., 1], w[..., 0], z], -1),
        ],
        -2,
    )


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula, (..., 3) -> (..., 3, 3); smooth (and differentiable) at w = 0."""
    th2 = (w * w).sum(-1)
    small = th2 < 1e-8
    th2_safe = torch.where(small, torch.ones_like(th2), th2)
    th = th2_safe.sqrt()
    a = torch.where(small, 1.0 - th2 / 6.0 + th2 * th2 / 120.0, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24.0 + th2 * th2 / 720.0, (1.0 - torch.cos(th)) / th2_safe)
    K = hat(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape)
    return eye + a[..., None, None] * K + b[..., None, None] * (K @ K)


def pivot_transform(omega: torch.Tensor, t: torch.Tensor, pivot: torch.Tensor) -> torch.Tensor:
    """[R(omega), pivot + t - R pivot] as (..., 4, 4); shapes broadcast over the leading dims."""
    omega, t, pivot = torch.broadcast_tensors(omega, t, pivot)
    R = so3_exp(omega)
    trans = pivot + t - (R @ pivot[..., None])[..., 0]
    top = torch.cat([R, trans[..., None]], -1)
    bottom = torch.zeros_like(top[..., :1, :])
    bottom[..., 0, 3] = 1.0
    return torch.cat([top, bottom], -2)


def fragment_poses(xi: torch.Tensor, pivots: torch.Tensor, base: torch.Tensor | None = None) -> torch.Tensor:
    """World poses T_k (..., K, 4, 4) from xi (..., K, 6) = (omega, t), pivots (K, 3), base T_k^0 (K, 4, 4)."""
    T = pivot_transform(xi[..., :3], xi[..., 3:], pivots.to(xi.dtype))
    if base is not None:
        T = T @ base.to(T.dtype)
    return T
