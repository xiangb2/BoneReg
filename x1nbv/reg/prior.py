"""Gaussian pose prior for MAP registration (brief 5.5: F_0 = prior precision; needed with few views).

Body k's pose T_k is written relative to its prior mean M_k as T_k = P_c(delta_k) M_k, with
P_c(omega, t) = [R(omega), c + t - R(omega) c] the decoupled perturbation about c = the body's
centroid at the prior mean (x1nbv.reg.pose). The prior is delta_k ~ N(0, diag(sigma_rot^2 I_3,
sigma_trans^2 I_3)), independent across bodies, so the negative log prior is
    sum_k 0.5 * (|omega_k|^2 / sigma_rot^2 + |t_k|^2 / sigma_trans^2).
With an isotropic rotation block only the rotation angle theta_k = |omega_k| is needed:
theta = atan2(|v|, (tr R - 1) / 2), v = vee(R - R^T) / 2 (smooth, and its square has a finite
gradient at the identity). t_k = t_D - c + R_D c for D = T_k M_k^{-1} = [R_D, t_D].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..geometry import invert_rigid


@dataclass
class PosePrior:
    mean: torch.Tensor  # (K, 4, 4) prior mean poses (world), float64
    centroids: torch.Tensor  # (K, 3) body centroids in the reference (CT) frame
    sigma_rot: float  # rad, per axis
    sigma_trans: float  # mm, per axis

    def to(self, device) -> "PosePrior":
        return PosePrior(self.mean.to(device, torch.float64), self.centroids.to(device, torch.float64), self.sigma_rot, self.sigma_trans)

    def pivots(self) -> torch.Tensor:
        """Centroids at the prior mean poses (K, 3)."""
        M = self.mean
        c = self.centroids.to(M)
        return (M[:, :3, :3] @ c[..., None])[..., 0] + M[:, :3, 3]

    def delta(self, T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(theta (K,), t (K, 3)): rotation angle and translation of T relative to the prior mean."""
        if self.mean.device != T.device or self.mean.dtype != T.dtype:
            return PosePrior(self.mean.to(T), self.centroids.to(T), self.sigma_rot, self.sigma_trans).delta(T)
        D = T @ invert_rigid(self.mean)
        R, tD = D[:, :3, :3], D[:, :3, 3]
        v = 0.5 * torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
        s = torch.sqrt((v * v).sum(-1) + 1e-30)
        cth = 0.5 * (torch.diagonal(R, dim1=-2, dim2=-1).sum(-1) - 1.0)
        theta = torch.atan2(s, cth)
        c = self.pivots().to(T)
        t = tD - c + (R @ c[..., None])[..., 0]
        return theta, t

    def neg_log(self, T: torch.Tensor) -> torch.Tensor:
        """Negative log prior (up to a constant), scalar."""
        theta, t = self.delta(T)
        return 0.5 * ((theta**2).sum() / self.sigma_rot**2 + (t * t).sum() / self.sigma_trans**2)

    def mahalanobis(self, T: torch.Tensor) -> torch.Tensor:
        """Per body sqrt(2 * neg log prior) (K,): how many prior sigmas T is from the mean."""
        theta, t = self.delta(T)
        return torch.sqrt(theta**2 / self.sigma_rot**2 + (t * t).sum(-1) / self.sigma_trans**2)
