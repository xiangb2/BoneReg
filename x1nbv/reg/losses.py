"""Image similarity (brief Section 5.2): xvr's gmNCC, re-implemented dtype-agnostic.

gmNCC = beta * (0.5 NCC_global + 0.5 NCC_9x9) + (1 - beta) * NCC_11x11(Sobel x, Sobel y), beta = 0.5.
Definitions follow diffdrr.metrics exactly (xvr's defaults: Sobel without blur, zero padding,
population variance, eps = 1e-5 added to each variance; patch NCC = mean over all overlapping
stride-1 patches of the per-patch NCC). `tests/test_losses.py` checks equality with xvr's module.
Differences from xvr: the computation stays in the input dtype (diffdrr's Sobel weights are float32),
so float64 gradient checks work. Similarities are in [-1, 1]; the registration loss is 1 - gmNCC.

`standardize=True` (used from M3 on, DECISIONS.md) first maps each image to zero mean and unit
population std over the whole image. Every NCC term is invariant to gain and offset except through
eps; after standardization eps is a fixed fraction (1e-5) of the global image variance, so the loss
is exactly invariant to the gain and offset of either image. `standardize=False` is xvr's gmNCC.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_SOBEL = torch.tensor(
    [[[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]]
)[:, None]  # (2, 1, 3, 3): x- and y-gradient, as in diffdrr.metrics.Sobel


def to_patches(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, C * (H - p + 1) * (W - p + 1), p, p), every stride-1 patch."""
    B = x.shape[0]
    x = x.unfold(2, patch, 1).unfold(3, patch, 1)  # (B, C, H', W', p, p)
    return x.reshape(B, -1, patch, patch)


def _standardize(x: torch.Tensor, eps: float) -> torch.Tensor:
    mu = x.mean(dim=(-1, -2), keepdim=True)
    var = x.var(dim=(-1, -2), keepdim=True, correction=0) + eps
    return (x - mu) / var.sqrt()


def ncc(
    x: torch.Tensor, y: torch.Tensor, patch: int | None = None, eps: float = 1e-5, y_extra_var: float = 0.0
) -> torch.Tensor:
    """NCC per batch element, (B, C, H, W) x2 -> (B,). Global when `patch` is None.

    `y_extra_var` is added to every variance of y (on top of eps). It is 0 for registration; the
    Fisher module sets it to the expected noise variance to linearize the loss around a noisy
    measurement (x1nbv.fisher.fisher, "noise-aware").
    """
    if patch is not None:
        x, y = to_patches(x, patch), to_patches(y, patch)
    _, c, h, w = x.shape
    return (_standardize(x, eps) * _standardize(y, eps + y_extra_var)).sum(dim=(1, 2, 3)) / (c * h * w)


def sobel(x: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) -> (B, 2, H, W) Sobel gradients with zero padding."""
    return F.conv2d(x, _SOBEL.to(dtype=x.dtype, device=x.device), padding=1)


def global_standardize(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W): zero mean, unit population std per batch element (over C, H, W)."""
    mu = x.mean(dim=(-3, -2, -1), keepdim=True)
    sd = x.std(dim=(-3, -2, -1), correction=0, keepdim=True)
    return (x - mu) / sd


class GMNCC(torch.nn.Module):
    """xvr's gradient-multiscale NCC similarity, (B, 1, H, W) x2 -> (B,)."""

    def __init__(
        self,
        mncc_patch: int = 9,
        gncc_patch: int = 11,
        beta: float = 0.5,
        eps: float = 1e-5,
        standardize: bool = False,
        y_noise_var: tuple[float, float] = (0.0, 0.0),
    ):
        super().__init__()
        self.mncc_patch, self.gncc_patch, self.beta, self.eps = mncc_patch, gncc_patch, beta, eps
        self.standardize = standardize
        # extra y-side variance (intensity terms, gradient terms); nonzero only in the Fisher module
        self.y_noise_var = (float(y_noise_var[0]), float(y_noise_var[1]))

    def mncc(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        s = self.y_noise_var[0]
        return 0.5 * ncc(x, y, None, self.eps, s) + 0.5 * ncc(x, y, self.mncc_patch, self.eps, s)

    def gncc(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return ncc(sobel(x), sobel(y), self.gncc_patch, self.eps, self.y_noise_var[1])

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.standardize:
            x, y = global_standardize(x), global_standardize(y)
        return self.beta * self.mncc(x, y) + (1.0 - self.beta) * self.gncc(x, y)


class NCC(torch.nn.Module):
    """Global NCC similarity (B, 1, H, W) x2 -> (B,): the profiled Gaussian likelihood's loss."""

    def __init__(self, eps: float = 1e-5, standardize: bool = True, y_noise_var: float = 0.0):
        super().__init__()
        self.eps, self.standardize, self.y_noise_var = eps, standardize, float(y_noise_var)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.standardize:
            x, y = global_standardize(x), global_standardize(y)
        return ncc(x, y, None, self.eps, self.y_noise_var)


SOBEL_GAIN = float((_SOBEL[0] ** 2).sum())  # 12: variance gain of each Sobel channel for white noise
