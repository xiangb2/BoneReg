"""Fisher information and loss curvature for multi-body registration (brief Section 5.5).

Jacobians enter as J (B, p, H, W): B views, p = 6K parameters (see `flat`). All results are (B, p, p),
summed over pixels; accumulate over views by summing over B. Computations run in float64.

Models
- `gaussian_information`: J^T W J, W = per-pixel inverse noise variance (known gain/offset);
  `poisson_weights` gives W = N0 exp(-p) for -log of Poisson counts with mean N0 exp(-p).
- `profiled_information`: J^T (I - P) J / sigma^2, P the projector onto span{1, x}: the Fisher
  information of y = a x(xi) + b + n, n ~ N(0, sigma^2 I), with gain a and offset b profiled out
  (equals the Schur complement of the (xi, a, b) Fisher information over (a, b), at a = 1).
- `ncc_hessian`, `gmncc_hessian`: the exact Hessian w.r.t. xi of the registration loss
  1 - NCC (global or mean over all stride-1 patches), and of xvr's 1 - gmNCC, at a noise-free
  optimum y = x, in the Gauss-Newton form J^T (d^2 L / dx^2) J. Per patch with n pixels, centred
  patch X (variance m) and q = m + eps (the loss's eps, added to both variances):
      d^2 (1 - NCC_p) / dx^2 = m / (n q^2) [I - P_p + (3 eps / q) u u^T]
  with u = X / |X| and P_p = 11^T / n + u u^T; for eps -> 0 this is (I - P_p) / (n m), the brief's
  NCC-profiled form. Patch sums are computed with box filters (all stride-1 patches).
  With `loss.standardize`, images are globally standardized before the loss; J is mapped through
  that step (`standardize_jacobian`). Neglected: the curvature of the standardization itself, which
  is multiplied by dL/dx = O(eps / q) at the optimum; the autograd versions below include it.
- `loss_hessian_autograd`, `score_matrix_autograd`: J^T (d^2 L/dx^2) J and A = J^T d^2 L/(dx dy) by
  automatic differentiation of the loss only (renders are not differentiated twice). With noise
  y = x + n, the M-estimator error is xi_hat ~ -H^{-1} A n, so its covariance is the sandwich
  H^{-1} (A Cov(n) A^T) H^{-1} (`sandwich`).
- Noise-aware linearization (`noise_aware`): every NCC term divides by the measured image's own
  (patch) standard deviation, which noise inflates from sqrt(q) to about sqrt(q + s^2), s^2 the
  noise variance. Linearizing at y = x ignores this and over-weights low-contrast patches, whose
  measured variance is mostly noise. Adding s^2 to the y-side variances before differentiating
  (losses.ncc `y_extra_var`) scales each patch's Hessian by sqrt(q / (q + s^2)) and its score by
  the same factor, which is the first-order behaviour of the loss around a noisy measurement.

Helpers: `schur_complement` (untracked camera nuisance), `prior_precision`, `autocorrelation_area`
(effective sample count N_eff = N / kappa for correlated residuals).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from ..reg.losses import GMNCC, NCC, SOBEL_GAIN, global_standardize, sobel

f64 = torch.float64


def flat(J: torch.Tensor) -> torch.Tensor:
    """(V, K, 6, H, W) -> (V, 6K, H, W), parameter order (body, omega/t)."""
    V, K, S, H, W = J.shape
    return J.reshape(V, K * S, H, W)


def _gram(A: torch.Tensor, B: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """sum over trailing dims of A_i B_j (w): (b, p, ...), (b, q, ...) -> (b, p, q)."""
    A, B = A.flatten(2), B.flatten(2)
    if w is not None:
        A = A * w.flatten(1)[:, None]
    return A @ B.transpose(1, 2)


# --------------------------------------------------------------------------------------------
# Gaussian models
# --------------------------------------------------------------------------------------------


def poisson_weights(line_integral: torch.Tensor, n0: float) -> torch.Tensor:
    """1 / Var(-log I) for I ~ Poisson(n0 exp(-p)), to first order: n0 exp(-p)."""
    return n0 * torch.exp(-line_integral.to(f64))


def gaussian_information(J: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """J^T diag(w) J: J (B, p, H, W), weights (B, H, W) -> (B, p, p)."""
    J = J.to(f64)
    return _gram(J, J, weights.to(f64))


def profiled_information(J: torch.Tensor, x: torch.Tensor, sigma2: float | torch.Tensor = 1.0, kappa: float = 1.0) -> torch.Tensor:
    """J^T (I - P) J / (sigma^2 kappa), P = projector onto span{1, x}; x (B, H, W)."""
    J, x = J.to(f64), x.to(f64)
    N = x.shape[-1] * x.shape[-2]
    Jc = J - J.mean((-2, -1), keepdim=True)
    u = global_standardize(x[:, None])[:, 0]  # zero mean, |u|^2 = N
    Ju = (Jc * u[:, None]).sum((-2, -1))  # (B, p)
    G = _gram(Jc, Jc) - Ju[:, :, None] * Ju[:, None, :] / N
    s2 = torch.as_tensor(sigma2, dtype=f64, device=J.device).reshape(-1, 1, 1)
    return G / (s2 * kappa)


# --------------------------------------------------------------------------------------------
# NCC-family loss Hessians (closed form)
# --------------------------------------------------------------------------------------------


def standardize_jacobian(J: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Jacobian and image after global standardization x_s = (x - mean) / std (population std).

    d x_s = [C dx - u (u^T dx) / N] / s, with C the centring and u = x_s.
    """
    J, x = J.to(f64), x.to(f64)
    N = x.shape[-1] * x.shape[-2]
    s = x.std(dim=(-2, -1), correction=0, keepdim=True)  # (B, 1, 1)
    u = (x - x.mean((-2, -1), keepdim=True)) / s
    Jc = J - J.mean((-2, -1), keepdim=True)
    proj = (Jc * u[:, None]).sum((-2, -1), keepdim=True) / N  # (B, p, 1, 1)
    return (Jc - proj * u[:, None]) / s[:, None], u


def _box(z: torch.Tensor, P: int) -> torch.Tensor:
    """Sums over every P x P window (stride 1, valid): (B, C, H, W) -> (B, C, H-P+1, W-P+1)."""
    return F.avg_pool2d(z, P, stride=1) * (P * P)


def _box_adjoint(w: torch.Tensor, P: int) -> torch.Tensor:
    """Adjoint of `_box` for one channel: per pixel, the sum of w over the windows containing it."""
    ones = torch.ones(1, 1, P, P, dtype=w.dtype, device=w.device)
    return F.conv_transpose2d(w, ones)


def ncc_hessian(
    J: torch.Tensor, x: torch.Tensor, patch: int | None, eps: float = 1e-5, y_extra_var: float = 0.0
) -> torch.Tensor:
    """Hessian w.r.t. xi of (1 - NCC) at y = x (mean over all stride-1 patches if `patch`).

    J (B, p, H, W), x (B, H, W) -> (B, p, p). Matches `x1nbv.reg.losses.ncc` (population variance,
    eps added to each variance, `y_extra_var` added to the y-side variances). Per patch the y-side
    normalizer is sigma_Y = sqrt(q + y_extra_var), q = m + eps, and
        d^2 (1 - NCC_p)/dx^2 = m / (n sigma_Y q^{3/2}) [C + (2 - 3 m / q) u u^T].
    """
    J, x = J.to(f64), x.to(f64)
    if patch is None:
        n = x.shape[-1] * x.shape[-2]
        xb = x.mean((-2, -1))  # (B,)
        m = x.var(dim=(-2, -1), correction=0)
        q = m + eps
        sy = torch.sqrt(q + y_extra_var)
        S = J.sum((-2, -1))  # (B, p)
        D = (J * x[:, None]).sum((-2, -1)) - xb[:, None] * S
        w = (m / (n * sy * q**1.5))[:, None, None]
        c = ((1 - 3 * eps / q) / (n * n * sy * q**1.5))[:, None, None]
        G = _gram(J, J)
        return w * (G - S[:, :, None] * S[:, None, :] / n) - c * D[:, :, None] * D[:, None, :]
    P = int(patch)
    n = P * P
    x1 = x[:, None]
    xb = _box(x1, P) / n  # (B, 1, H', W')
    m = (_box(x1 * x1, P) / n - xb * xb).clamp_min(0.0)
    q = m + eps
    sy = torch.sqrt(q + y_extra_var)
    w = m / (n * sy * q**1.5)
    c = (1 - 3 * eps / q) / (n * n * sy * q**1.5)
    n_patches = w.shape[-1] * w.shape[-2]
    G = _gram(J, J, _box_adjoint(w, P)[:, 0])
    S = _box(J, P)  # (B, p, H', W')
    D = _box(J * x1, P) - xb * S
    H = G - _gram(S, S, w[:, 0] / n) - _gram(D, D, c[:, 0])
    return H / n_patches


def _sobel_jacobian(J: torch.Tensor) -> torch.Tensor:
    """(B, p, H, W) -> (B, p, 2, H, W): Sobel of every column (linear, so it commutes with d/dxi)."""
    B, p, H, W = J.shape
    return sobel(J.reshape(B * p, 1, H, W)).reshape(B, p, 2, H, W)


def gmncc_hessian(J: torch.Tensor, x: torch.Tensor, loss: GMNCC, parts: bool = False):
    """Hessian of 1 - gmNCC w.r.t. xi at y = x: beta (0.5 H_global + 0.5 H_patch) + (1 - beta) H_grad.

    The gradient term is the mean over the patches of both Sobel channels. With `parts`, also return
    the three component Hessians.
    """
    J, x = J.to(f64), x.to(f64)
    if loss.standardize:
        J, x = standardize_jacobian(J, x)
    s_int, s_grad = loss.y_noise_var
    Hg = ncc_hessian(J, x, None, loss.eps, s_int)
    Hp = ncc_hessian(J, x, loss.mncc_patch, loss.eps, s_int)
    Jg, xg = _sobel_jacobian(J), sobel(x[:, None])
    Hd = 0.5 * sum(ncc_hessian(Jg[:, :, c], xg[:, c], loss.gncc_patch, loss.eps, s_grad) for c in range(2))
    H = loss.beta * (0.5 * Hg + 0.5 * Hp) + (1 - loss.beta) * Hd
    return (H, {"global": Hg, "patch": Hp, "grad": Hd}) if parts else H


def loss_hessian(J: torch.Tensor, x: torch.Tensor, loss: torch.nn.Module) -> torch.Tensor:
    """Closed-form Gauss-Newton Hessian of 1 - similarity at y = x for GMNCC or global NCC."""
    if isinstance(loss, GMNCC):
        return gmncc_hessian(J, x, loss)
    if isinstance(loss, NCC):
        J, x = J.to(f64), x.to(f64)
        if loss.standardize:
            J, x = standardize_jacobian(J, x)
        return ncc_hessian(J, x, None, loss.eps, loss.y_noise_var)
    raise TypeError(f"no closed-form Hessian for {type(loss).__name__}")


def noise_aware(loss: torch.nn.Module, rel_noise_var: float, grad_gain: float = SOBEL_GAIN) -> torch.nn.Module:
    """Copy of `loss` linearized around a noisy measurement (white noise).

    rel_noise_var = noise variance / variance of the DRR (the standardized images' units). The
    gradient terms see the noise filtered by Sobel, whose variance gain for white noise is 12. For
    correlated noise pass the measured gains (variance of the standardized residual and of its Sobel).
    """
    if isinstance(loss, GMNCC):
        return GMNCC(
            loss.mncc_patch, loss.gncc_patch, loss.beta, loss.eps, loss.standardize,
            (rel_noise_var, grad_gain * rel_noise_var),
        )
    if isinstance(loss, NCC):
        return NCC(loss.eps, loss.standardize, rel_noise_var)
    raise TypeError(type(loss).__name__)


# --------------------------------------------------------------------------------------------
# Autograd versions (verification; noise propagation for the sandwich covariance)
# --------------------------------------------------------------------------------------------


def _loss_fn(loss: torch.nn.Module, y: torch.Tensor):
    return lambda z: 1.0 - loss(z[None, None], y[None, None])[0]


def loss_hessian_autograd(J: torch.Tensor, x: torch.Tensor, loss: torch.nn.Module) -> torch.Tensor:
    """J^T (d^2 L / dx^2) J at y = x, by Hessian-vector products of the loss (B, p, p)."""
    J, x = J.to(f64), x.to(f64)
    out = []
    for b in range(x.shape[0]):
        L = _loss_fn(loss, x[b].detach())
        g = torch.func.grad(L)
        hv = [torch.func.jvp(g, (x[b],), (J[b, j],))[1] for j in range(J.shape[1])]
        Hv = torch.stack(hv)  # (p, H, W)
        out.append(J[b].flatten(1) @ Hv.flatten(1).T)
    H = torch.stack(out)
    return 0.5 * (H + H.transpose(1, 2))


def score_matrix_autograd(J: torch.Tensor, x: torch.Tensor, loss: torch.nn.Module, chunk_size: int | None = 8) -> torch.Tensor:
    """A = J^T d^2 L / (dx dy) at y = x, (B, p, H*W): the xi-gradient of the loss is A n for y = x + n."""
    J, x = J.to(f64), x.to(f64)
    out = []
    for b in range(x.shape[0]):
        xb = x[b].detach()

        def score(y):
            gx = torch.func.grad(lambda z: 1.0 - loss(z[None, None], y[None, None])[0])(xb)
            return (J[b] * gx).sum((-2, -1))  # (p,)

        out.append(torch.func.jacrev(score, chunk_size=chunk_size)(xb.clone()).flatten(1))  # (p, H*W)
    return torch.stack(out)


def score_covariance(A: torch.Tensor, sigma2: float | torch.Tensor) -> torch.Tensor:
    """Cov of the score for white noise of variance sigma2 per pixel: sigma2 A A^T, (B, p, p)."""
    s2 = torch.as_tensor(sigma2, dtype=f64, device=A.device).reshape(-1, 1, 1)
    return s2 * (A @ A.transpose(1, 2))


def sandwich(H: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """H^{-1} V H^{-1} for symmetric H, V (p, p) (sum the views first)."""
    Hi_V = torch.linalg.solve(H, V)
    S = torch.linalg.solve(H, Hi_V.transpose(-1, -2))
    return 0.5 * (S + S.transpose(-1, -2))


# --------------------------------------------------------------------------------------------
# Accumulation, nuisance parameters, prior
# --------------------------------------------------------------------------------------------


def schur_complement(F_: torch.Tensor, keep: Sequence[int]) -> torch.Tensor:
    """Information on the `keep` parameters with the others as unknown nuisance:
    F_kk - F_kn F_nn^{-1} F_nk (= inverse of the kk block of F^{-1})."""
    p = F_.shape[-1]
    keep = list(keep)
    nuis = [i for i in range(p) if i not in set(keep)]
    Fkk = F_[..., keep, :][..., :, keep]
    if not nuis:
        return Fkk
    Fkn = F_[..., keep, :][..., :, nuis]
    Fnn = F_[..., nuis, :][..., :, nuis]
    S = Fkk - Fkn @ torch.linalg.solve(Fnn, Fkn.transpose(-1, -2))
    return 0.5 * (S + S.transpose(-1, -2))


def prior_precision(n_bodies: int, sigma_rot: float, sigma_trans: float, dtype=f64, device=None) -> torch.Tensor:
    """Per body diag(1/sigma_rot^2 (x3), 1/sigma_trans^2 (x3)), rad and mm: (6K, 6K)."""
    d = torch.tensor([sigma_rot**-2] * 3 + [sigma_trans**-2] * 3, dtype=dtype, device=device)
    return torch.diag(d.repeat(n_bodies))


def body_block(k: int) -> slice:
    return slice(6 * k, 6 * k + 6)


# --------------------------------------------------------------------------------------------
# Residual statistics
# --------------------------------------------------------------------------------------------


def autocorrelation_area(residual: torch.Tensor, max_lag: int | None = None) -> dict:
    """kappa = sum of the residual autocorrelation rho over lags, so that N_eff = N / kappa.

    rho is the biased (divide by N) circular-free autocorrelation from a zero-padded FFT. The lag
    window is the square |dx|, |dy| <= L, with L the first radius where the radially averaged rho
    falls to <= 0 (capped at `max_lag`, default min(H, W) // 4). For white noise kappa ~ 1; for
    white noise blurred by a Gaussian of std s pixels, kappa ~ 4 pi s^2.
    """
    r = residual.to(f64)
    r = r - r.mean()
    H, W = r.shape
    Fr = torch.fft.rfft2(r, s=(2 * H, 2 * W))
    ac = torch.fft.irfft2(Fr * Fr.conj(), s=(2 * H, 2 * W))
    ac = torch.fft.fftshift(ac) / ac[0, 0]  # rho, zero lag at (H, W)
    dy = torch.arange(-H, H, device=r.device, dtype=f64)[:, None]
    dx = torch.arange(-W, W, device=r.device, dtype=f64)[None, :]
    rad = torch.sqrt(dy * dy + dx * dx).round().long()
    L_max = max_lag if max_lag is not None else min(H, W) // 4
    prof = torch.zeros(L_max + 2, dtype=f64, device=r.device).index_add_(
        0, rad.clamp(max=L_max + 1).flatten(), ac.flatten()
    ) / torch.bincount(rad.clamp(max=L_max + 1).flatten(), minlength=L_max + 2).to(f64)
    below = (prof[1 : L_max + 1] <= 0).nonzero()
    L = int(below[0, 0]) + 1 if below.numel() else L_max
    win = (dy.abs() <= L) & (dx.abs() <= L)
    kappa = float(ac[win.expand_as(ac)].sum())
    return {"kappa": max(kappa, 1.0), "lag": L, "kappa_raw": kappa}
