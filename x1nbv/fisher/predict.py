"""Predicted pose covariance at a registered estimate, and TRE bounds (brief 5.5-5.6, M5).

Everything here uses only what is available after a registration: the measured images y_v, the
renders x_v at the estimate, their Jacobians J_v, the loss, and the prior.

Noise (and simulator/model mismatch) is estimated from the residual. Per view, y_v is regressed on
x_v (gain a, offset b, least squares) and r_v = (y_v - b) / a - x_v (DRR units). Models of the
residual field n_v:
- white: Cov(n_v) = sigma_v^2 I, sigma_v^2 = mean r_v^2;
- kappa: white scaled by the autocorrelation area kappa_v (brief: N_eff = N / kappa);
- spectral: stationary with the residual's own autocovariance (periodogram |FFT r|^2 / N on a
  zero-padded grid, which is positive semi-definite). Structured mismatch (DeepDRR's polychromatic,
  material-based images vs our renderer) is low-frequency and correlated; this model keeps its
  spectrum but randomizes its phase.

Estimators and covariances (p = 6K, perturbations about the estimate's centroids, as `jacobian`):
- the registration minimizes L(xi) / tau + prior(xi) (MAP; `x1nbv.reg.prior`). With H the
  loss Hessian (closed form, noise-aware), V = sum_v A_v Cov(n_v) A_v^T the score covariance
  (A_v = J^T d2L/dxdy, `fisher.score_matrix_autograd`) and P the prior Hessian, the first-order
  error is -(H/tau + P)^{-1} (A n / tau - P (mu - xi_true)); with xi_true ~ prior,
      Cov = G^{-1} (V / tau^2 + P) G^{-1},  G = H / tau + P      (`map_covariance`)
  (the MAP sandwich; = G^{-1} when V = tau H, i.e. for an efficient loss). Valid for any tau.
- `crb_covariance`: (F + P)^{-1}, F the profiled Gaussian Fisher information (white or / kappa):
  the brief's Bayesian Cramer-Rao bound, to be scaled by a calibration alpha.
- `estimate_tau`: tau = tr(H^+ V) / rank(H) on the observed subspace (the scalar that makes L / tau
  closest to a log-likelihood); it sets the prior's weight in the estimator.

TRE bounds (`tre_bounds`): for body k with targets q (at the estimate) and centroid c, a pose error
xi_k moves q by omega x (q - c) + t (first order). Sampling xi ~ N(0, Sigma) gives the predicted
distribution of each body's mean TRE (mTRE_k) and of the worst body's mTRE; their 95% quantiles are
the bounds. All of them are homogeneous of degree 1 in xi, so scaling Sigma by alpha scales every
bound by sqrt(alpha) exactly (`alpha` calibration needs the bounds at alpha = 1 only).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..reg.losses import GMNCC
from .fisher import autocorrelation_area, loss_hessian, noise_aware, profiled_information, score_matrix_autograd
from .tre import tre_metric

f64 = torch.float64


def residual_fit(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(V, H, W) render and measurement -> residual r (V, H, W) in DRR units, gain a (V,), offset b (V,)."""
    x, y = x.to(f64), y.to(f64)
    xm, ym = x.mean((-2, -1), keepdim=True), y.mean((-2, -1), keepdim=True)
    a = ((x - xm) * (y - ym)).sum((-2, -1), keepdim=True) / ((x - xm) ** 2).sum((-2, -1), keepdim=True)
    b = ym - a * xm
    return (y - b) / a - x, a[:, 0, 0], b[:, 0, 0]


@dataclass
class ResidualModel:
    r: torch.Tensor  # (V, H, W)
    sigma2: torch.Tensor  # (V,)
    kappa: torch.Tensor  # (V,)
    rel_var: torch.Tensor  # (V,) sigma2 / var(x)
    gain: torch.Tensor  # (V,)


def residual_model(x: torch.Tensor, y: torch.Tensor) -> ResidualModel:
    r, a, _ = residual_fit(x, y)
    s2 = (r * r).mean((-2, -1))
    kap = torch.tensor([autocorrelation_area(r[v])["kappa"] for v in range(r.shape[0])], dtype=f64, device=r.device)
    rel = s2 / x.to(f64).var((-2, -1), correction=0)
    return ResidualModel(r, s2, kap, rel, a)


def spectral_score_covariance(A: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """A Cov(n) A^T for a stationary field n with the autocovariance of r: A (p, H, W), r (H, W) -> (p, p).

    Cov(a^T n, b^T n) = sum_D c(D) sum_x a(x) b(x - D) = (1/M) sum_f C(f) conj(A(f)) B(f) on a grid
    padded to 2H x 2W (M bins), with C(f) = |FFT r|^2 / (H W), the transform of the biased
    autocovariance. For white r of variance s2 this is s2 A A^T up to sampling error.
    """
    p, H, W = A.shape
    r = r.to(f64) - r.to(f64).mean()
    S = torch.fft.fft2(r, s=(2 * H, 2 * W)).abs() ** 2 / (H * W)
    FA = torch.fft.fft2(A.to(f64), s=(2 * H, 2 * W))
    V = torch.einsum("ihw,jhw,hw->ij", FA.conj(), FA, S.to(FA.dtype)).real / (4 * H * W)
    return 0.5 * (V + V.T)


@dataclass
class DataTerms:
    H: torch.Tensor  # (p, p) noise-aware loss Hessian, summed over views
    V: dict  # name -> (p, p) score covariance: "white", "kappa", "spectral"
    F: dict  # name -> (p, p) profiled Gaussian Fisher information: "white", "kappa"


def data_terms(J: torch.Tensor, x: torch.Tensor, res: ResidualModel, loss: torch.nn.Module) -> DataTerms:
    """J (V, p, H, W) flat Jacobian, x (V, H, W) renders at the estimate, residual model per view."""
    J, x = J.to(f64), x.to(f64)
    Vn, p = J.shape[0], J.shape[1]
    H = torch.zeros(p, p, dtype=f64, device=J.device)
    Vs = {k: torch.zeros_like(H) for k in ("white", "kappa", "spectral")}
    Fs = {k: torch.zeros_like(H) for k in ("white", "kappa")}
    for v in range(Vn):
        lv = noise_aware(loss, float(res.rel_var[v]))
        H += loss_hessian(J[v : v + 1], x[v : v + 1], lv)[0]
        A = score_matrix_autograd(J[v : v + 1], x[v : v + 1], lv)[0]  # (p, H*W)
        AA = A @ A.T
        Vs["white"] += res.sigma2[v] * AA
        Vs["kappa"] += res.kappa[v] * res.sigma2[v] * AA
        Vs["spectral"] += spectral_score_covariance(A.reshape(p, *x.shape[-2:]), res.r[v])
        F1 = profiled_information(J[v : v + 1], x[v : v + 1], float(res.sigma2[v]))[0]
        Fs["white"] += F1
        Fs["kappa"] += F1 / res.kappa[v]
    return DataTerms(0.5 * (H + H.T), Vs, Fs)


def estimate_tau(H: torch.Tensor, V: torch.Tensor, rcond: float = 1e-8) -> float:
    """tr(H^+ V) / rank on the observed subspace (eigenvalues of H above rcond x the largest)."""
    lam, U = torch.linalg.eigh(0.5 * (H + H.T))
    keep = lam > rcond * lam.max()
    Hp = (U[:, keep] / lam[keep]) @ U[:, keep].T
    return float(torch.trace(Hp @ V)) / int(keep.sum())


def map_covariance(H: torch.Tensor, V: torch.Tensor, P: torch.Tensor, tau: float) -> torch.Tensor:
    G = H / tau + P
    Gi = torch.linalg.inv(0.5 * (G + G.T))
    S = Gi @ (V / tau**2 + P) @ Gi
    return 0.5 * (S + S.T)


def crb_covariance(F: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    S = torch.linalg.inv(0.5 * (F + F.T) + P)
    return 0.5 * (S + S.T)


def tre_bounds(
    Sigma: torch.Tensor,
    targets: list[torch.Tensor],
    pivots: torch.Tensor,
    n_mc: int = 4000,
    q: float = 0.95,
    generator: torch.Generator | None = None,
    relative_to: list[int | None] | None = None,
) -> dict:
    """Predicted mTRE distribution per body and of the worst body, from N(0, Sigma) (p = 6K).

    targets: per body (M_k, 3) at the estimated pose; pivots (K, 3) centroids at the estimate.
    Returns per body `bound` (q-quantile of mTRE_k), `median`, `rms_tre` (sqrt of the predicted
    mean squared TRE, = sqrt(tr(M_k Sigma_kk)); absolute errors only), and `case_bound`
    (q-quantile of max_k mTRE_k). With `relative_to[k] = j`, body k's error is measured relative to
    body j: a target q of body k moves by A_q^k xi_k - A_q^j xi_j (body j's motion evaluated at q),
    the first-order error of the pose of k relative to j; such bodies get rms_tre = NaN.
    """
    K = len(targets)
    dev = Sigma.device
    lam, U = torch.linalg.eigh(0.5 * (Sigma + Sigma.T).to(f64))
    L = U * lam.clamp(min=0).sqrt()
    Z = torch.randn(n_mc, Sigma.shape[0], generator=generator, dtype=f64, device="cpu").to(dev) @ L.T  # (n, p)
    m = torch.empty(n_mc, K, dtype=f64, device=dev)
    rms = []
    for k in range(K):
        tk = targets[k].to(dev, f64)

        def motion(j):  # (n, M, 3) displacement of body k's targets under body j's sampled error
            qj = tk - pivots[j].to(dev, f64)
            w, t = Z[:, 6 * j : 6 * j + 3], Z[:, 6 * j + 3 : 6 * j + 6]
            return torch.cross(w[:, None, :].expand(-1, qj.shape[0], -1), qj[None].expand(n_mc, -1, -1), dim=-1) + t[:, None, :]

        ref = None if relative_to is None else relative_to[k]
        d = motion(k) if ref is None else motion(k) - motion(ref)
        m[:, k] = d.norm(dim=-1).mean(-1)
        if ref is None:
            Mk = tre_metric(tk, pivots[k].to(dev, f64))
            rms.append(float(torch.trace(Mk @ Sigma[6 * k : 6 * k + 6, 6 * k : 6 * k + 6].to(f64))) ** 0.5)
        else:
            rms.append(float("nan"))
    return {
        "bound": torch.quantile(m, q, dim=0).tolist(),
        "median": torch.quantile(m, 0.5, dim=0).tolist(),
        "rms_tre": rms,
        "case_bound": float(torch.quantile(m.max(1).values, q)),
    }


def prior_hessian(prior, r, base: torch.Tensor) -> torch.Tensor:
    """Hessian (p, p) of prior.neg_log(body_poses(xi about base)) at xi = 0 (autograd)."""
    from .jacobian import body_poses

    K = base.shape[0]
    pr = prior.to(r.device)

    def f(z):
        return pr.neg_log(body_poses(r, z.reshape(K, 6), base))

    Hp = torch.autograd.functional.hessian(f, torch.zeros(6 * K, dtype=f64, device=r.device))
    return 0.5 * (Hp + Hp.T)


def default_loss() -> GMNCC:
    return GMNCC(standardize=True)
