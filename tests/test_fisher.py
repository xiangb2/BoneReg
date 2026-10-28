"""Fisher information and loss Hessians (x1nbv.fisher.fisher) on synthetic images; no renderer."""

import math

import pytest
import torch
import torch.nn.functional as F

from x1nbv.fisher.fisher import (
    autocorrelation_area,
    gmncc_hessian,
    loss_hessian,
    loss_hessian_autograd,
    ncc_hessian,
    noise_aware,
    profiled_information,
    sandwich,
    schur_complement,
    score_covariance,
    score_matrix_autograd,
    standardize_jacobian,
)
from x1nbv.reg.losses import GMNCC, NCC, global_standardize

f64 = torch.float64


def blurred_noise(shape, sigma, gen):
    """White noise convolved with a normalized Gaussian of std `sigma` pixels (circular)."""
    H, W = shape
    z = torch.randn(H, W, generator=gen, dtype=f64)
    fy = torch.fft.fftfreq(H, dtype=f64)[:, None]
    fx = torch.fft.fftfreq(W, dtype=f64)[None, :]
    G = torch.exp(-2 * math.pi**2 * sigma**2 * (fx**2 + fy**2))
    return torch.fft.ifft2(torch.fft.fft2(z) * G).real


def image_and_jacobian(B=2, p=5, H=40, W=36, seed=0):
    """Smooth image with structure plus smooth Jacobian columns (like DRR derivatives)."""
    g = torch.Generator().manual_seed(seed)
    v, u = torch.meshgrid(torch.linspace(-1, 1, H, dtype=f64), torch.linspace(-1, 1, W, dtype=f64), indexing="ij")
    xs, Js = [], []
    for _ in range(B):
        x = 2.0 + 0.5 * u + torch.exp(-((u - 0.2) ** 2 + (v + 0.1) ** 2) / 0.1) + 0.2 * blurred_noise((H, W), 2.0, g)
        xs.append(3.0 * x)
        Js.append(torch.stack([blurred_noise((H, W), 2.5, g) for _ in range(p)]))
    return torch.stack(Js), torch.stack(xs)


def rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("patch", [None, 9])
@pytest.mark.parametrize("extra", [0.0, 0.05])
def test_ncc_hessian_matches_autograd(patch, extra):
    J, x = image_and_jacobian()
    for eps in (1e-5, 1e-2):  # eps comparable to some patch variances exercises the eps terms

        class Sim(torch.nn.Module):
            def forward(self, a, b):
                from x1nbv.reg.losses import ncc

                return ncc(a, b, patch, eps, extra)

        H = ncc_hessian(J, x, patch, eps, extra)
        Ha = loss_hessian_autograd(J, x, Sim())
        assert rel(H, Ha) < 1e-9, (patch, eps)


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_gmncc_hessian_matches_autograd(standardize, noise):
    J, x = image_and_jacobian()
    loss = noise_aware(GMNCC(standardize=standardize), noise)
    H = gmncc_hessian(J, x, loss)
    Ha = loss_hessian_autograd(J, x, loss)
    # exact without standardization; with it, the neglected curvature of the standardization is
    # weighted by dL/dx = O(eps / patch variance) at the optimum
    assert rel(H, Ha) < (1e-9 if not standardize else 1e-4)
    # positive semidefinite
    assert torch.linalg.eigvalsh(H).min() > -1e-10 * torch.linalg.eigvalsh(H).max()


def test_noise_aware_hessian_downweights_low_contrast_patches():
    """Each patch's Hessian scales by sqrt(q / (q + s^2)): low-contrast patches lose the most."""
    J, x = image_and_jacobian(B=1)
    flat_x = x.clone()
    flat_x[:, :, :18] = flat_x[:, :, :18].mean()  # left half nearly flat
    flat_x[:, :, :18] += 1e-3 * x[:, :, :18]
    def tr(img, s2):
        return float(torch.diagonal(ncc_hessian(J, img, 9, 1e-5, s2)[0]).sum())

    for img in (x, flat_x):
        assert tr(img, 1e-2) < tr(img, 0.0)
    assert tr(flat_x, 1e-2) / tr(flat_x, 0.0) < tr(x, 1e-2) / tr(x, 0.0)


def test_standardize_jacobian_matches_jvp():
    J, x = image_and_jacobian(B=1, p=3)
    Js, u = standardize_jacobian(J, x)
    for j in range(3):
        _, d = torch.func.jvp(lambda z: global_standardize(z[None, None])[0, 0], (x[0],), (J[0, j],))
        assert rel(Js[0, j], d) < 1e-10
    assert rel(u[0], global_standardize(x[:, None])[0, 0]) < 1e-12


def test_profiled_information_is_gain_offset_schur_complement():
    J, x = image_and_jacobian(B=1, p=4)
    sigma2 = 0.3
    # y = a x(xi) + b + n at a = 1, b = 0: d/dxi = J, d/da = x, d/db = 1
    cols = torch.cat([J[0].flatten(1), x[0].flatten()[None], torch.ones(1, x[0].numel(), dtype=f64)])
    Ffull = cols @ cols.T / sigma2
    S = schur_complement(Ffull, range(4))
    assert rel(profiled_information(J, x, sigma2)[0], S) < 1e-10


def test_global_ncc_hessian_is_scaled_profiled_information():
    J, x = image_and_jacobian(B=1, p=4)
    N = x.numel()
    s2 = x.var(correction=0)
    H = ncc_hessian(J, x, None, eps=0.0)
    assert rel(H, profiled_information(J, x) / (N * s2)) < 1e-10


def test_ncc_sandwich_equals_profiled_crb():
    """For global NCC with white noise the M-estimator covariance is the profiled CRB."""
    J, x = image_and_jacobian(B=1, p=4)
    loss = NCC(eps=1e-12, standardize=False)
    H = loss_hessian(J, x, loss)[0]
    A = score_matrix_autograd(J, x, loss)
    sigma2 = 0.01
    S = sandwich(H, score_covariance(A, sigma2)[0])
    crb = torch.linalg.inv(profiled_information(J, x, sigma2)[0])
    assert rel(S, crb) < 1e-6


def test_schur_complement_is_marginal_and_reparameterization_invariant():
    g = torch.Generator().manual_seed(1)
    A = torch.randn(9, 9, generator=g, dtype=f64)
    Fm = A @ A.T + 0.1 * torch.eye(9, dtype=f64)
    keep = [0, 2, 3, 7]
    S = schur_complement(Fm, keep)
    marg = torch.linalg.inv(torch.linalg.inv(Fm)[keep][:, keep])
    assert rel(S, marg) < 1e-10
    # reparameterizing the nuisance (old_nuis = C new_nuis + D new_keep, old_keep = new_keep), e.g. a
    # different camera pivot, leaves the information on the kept parameters unchanged
    nuis = [i for i in range(9) if i not in keep]
    M = torch.eye(9, dtype=f64)
    M[[[i] for i in nuis], nuis] = torch.randn(5, 5, generator=g, dtype=f64) + 3 * torch.eye(5, dtype=f64)
    M[nuis[1], keep[0]] = 0.7
    Fr = M.T @ Fm @ M
    assert rel(schur_complement(Fr, keep), S) < 1e-9


@pytest.mark.parametrize("sigma", [0.0, 2.0])
def test_autocorrelation_area(sigma):
    g = torch.Generator().manual_seed(2)
    z = torch.randn(256, 256, generator=g, dtype=f64) if sigma == 0 else blurred_noise((256, 256), sigma, g)
    out = autocorrelation_area(z)
    expected = 1.0 if sigma == 0 else 4 * math.pi * sigma**2
    assert abs(out["kappa"] / expected - 1) < 0.15, out


def test_hessian_is_gain_offset_invariant_with_standardization():
    J, x = image_and_jacobian(B=1, p=3)
    loss = GMNCC(standardize=True)
    H1 = gmncc_hessian(J, x, loss)
    H2 = gmncc_hessian(5.0 * J, 5.0 * x + 7.0, loss)
    assert rel(H2, H1) < 1e-10
    # xvr's unstandardized loss is not invariant (eps is in absolute units)
    H3 = gmncc_hessian(1e-2 * J, 1e-2 * x, GMNCC(standardize=False))
    assert rel(H3, gmncc_hessian(J, x, GMNCC(standardize=False))) > 1e-3


def test_box_filters_match_unfold():
    from x1nbv.fisher.fisher import _box, _box_adjoint

    g = torch.Generator().manual_seed(3)
    z = torch.randn(2, 3, 20, 17, generator=g, dtype=f64)
    P = 5
    ref = F.unfold(z, P).reshape(2, 3, P * P, 16, 13).sum(2)
    assert rel(_box(z, P), ref) < 1e-12
    w = torch.randn(1, 1, 16, 13, generator=g, dtype=f64)
    v = torch.randn(1, 1, 20, 17, generator=g, dtype=f64)
    assert abs(float((_box(v, P) * w).sum() - (v * _box_adjoint(w, P)).sum())) < 1e-10
