"""Measured images that the registration never renders itself (brief Section 4.4, inverse crime).

Pipeline, per view:
1. Line integrals p of the physically moved attenuation volume (`fragments.resample_moved`: one
   volume, the moved bodies resampled trilinearly onto the CT grid), one ray per pixel of the FULL
   detector (1436 px) with a finer step (default 0.5 x the smallest CT spacing). The registration
   renderer instead samples the unmoved per-body crops at moved camera poses, 2 x 2 rays per pixel
   of the working resolution, so sampling, interpolation and pixel integration all differ.
2. Detector signal at full resolution (`light_counts`, the brief's light simulator): expected
   primary counts N0 exp(-p); scatter = SPR x the primary blurred by a wide Gaussian (sigma in mm on
   the detector; scatter is low-frequency); Poisson noise on primary + scatter; detector blur;
   Gaussian electronic noise. DeepDRR (tools/deepdrr_render.py) produces the same kind of
   full-resolution intensity image with a polychromatic spectrum.
3. `neglog_pyramid`: area downsampling of the intensity to each working resolution (exact
   pixel-footprint weights: a coarser detector pixel integrates the same photons), then
   -log(intensity / flat field), then an optional random gain, offset and gamma per view.
Without noise and scatter, step 3 gives -log(area mean of exp(-p)): a pixel integrates intensity,
not line integrals (the exponential edge-gradient effect), unlike the registration renderer.

Geometry: downsampling keeps the detector extent, matching `Intrinsics.resized`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..geometry import Intrinsics
from ..scene.volume import Volume
from .multibody import render_volume

f64 = torch.float64


# ----------------------------------------------------------------------------------------------
# Resampling and blur operators (dense separable matrices; the detector is at most ~1.5k pixels)
# ----------------------------------------------------------------------------------------------


def area_weights(n_in: int, n_out: int, dtype=f64, device=None) -> torch.Tensor:
    """(n_out, n_in) weights of exact area downsampling along one axis.

    Output pixel i covers input coordinates [i s, (i + 1) s), s = n_in / n_out; its value is the mean
    over that interval (each input pixel weighted by its overlap). Rows sum to 1.
    """
    s = n_in / n_out
    edges = torch.arange(n_out + 1, dtype=dtype, device=device) * s
    j = torch.arange(n_in, dtype=dtype, device=device)[None]
    overlap = (torch.minimum(edges[1:, None], j + 1) - torch.maximum(edges[:-1, None], j)).clamp(min=0)
    return overlap / s


def area_downsample(img: torch.Tensor, height: int, width: int | None = None) -> torch.Tensor:
    """(..., H, W) -> (..., height, width) by exact area averaging (computed in float64)."""
    width = height if width is None else width
    H, W = img.shape[-2:]
    Wr = area_weights(H, height, device=img.device)
    Wc = area_weights(W, width, device=img.device)
    return (Wr @ img.to(f64) @ Wc.T).to(img.dtype)


def gaussian_matrix(n: int, sigma_px: float, dtype=f64, device=None) -> torch.Tensor:
    """(n, n) row-normalized Gaussian smoothing: each output is the weighted mean of the inputs that
    exist on the detector (normalized convolution at the edges, so constants are preserved)."""
    i = torch.arange(n, dtype=dtype, device=device)
    G = torch.exp(-0.5 * ((i[:, None] - i[None]) / sigma_px) ** 2)
    return G / G.sum(1, keepdim=True)


def gaussian_blur(img: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable Gaussian blur of (..., H, W) with edge renormalization; sigma_px <= 0 is a no-op."""
    if sigma_px <= 0:
        return img
    H, W = img.shape[-2:]
    Gr = gaussian_matrix(H, sigma_px, device=img.device)
    Gc = gaussian_matrix(W, sigma_px, device=img.device)
    return (Gr @ img.to(f64) @ Gc.T).to(img.dtype)


# ----------------------------------------------------------------------------------------------
# Line integrals of the moved volume at full detector resolution
# ----------------------------------------------------------------------------------------------


def full_res_line_integrals(
    volume_mu: Volume,
    intr_full: Intrinsics,
    rt_inv: torch.Tensor,
    step_factor: float = 0.5,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """(V, H, W) float32 line integrals, one ray per full-resolution pixel, step = step_factor x the
    smallest voxel spacing (finer than the registration renderer's default of 1 x)."""
    subj = volume_mu.to_subject(device)
    step = step_factor * float(volume_mu.spacing.min())
    out = [
        render_volume(volume_mu, intr_full, rt_inv[v : v + 1], step_mm=step, device=device, subject=subj)[0, 0]
        for v in range(rt_inv.shape[0])
    ]
    del subj
    return torch.stack(out).float()


# ----------------------------------------------------------------------------------------------
# Light simulator (detector physics at full resolution)
# ----------------------------------------------------------------------------------------------


@dataclass
class LightSimConfig:
    """Brief 4.4 "light simulator". Counts are per full-resolution detector pixel.

    noise=False gives the expected signal (no Poisson or electronic noise); spr=0 disables scatter.
    """

    n0: float = 1e4  # unattenuated primary counts per full-resolution pixel
    spr: float = 0.5  # scatter-to-primary ratio of the blurred primary (anti-scatter grid regime)
    scatter_sigma_mm: float = 50.0  # Gaussian std of the scatter kernel on the detector
    detector_blur_px: float = 0.5  # Gaussian std of the detector point-spread function (full-res px)
    electronic_sigma: float = 2.0  # std of additive electronic noise (counts per full-res pixel)
    noise: bool = True
    gain: tuple[float, float] = (1.0, 1.0)  # per-view random gain range applied to the -log image
    offset: tuple[float, float] = (0.0, 0.0)  # per-view random offset range
    gamma: tuple[float, float] = (1.0, 1.0)  # per-view random gamma range (y = gain * z^gamma + offset)

    def to_dict(self) -> dict:
        return asdict(self)


def light_counts(
    p: torch.Tensor, intr_full: Intrinsics, cfg: LightSimConfig, generator: torch.Generator | None = None
) -> torch.Tensor:
    """(V, H, W) line integrals at full resolution -> detected counts (V, H, W), float64.

    Expected counts = N0 exp(-p) + SPR * blur_sigma(N0 exp(-p)); with noise: Poisson of that, then
    detector blur, then N(0, electronic_sigma^2). Without noise: the expectation, then detector blur.
    """
    primary = cfg.n0 * torch.exp(-p.to(f64))
    expected = primary
    if cfg.spr > 0:
        expected = primary + cfg.spr * gaussian_blur(primary, cfg.scatter_sigma_mm / intr_full.delx)
    if cfg.noise:
        counts = torch.poisson(expected, generator=generator)
    else:
        counts = expected
    counts = gaussian_blur(counts, cfg.detector_blur_px)
    if cfg.noise and cfg.electronic_sigma > 0:
        counts = counts + cfg.electronic_sigma * torch.randn(
            counts.shape, generator=generator, dtype=f64, device=counts.device
        )
    return counts


def random_intensity_transform(n_views: int, cfg: LightSimConfig, rng: np.random.Generator) -> list[dict]:
    """Per-view gain, offset, gamma drawn uniformly from the config ranges."""
    return [
        {"gain": float(rng.uniform(*cfg.gain)), "offset": float(rng.uniform(*cfg.offset)), "gamma": float(rng.uniform(*cfg.gamma))}
        for _ in range(n_views)
    ]


def neglog_pyramid(
    intensity: torch.Tensor,
    flat_field: float | torch.Tensor,
    sizes: list[int],
    transforms: list[dict] | None = None,
    floor: float = 1e-6,
) -> dict[int, torch.Tensor]:
    """Full-resolution intensity (V, H, W) -> {size: (V, 1, size, size) float64 -log images}.

    Intensity and flat field are area-averaged to each size before the log (a coarser detector pixel
    integrates intensity). Values are floored at `floor` x the flat field (noise can give <= 0).
    `transforms` (per view gain/offset/gamma) are applied after the log.
    """
    out = {}
    ff = torch.as_tensor(flat_field, dtype=f64, device=intensity.device)
    for s in sizes:
        I = area_downsample(intensity.to(f64), s)
        I0 = area_downsample(ff, s) if ff.ndim >= 2 else ff
        z = -torch.log(torch.clamp(I / I0, min=floor))
        if transforms is not None:
            z = torch.stack([apply_transform(z[v], transforms[v]) for v in range(z.shape[0])])
        out[s] = z[:, None]
    return out


def apply_transform(z: torch.Tensor, t: dict) -> torch.Tensor:
    """gain * sign(z) |z|^gamma + offset (the -log image is positive except at noise level)."""
    g = t.get("gamma", 1.0)
    zz = z if g == 1.0 else torch.sign(z) * z.abs() ** g
    return t.get("gain", 1.0) * zz + t.get("offset", 0.0)


def line_integral_pyramid(p: torch.Tensor, sizes: list[int]) -> dict[int, torch.Tensor]:
    """Noise-free, scatter-free measurement: -log(area mean of exp(-p)) at each size, (V, 1, s, s)."""
    return neglog_pyramid(torch.exp(-p.to(f64)), 1.0, sizes)


def poisson_neglog_std(p: float, n0: float, n_pixels_averaged: float) -> float:
    """Std of -log(mean counts / N0) for Poisson counts with mean N0 exp(-p), averaged over n pixels
    (delta method; used in tests)."""
    return 1.0 / math.sqrt(n0 * math.exp(-p) * n_pixels_averaged)
