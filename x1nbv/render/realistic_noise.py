"""Realistic structured noise for synthetic measured images (M7).

Synthetic simulators leave registration residuals that are smaller and differently structured than on
real fluoroscopy, so per-view errors come out about 10x too small (M5/M6). This module adds a
stationary Gaussian random field whose autocovariance has the shape of real residuals
(DeepFluoro Protocol B registrations, `experiments/m7_real_residuals.py`: radially averaged
c(D) / var(x)) and whose variance is A * c(0) * var(y), with y the view's measured image at the working
resolution. A = the real-data calibration alpha makes the noise produce real-sized errors (on real
images the errors exceed what random noise with the residual spectrum would cause by sqrt(alpha)).

Generation: the radial template, linearly interpolated, defines a 2D autocovariance on a torus of
twice the image size (zero beyond the template's last lag, with a cosine taper over its last quarter);
its FFT, clipped at zero, is the power spectrum; noise = IFFT(sqrt(PSD) * FFT(white)), cropped.
Coarser working sizes receive the area-averaged 128 px field (one noise realization per view, seeded
per view, so all policies see the same image).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .measure_sim import area_downsample

f64 = torch.float64


def radial_autocov(r: torch.Tensor, max_lag: int) -> np.ndarray:
    """Radially averaged biased autocovariance of a (H, W) field at integer lags 0..max_lag."""
    r = r.double() - r.double().mean()
    H, W = r.shape
    F = torch.fft.rfft2(r, s=(2 * H, 2 * W))
    ac = torch.fft.fftshift(torch.fft.irfft2(F * F.conj(), s=(2 * H, 2 * W))) / (H * W)
    dy = torch.arange(-H, H, device=r.device, dtype=f64)[:, None]
    dx = torch.arange(-W, W, device=r.device, dtype=f64)[None]
    rad = torch.sqrt(dy * dy + dx * dx).round().long().flatten()
    keep = rad <= max_lag
    s = torch.zeros(max_lag + 1, dtype=f64, device=r.device).index_add_(0, rad[keep], ac.flatten()[keep])
    n = torch.bincount(rad[keep], minlength=max_lag + 1).double()
    return (s / n).cpu().numpy()


class RealisticNoise:
    """Calibrated so that the noise, measured with `radial_autocov` on a size x size window (mean
    removed, as the real residuals were measured), has the template's correlation shape and variance:
    the generator's correlation profile is corrected by fixed-point iteration (`calibrate`), and
    `var_factor` = measured variance / generator variance (mean removal of a smooth field lowers it)."""

    def __init__(self, template: np.ndarray, amplitude: float, size: int = 128, calibrate: bool = True,
                 n_iter: int = 8, n_rep: int = 96) -> None:
        self.template = np.asarray(template, dtype=np.float64)  # relative autocov at lags 0..L (c(0) = rel. variance)
        self.amplitude = float(amplitude)
        self.size = int(size)
        self.target_rho = self.template / self.template[0]
        self.gen_rho = self.target_rho.copy()
        self.var_factor = 1.0
        self.psd_unit = self._psd(self.gen_rho)  # spectrum of a unit-variance field
        if calibrate:
            self.calibration = self._calibrate(n_iter, n_rep)

    def _measure(self, n_rep: int, seed: int = 12345) -> np.ndarray:
        g = torch.Generator().manual_seed(seed)
        L = len(self.template) - 1
        return np.mean([radial_autocov(self._raw(g), L) for _ in range(n_rep)], 0)

    def _calibrate(self, n_iter: int, n_rep: int) -> dict:
        L = len(self.template) - 1
        err, best = [], (np.inf, self.gen_rho.copy())
        for _ in range(n_iter):
            m = self._measure(n_rep)
            rho_m = m / m[0]
            d = self.target_rho - rho_m
            e = float(np.abs(d[: L // 2]).max())
            err.append(e)
            if e < best[0]:
                best = (e, self.gen_rho.copy())
            self.gen_rho = np.clip(self.gen_rho + 0.5 * d, -0.2, 1.0)  # damped fixed-point step
            self.gen_rho[0] = 1.0
            self.psd_unit = self._psd(self.gen_rho)
        self.gen_rho = best[1]  # the best iterate (the mean-removal bias cannot be undone exactly by a valid PSD)
        self.psd_unit = self._psd(self.gen_rho)
        m = self._measure(n_rep)
        self.var_factor = float(m[0])  # measured variance of a unit generator field
        rho_m = m / m[0]
        return {"max_abs_rho_error_per_iter": err, "final_max_abs_rho_error": float(np.abs((self.target_rho - rho_m)[: L // 2]).max()),
                "var_factor": self.var_factor}

    @classmethod
    def from_summary(cls, path: str | Path, amplitude: float, size: int = 128) -> "RealisticNoise":
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.asarray(s["mean_relative_autocov"]), amplitude, size)

    @property
    def rel_var(self) -> float:
        """Noise variance / image variance."""
        return self.amplitude * float(self.template[0])

    def _psd(self, rho: np.ndarray) -> torch.Tensor:
        n, L = 2 * self.size, len(self.template) - 1
        taper = np.ones(L + 1)
        k0 = int(0.75 * L)
        taper[k0:] = 0.5 * (1 + np.cos(np.pi * (np.arange(k0, L + 1) - k0) / (L - k0)))
        i = np.minimum(np.arange(n), n - np.arange(n))  # torus lags
        d = np.sqrt(i[:, None] ** 2 + i[None, :] ** 2)
        c = np.where(d <= L, np.interp(d, np.arange(L + 1), rho * taper), 0.0)
        psd = np.clip(np.fft.fft2(c).real, 0, None)
        return torch.from_numpy(psd / psd.mean())  # unit variance: mean PSD = c(0) = 1

    def _raw(self, generator: torch.Generator) -> torch.Tensor:
        n = 2 * self.size
        w = torch.randn(n, n, generator=generator, dtype=f64)
        return torch.fft.ifft2(torch.fft.fft2(w) * self.psd_unit.sqrt()).real[: self.size, : self.size]

    def sample(self, generator: torch.Generator, std: float = 1.0) -> torch.Tensor:
        """(size, size) field whose measured (mean-removed) standard deviation is `std` on average and
        whose measured correlation follows the template."""
        return (std / np.sqrt(self.var_factor)) * self._raw(generator)


class NoisyMeasurement:
    """Wraps a measurement (`pyramid(view)` -> {s: (1, 1, s, s)}) and adds `RealisticNoise` per view."""

    def __init__(self, base, noise: RealisticNoise, seed: int) -> None:
        self.base, self.noise, self.seed = base, noise, int(seed)
        self.cache: dict = {}

    def pyramid(self, view: tuple[float, float]) -> dict[int, torch.Tensor]:
        view = (float(view[0]), float(view[1]))
        if view not in self.cache:
            p = self.base.pyramid(view)
            y = p[self.noise.size][0, 0].to(f64)
            g = torch.Generator().manual_seed(int(np.random.default_rng([self.seed, int(round(view[0] * 10)) + 20_000,
                                                                          int(round(view[1] * 10)) + 20_000]).integers(2**31)))
            n = self.noise.sample(g, std=float(np.sqrt(self.noise.rel_var * float(y.var(correction=0)))))
            out = {}
            for s, img in p.items():
                ns = n if s == self.noise.size else area_downsample(n, s)
                out[s] = img + ns.to(img)[None, None]
            self.cache[view] = out
        return self.cache[view]
