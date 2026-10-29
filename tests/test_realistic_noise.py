"""Realistic structured noise: correlation shape and variance."""

import numpy as np
import torch

from x1nbv.render.realistic_noise import NoisyMeasurement, RealisticNoise, radial_autocov


def _template():
    L = 90
    lag = np.arange(L + 1)
    return 0.16 * np.exp(-((lag / 18.0) ** 1.5))  # smooth, like real residuals (half-correlation ~12 px)


def test_noise_has_the_template_correlation_and_variance():
    rn = RealisticNoise(_template(), amplitude=2.0, size=128)
    g = torch.Generator().manual_seed(0)
    acs = np.mean([radial_autocov(rn.sample(g, std=3.0), 40) for _ in range(300)], 0)  # other seed than calibration
    rho_t = _template()[:41] / _template()[0]
    assert abs(acs[0] / 9.0 - 1) < 0.06  # measured (mean-removed) variance = std^2
    assert np.abs(acs / acs[0] - rho_t).max() < 0.05  # measured correlation ~ template (mean-removal bias limits it)
    assert rn.calibration["final_max_abs_rho_error"] < 0.05
    assert abs(rn.rel_var - 0.32) < 1e-12


def test_noisy_measurement_is_deterministic_and_consistent_across_scales():
    class Base:
        def pyramid(self, view):
            g = torch.Generator().manual_seed(1)
            y = torch.rand(1, 1, 128, 128, generator=g, dtype=torch.float64)
            return {128: y, 64: torch.nn.functional.avg_pool2d(y, 2), 32: torch.nn.functional.avg_pool2d(y, 4)}

    nm = NoisyMeasurement(Base(), RealisticNoise(_template(), 1.0), seed=3)
    a = nm.pyramid((10.0, -5.0))
    nm2 = NoisyMeasurement(Base(), RealisticNoise(_template(), 1.0), seed=3)
    b = nm2.pyramid((10.0, -5.0))
    assert torch.equal(a[128], b[128])
    c = nm.pyramid((10.0, 0.0))
    assert not torch.equal(a[128], c[128])
    base = Base().pyramid(None)
    n128 = a[128] - base[128]
    assert torch.allclose(a[64] - base[64], torch.nn.functional.avg_pool2d(n128, 2), atol=1e-12)
