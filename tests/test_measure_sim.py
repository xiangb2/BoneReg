"""Measured-image simulation: area downsampling, blur, light-simulator noise chain."""

import math

import numpy as np
import torch

from x1nbv.geometry import Intrinsics
from x1nbv.render.measure_sim import (
    LightSimConfig,
    apply_transform,
    area_downsample,
    area_weights,
    gaussian_blur,
    light_counts,
    line_integral_pyramid,
    neglog_pyramid,
    poisson_neglog_std,
)
from x1nbv.scene.carm import CLINICAL_VIEWS, beam_direction

INTR = Intrinsics(sdd=1020.0, delx=0.194, dely=0.194, x0=0.0, y0=0.0, height=96, width=96)


def test_area_weights_rows_sum_to_one_and_mass_is_kept():
    for n_in, n_out in ((1436, 128), (1436, 64), (100, 7), (64, 32)):
        W = area_weights(n_in, n_out)
        assert torch.allclose(W.sum(1), torch.ones(n_out, dtype=W.dtype))
        # every input pixel contributes 1/s in total (its area in output-pixel units)
        assert torch.allclose(W.sum(0), torch.full((n_in,), n_out / n_in, dtype=W.dtype))


def test_area_downsample_integer_factor_equals_average_pooling():
    x = torch.rand(2, 3, 64, 48, dtype=torch.float64)
    y = area_downsample(x, 16, 12)
    assert torch.allclose(y, torch.nn.functional.avg_pool2d(x, 4))


def test_area_downsample_keeps_constants_and_integral():
    x = torch.rand(1, 1436, 1436, dtype=torch.float64)
    y = area_downsample(x, 128)
    assert abs(float(y.mean() - x.mean())) < 1e-12
    assert torch.allclose(area_downsample(torch.full((5, 37), 3.0, dtype=torch.float64), 4, 3), torch.full((4, 3), 3.0, dtype=torch.float64))


def test_gaussian_blur_keeps_constants():
    c = torch.full((2, 50, 40), 7.0, dtype=torch.float64)
    assert torch.allclose(gaussian_blur(c, 13.0), c)
    x = torch.rand(50, 40, dtype=torch.float64)
    assert torch.equal(gaussian_blur(x, 0.0), x)


def test_noise_free_chain_recovers_line_integrals():
    p = torch.full((2, 96, 96), 3.0, dtype=torch.float64)
    cfg = LightSimConfig(noise=False, spr=0.0, detector_blur_px=0.0)
    counts = light_counts(p, INTR, cfg)
    assert torch.allclose(counts, cfg.n0 * torch.exp(-p))
    out = neglog_pyramid(counts, cfg.n0, [96, 32, 12])
    for s, z in out.items():
        assert z.shape == (2, 1, s, s)
        assert torch.allclose(z, torch.full_like(z, 3.0))
    # partial-volume: -log(mean exp(-p)) <= mean p (Jensen), equality for constant p
    q = torch.rand(1, 96, 96, dtype=torch.float64) * 4
    z = line_integral_pyramid(q, [12])[12]
    assert float((z[0, 0] - area_downsample(q[0], 12)).max()) <= 1e-12


def test_scatter_lowers_the_line_integral_by_log_one_plus_spr():
    p = torch.full((1, 96, 96), 2.0, dtype=torch.float64)
    cfg = LightSimConfig(noise=False, spr=0.5, detector_blur_px=0.0)
    z = neglog_pyramid(light_counts(p, INTR, cfg), cfg.n0, [8])[8]
    assert torch.allclose(z, torch.full_like(z, 2.0 - math.log(1.5)))


def test_poisson_noise_level_of_the_neglog_image():
    p = torch.full((4, 96, 96), 4.0, dtype=torch.float64)
    cfg = LightSimConfig(noise=True, spr=0.0, detector_blur_px=0.0, electronic_sigma=0.0, n0=1e4)
    g = torch.Generator().manual_seed(0)
    counts = light_counts(p, INTR, cfg, g)
    full = neglog_pyramid(counts, cfg.n0, [96])[96]
    coarse = neglog_pyramid(counts, cfg.n0, [24])[24]  # 4 x 4 pixels per output pixel
    assert abs(float(full.std()) / poisson_neglog_std(4.0, 1e4, 1) - 1) < 0.03
    assert abs(float(coarse.std()) / poisson_neglog_std(4.0, 1e4, 16) - 1) < 0.08


def test_intensity_transform():
    z = torch.tensor([0.5, 2.0], dtype=torch.float64)
    assert torch.equal(apply_transform(z, {}), z)
    assert torch.allclose(apply_transform(z, {"gain": 2.0, "offset": -1.0, "gamma": 1.0}), 2 * z - 1)
    assert torch.allclose(apply_transform(z, {"gamma": 2.0}), z**2)


def test_clinical_view_beam_directions():
    # world RAS: index 1 = anterior, 2 = superior; source posterior, beam toward anterior
    ap = beam_direction(*CLINICAL_VIEWS["AP"])
    inlet = beam_direction(*CLINICAL_VIEWS["inlet"])
    outlet = beam_direction(*CLINICAL_VIEWS["outlet"])
    assert np.allclose(ap, [0, 1, 0])
    assert inlet[1] > 0 and inlet[2] > 0 and abs(inlet[0]) < 1e-12  # toward anterior-superior
    assert outlet[1] > 0 and outlet[2] < 0 and abs(outlet[0]) < 1e-12  # toward anterior-inferior
    assert np.isclose(np.degrees(np.arctan2(inlet[2], inlet[1])), 25.0)
    assert np.isclose(np.degrees(np.arctan2(-outlet[2], outlet[1])), 40.0)
