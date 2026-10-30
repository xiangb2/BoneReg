"""Untracked C-arm: camera parameterization, camera step, camera marginalization in the planner."""

import math

import numpy as np
import torch

from tests.phantoms import phantom, small_detector
from x1nbv.fisher.tre import pose_tre
from x1nbv.plan.info import candidate_hessians, posterior_state
from x1nbv.reg.camera import CameraPrior, camera_motion, camera_params, corrected, register_cameras
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.fragments import decompose, explicit_body_plan

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BACKEND = "triton" if DEV == "cuda" else "torch"
f64 = torch.float64


def test_camera_params_round_trip():
    g = torch.Generator().manual_seed(0)
    c = torch.randn(4, 6, generator=g, dtype=f64) * torch.tensor([0.05] * 3 + [8.0] * 3, dtype=f64)
    p = torch.tensor([10.0, -20.0, 300.0], dtype=f64)
    assert torch.allclose(camera_params(camera_motion(c, p), p), c, atol=1e-10)


def test_confine_keeps_composed_corrections_in_the_prior_region():
    from x1nbv.reg.camera import confine

    p = torch.tensor([10.0, -20.0, 300.0], dtype=f64)
    prior = CameraPrior(math.radians(1.0), 10.0, p)
    C = camera_motion(torch.tensor([[0.01, 0.0, -0.01, 5.0, -3.0, 8.0], [0.0] * 6, [0.07, 0.0, 0.0, 30.0, 0.0, 0.0]], dtype=f64), p)
    d = torch.tensor([[0.002, 0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.05, 0.0, 0.0, 60.0, 0.0], [0.0] * 6], dtype=f64)
    dc = confine(d, C, prior, 4.10)
    c_before = camera_params(camera_motion(d, p) @ C, p)
    c_after = camera_params(camera_motion(dc, p) @ C, p)
    m = prior.mahalanobis(c_after)
    assert torch.allclose(dc[0], d[0])  # inside: unchanged
    assert abs(float(m[1]) - 4.10) < 1e-9 and abs(float(m[2]) - 4.10) < 1e-9  # outside (step or start): onto the boundary
    for i in (1, 2):  # radially: same direction in prior-whitened coordinates
        s = torch.tensor([prior.sigma_rot] * 3 + [prior.sigma_trans] * 3, dtype=f64)
        a, b = c_before[i] / s, c_after[i] / s
        assert float(a @ b / (a.norm() * b.norm())) > 1 - 1e-12


def _scene():
    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2]}, static_labels=[1, 3]))  # static slab + sphere anchor the camera
    intr = small_detector(64, 128.0)
    iso = vol.center()
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, iso, 600.0) for o, a in ((0, 0), (35, 0))]))
    return vol, dec, intr, rt, torch.from_numpy(iso)


def test_camera_step_recovers_an_execution_error():
    vol, dec, intr, rt, iso = _scene()
    rt = rt.to(DEV)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    I = torch.eye(4, dtype=f64, device=DEV)[None]
    c_true = torch.tensor([[0.01, -0.015, 0.02, 2.0, -1.5, 3.0], [-0.02, 0.01, 0.01, -2.5, 1.0, -1.0]], dtype=f64, device=DEV)
    C_true = camera_motion(c_true, iso.to(DEV))
    pyr = {}
    with torch.no_grad():
        for s in (16, 32):
            r.set_intrinsics(intr.resized(s))
            pyr[s] = r(corrected(rt, C_true), I).double()
    prior = CameraPrior(math.radians(1.5), 10.0, iso.to(DEV))
    C, info = register_cameras(r, intr, rt, pyr, I, torch.eye(4, dtype=f64, device=DEV).repeat(2, 1, 1), GMNCC(standardize=True),
                               RegConfig(scales=(16, 32), max_iter=400), prior)
    from x1nbv.geometry import project

    corners = torch.from_numpy(vol.corners()).to(DEV)
    # what a view observes is the scene's projection; the camera's depth along its own beam is only seen
    # through magnification, so compare projections (32 px detector, 4 mm pixels)
    uv_est, _ = project(corners, corrected(rt, C), intr.resized(32))
    uv_true, _ = project(corners, corrected(rt, C_true), intr.resized(32))
    assert float((uv_est - uv_true).norm(dim=-1).max()) < 0.25  # px (coarse float32 camera step on a 32 px detector)


def test_candidate_camera_elimination_limits():
    vol, dec, intr, rt, iso = _scene()
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    I = torch.eye(4, dtype=f64, device=DEV)[None]
    loss = GMNCC(standardize=True)
    H0 = candidate_hessians(r, rt.to(DEV), I, loss, 1e-3)
    tight = CameraPrior(1e-7, 1e-6, iso.to(DEV))  # camera known: no loss of information
    Ht = candidate_hessians(r, rt.to(DEV), I, loss, 1e-3, cam_prior=tight, tau=1.0)
    assert torch.allclose(Ht, H0, rtol=1e-4, atol=1e-8 * float(H0.abs().max()))
    loose = CameraPrior(1.0, 1e4, iso.to(DEV))  # camera unknown
    Hl = candidate_hessians(r, rt.to(DEV), I, loss, 1e-3, cam_prior=loose, tau=1.0)
    for n in range(2):  # eliminating the camera never adds information
        assert float(torch.linalg.eigvalsh(H0[n] - Hl[n]).min()) > -1e-8 * float(H0[n].abs().max())


def test_untracked_posterior_marginal_is_wider():
    vol, dec, intr, rt, iso = _scene()
    rt = rt.to(DEV)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr.resized(32), device=DEV, dtype=f64, backend="torch", supersample=2)
    I = torch.eye(4, dtype=f64, device=DEV)[None]
    with torch.no_grad():
        x = r64(rt, I)[:, 0]
    y = x + 0.02 * x.std() * torch.randn(x.shape, generator=torch.Generator(device=DEV).manual_seed(0), dtype=f64, device=DEV)
    prior = PosePrior(I.clone(), torch.from_numpy(dec.pivots()), math.radians(5), 10.0)
    from x1nbv.scene.targets import surface_points

    q = [torch.from_numpy(surface_points(f.mask, 100, seed=0)).to(DEV) for f in dec.fragments]
    loss = GMNCC(standardize=True)
    st_t = posterior_state(r, x, y, rt, I, loss, prior, 1e-4, 1.0, q)
    st_u = posterior_state(r, x, y, rt, I, loss, prior, 1e-4, 1.0, q, cam_prior=CameraPrior(math.radians(1.5), 10.0, iso.to(DEV)))
    st_k = posterior_state(r, x, y, rt, I, loss, prior, 1e-4, 1.0, q, cam_prior=CameraPrior(1e-8, 1e-7, iso.to(DEV)))
    assert st_u.G.shape == (6 + 12, 6 + 12)
    Dt, Du, Dk = st_t.body_covariance(), st_u.body_covariance(), st_k.body_covariance()
    # a camera known exactly (tight prior) reproduces the tracked posterior
    assert torch.allclose(Dk, Dt, rtol=1e-4, atol=1e-6 * float(Dt.abs().max()))
    # unknown cameras: more total uncertainty (the sandwich of an inefficient loss need not grow in every
    # direction, unlike an inverse Fisher information)
    assert float(torch.trace(Du)) > 1.05 * float(torch.trace(Dt))
