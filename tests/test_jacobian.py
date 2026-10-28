"""Jacobians of the multi-body render (x1nbv.fisher.jacobian) on a phantom, float64 torch backend."""

import numpy as np
import pytest
import torch

from tests.phantoms import phantom, small_detector
from x1nbv.fisher.fisher import flat, profiled_information, schur_complement
from x1nbv.fisher.jacobian import (
    camera_jacobian_fd,
    derivative_volumes,
    jacobian_autograd,
    jacobian_fd,
    jacobian_gradvol,
)
from x1nbv.geometry import invert_rigid
from x1nbv.reg.pose import fragment_poses, pivot_transform
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.fragments import decompose, explicit_body_plan

PLAN = explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1])
DEV = "cuda" if torch.cuda.is_available() else "cpu"
XI_BASE = [[0.05, -0.03, 0.08, 2.0, -1.0, 1.5], [-0.04, 0.02, 0.01, -1.0, 0.5, 2.0]]


@pytest.fixture(scope="module")
def setup():
    vol, lab = phantom(True, blur=1.0)  # CT-like edge blur
    dec = decompose(vol, lab, PLAN)
    r = MultiBodyRenderer(dec, small_detector(24, 128.0), device=DEV, step_mm=0.3, dtype=torch.float64, backend="torch")
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, vol.center(), 600.0) for o, a in ((0, 0), (30, -20))]))
    base = fragment_poses(torch.tensor(XI_BASE, dtype=torch.float64), r.pivots.cpu()).to(DEV)
    return vol, dec, r, rt, base


def rel(a, b):
    return float((a - b).norm() / b.norm())


def test_fd_matches_jacrev(setup):
    _, _, r, rt, base = setup
    Ja = jacobian_autograd(r, rt, base, chunk_size=64)
    assert rel(jacobian_fd(r, rt, base, h_rot=1e-6, h_trans=1e-5), Ja) < 1e-5
    assert rel(jacobian_fd(r, rt, base), Ja) < 0.05  # brief's steps (1e-3 rad, 0.1 mm)


def test_gradvol_matches_fd(setup):
    _, dec, r, rt, base = setup
    Jf = jacobian_fd(r, rt, base, h_rot=1e-5, h_trans=1e-4)
    Jg = jacobian_gradvol(r, derivative_volumes(dec, DEV, torch.float64), rt, base)
    cos = torch.nn.functional.cosine_similarity(Jg.flatten(3), Jf.flatten(3), dim=-1)  # (V, K, 6)
    norms = Jf.flatten(3).norm(dim=-1)
    # Body 0 (ellipsoid with a dense shell). Body 1 is a sphere: its spin about the centroid shows only
    # through voxel-scale texture, where FD (derivative of the trilinear interpolant) and gradient
    # volumes (interpolated central differences) differ by construction. Near-null columns (depth in
    # the AP view) are excluded as well.
    unit = torch.tensor([1 / 50.0] * 3 + [1.0] * 3, dtype=norms.dtype, device=norms.device)  # per rad -> per 50 mm
    n0 = norms[:, 0] * unit
    strong = n0 > 0.05 * n0.amax(-1, keepdim=True)
    assert cos[:, 0][strong].min() > 0.95


def test_camera_jacobian_matches_jacrev(setup):
    vol, _, r, rt, base = setup
    pivot = torch.from_numpy(vol.center())

    def f(xc):
        Tc = pivot_transform(xc[:3], xc[3:], pivot.to(xc))
        return r(invert_rigid(Tc) @ rt.to(xc), base)[:, 0]

    Ja = torch.func.jacrev(f, chunk_size=64)(torch.zeros(6, dtype=torch.float64, device=DEV)).permute(0, 3, 1, 2)
    Jc = camera_jacobian_fd(r, rt, base, pivot, h_rot=1e-6, h_trans=1e-5)
    assert rel(Jc, Ja) < 1e-3  # background samples crossing voxel faces within +-h (kinks)


def test_single_view_depth_is_nearly_null(setup):
    """One AP view: each body's weakest translation is along the ray through its centroid."""
    vol, dec, r, rt, base = setup
    r.set_resolution(48)
    try:
        J = flat(jacobian_fd(r, rt, base))  # (V, 12, H, W)
        x = r(rt.to(DEV), base)[:, 0]
        Fv = profiled_information(J, x)  # per view, sigma = 1
        c_now = (base[:, :3, :3] @ r.pivots[..., None])[..., 0] + base[:, :3, 3]
        src = rt[0, :3, 3].to(DEV)
        ratios_1, ratios_2 = [], []
        for k in range(2):
            keep = list(range(6 * k + 3, 6 * k + 6))
            S1 = schur_complement(Fv[0], keep)
            lam, vec = torch.linalg.eigh(S1)
            ray = (c_now[k] - src) / (c_now[k] - src).norm()
            assert abs(float(vec[:, 0] @ ray)) > np.cos(np.deg2rad(10))
            ratios_1.append(float(lam[0] / lam[-1]))
            lam2 = torch.linalg.eigvalsh(schur_complement(Fv.sum(0), keep))
            ratios_2.append(float(lam2[0] / lam2[-1]))
        assert max(ratios_1) < 1e-2
        assert all(b > 10 * a for a, b in zip(ratios_1, ratios_2))  # a second view 36 deg away fixes depth
    finally:
        r.set_resolution(24)
