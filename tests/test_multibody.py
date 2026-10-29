"""Multi-body renderer on a synthetic phantom (CPU torch backend; one GPU test for Triton)."""

import numpy as np
import pytest
import torch

from tests.phantoms import phantom, small_detector
from x1nbv.geometry import project
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.pose import fragment_poses
from x1nbv.render.multibody import MultiBodyRenderer, render_volume
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.fragments import decompose, explicit_body_plan, resample_moved

PLAN = explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1])
ANGLES = ((0.0, 0.0), (30.0, -20.0), (-40.0, 25.0))


def cams(vol, angles=ANGLES, sid=600.0):
    return torch.from_numpy(np.stack([carm_rt_inv(o, a, vol.center(), sid) for o, a in angles]))


def rel(a, b):
    return float((a - b).norm() / b.norm())


def nrmse(a, b):
    return float((a - b).pow(2).mean().sqrt() / (b.max() - b.min()))


@pytest.mark.parametrize("oblique", [False, True])
def test_identity_equals_full_render(oblique):
    vol, lab = phantom(oblique)
    dec = decompose(vol, lab, PLAN)
    intr = small_detector(64)
    r = MultiBodyRenderer(dec, intr, device="cpu", step_mm=0.1, backend="torch")
    rt = cams(vol)
    full = render_volume(vol, intr, rt, step_mm=0.1, device="cpu", backend="torch")
    assert rel(r(rt), full) < 1e-3


def _poses(r, xi_list):
    xi = torch.tensor(xi_list, dtype=torch.float64)
    return fragment_poses(xi, r.pivots)


@pytest.mark.parametrize(
    "xi_list,tol",
    [
        # integer-voxel translations (axis-aligned phantom: resampling is exact)
        ([[0, 0, 0, 3.0, -2.4, 1.8], [0, 0, 0, -2.0, 0.0, 2.7]], 2e-3),
        # rotations + sub-voxel translations (trilinear resampling smooths the reference)
        ([[0.08, -0.05, 0.12, 2.3, -1.7, 3.1], [-0.1, 0.06, 0.0, -3.3, 2.2, 0.4]], 1e-2),
    ],
)
def test_motion_matches_physically_moved_volume(xi_list, tol):
    vol, lab = phantom(False)
    dec = decompose(vol, lab, PLAN)
    intr = small_detector(64)
    r = MultiBodyRenderer(dec, intr, device="cpu", step_mm=0.1, backend="torch")
    rt = cams(vol)
    T = _poses(r, xi_list)
    moved = resample_moved(dec.background, [f.excess for f in dec.fragments], list(T.numpy()), order=1)
    ref = render_volume(moved, intr, rt, step_mm=0.1, device="cpu", backend="torch")
    unmoved = render_volume(vol, intr, rt, step_mm=0.1, device="cpu", backend="torch")
    mb = r(rt, T)
    assert nrmse(mb, ref) < tol
    # the motion signal itself is reproduced (sign and size of the change)
    assert float((mb - ref).norm() / (ref - unmoved).norm()) < 10 * tol


def test_supersampling_is_area_average_of_finer_render():
    vol, lab = phantom(True)
    dec = decompose(vol, lab, PLAN)
    rt = cams(vol)
    T = _poses(MultiBodyRenderer(dec, small_detector(16), device="cpu", backend="torch"), [[0.05, 0, 0, 1.0, 2.0, 0], [0, 0, 0, 0, 0, 0]])
    ss = MultiBodyRenderer(dec, small_detector(16), device="cpu", step_mm=0.3, backend="torch", supersample=3)
    fine = MultiBodyRenderer(dec, small_detector(48), device="cpu", step_mm=0.3, backend="torch")
    a = ss(rt, T)
    b = torch.nn.functional.avg_pool2d(fine(rt, T), 3)
    assert a.shape == (3, 1, 16, 16)
    assert rel(a, b) < 1e-6


def test_translation_moves_projection_the_right_way():
    vol, lab = phantom(True)
    dec = decompose(vol, lab, PLAN)
    intr = small_detector(64)
    r = MultiBodyRenderer(dec, intr, device="cpu", step_mm=0.2, backend="torch")
    rt = cams(vol, angles=((20.0, 10.0),))
    t = torch.tensor([6.0, -3.0, 8.0], dtype=torch.float64)
    T = torch.eye(4, dtype=torch.float64)
    T[:3, 3] = t

    def img_centroid(img):
        img = img[0, 0].double().clamp(min=0)
        v, u = torch.meshgrid(torch.arange(64.0) + 0.5, torch.arange(64.0) + 0.5, indexing="ij")
        v, u = v.double(), u.double()
        return torch.stack([(img * u).sum(), (img * v).sum()]) / img.sum()

    c = torch.from_numpy(dec.fragments[0].centroid)
    d_img = img_centroid(r.render_fragment(0, rt, T)) - img_centroid(r.render_fragment(0, rt))
    p0, _ = project(c[None], rt[0], intr)
    p1, _ = project((c + t)[None], rt[0], intr)
    assert d_img.norm() > 3.0  # a visible motion
    assert torch.allclose(d_img, (p1 - p0)[0], atol=0.1)


def test_loss_gradient_matches_finite_differences():
    vol, lab = phantom(True)
    dec = decompose(vol, lab, PLAN)
    intr = small_detector(32)
    r = MultiBodyRenderer(dec, intr, device="cpu", step_mm=0.5, dtype=torch.float64, backend="torch")
    rt = cams(vol)[:2]
    target = r(rt).detach()
    sim = GMNCC()
    g = torch.Generator().manual_seed(3)
    xi0 = torch.cat([0.03 * torch.randn(2, 3, generator=g), 1.5 * torch.randn(2, 3, generator=g)], 1).double()

    def loss(xi):
        return (1.0 - sim(r(rt, fragment_poses(xi, r.pivots)), target)).sum()

    xi = xi0.clone().requires_grad_(True)
    loss(xi).backward()
    grad = xi.grad.clone()
    fd = torch.zeros_like(xi0)
    h = 1e-6
    with torch.no_grad():
        for k in range(2):
            for j in range(6):
                e = torch.zeros_like(xi0)
                e[k, j] = h
                fd[k, j] = (loss(xi0 + e) - loss(xi0 - e)) / (2 * h)
    assert float((grad - fd).norm() / fd.norm()) < 1e-4


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_triton_matches_torch_backend():
    vol, lab = phantom(True)
    dec = decompose(vol, lab, PLAN)
    intr = small_detector(128)
    rt = cams(vol)
    T = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    T[0, :3, 3] = torch.tensor([2.0, -1.0, 3.0])
    a = MultiBodyRenderer(dec, intr, device="cuda", step_mm=0.3, backend="triton")(rt, T)
    b = MultiBodyRenderer(dec, intr, device="cuda", step_mm=0.3, backend="torch")(rt, T)
    assert rel(a, b) < 1e-4


def test_torch_backend_view_chunking_is_exact():
    import numpy as np
    import torch

    from tests.phantoms import phantom, small_detector
    from x1nbv.render.multibody import MultiBodyRenderer
    from x1nbv.scene.carm import carm_rt_inv
    from x1nbv.scene.fragments import decompose, explicit_body_plan

    vol, lab = phantom(True)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2]}, static_labels=[1, 3]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = MultiBodyRenderer(dec, small_detector(32, 128.0), device=dev, dtype=torch.float64, backend="torch", supersample=2)
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, 0, vol.center(), 600.0) for o in (0, 20, 40)]))
    with torch.no_grad():
        a = r(rt)
        r.max_samples_torch = 1  # forces one view per call
        b = r(rt)
    assert torch.allclose(a, b, rtol=1e-12, atol=1e-14)  # same per-view computation, round-off only
