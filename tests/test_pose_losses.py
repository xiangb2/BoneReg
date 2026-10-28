import numpy as np
import roma
import torch

from x1nbv.reg.losses import GMNCC, ncc
from x1nbv.reg.pose import fragment_poses, pivot_transform, so3_exp
from x1nbv.scene.carm import carm_rt_inv


def test_so3_exp_matches_roma_and_is_smooth():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(50, 3, generator=g, dtype=torch.float64)
    w = torch.cat([w, 1e-6 * w[:10], torch.zeros(1, 3, dtype=torch.float64)])
    R = so3_exp(w)
    assert torch.allclose(R, roma.rotvec_to_rotmat(w), atol=1e-12)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3, dtype=torch.float64).expand_as(R), atol=1e-12)
    z = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    (so3_exp(z) * torch.arange(9.0, dtype=torch.float64).reshape(3, 3)).sum().backward()
    assert torch.isfinite(z.grad).all()


def test_pivot_transform_moves_pivot_by_t():
    c = torch.tensor([10.0, -20.0, 300.0], dtype=torch.float64)
    w = torch.tensor([0.1, -0.05, 0.2], dtype=torch.float64)
    t = torch.tensor([1.0, 2.0, -3.0], dtype=torch.float64)
    T = pivot_transform(w, t, c)
    assert torch.allclose(T[:3, :3] @ c + T[:3, 3], c + t, atol=1e-12)
    # first-order motion of a point q: w x (q - c) + t
    q = c + torch.tensor([30.0, -5.0, 12.0], dtype=torch.float64)
    eps = 1e-7
    Te = pivot_transform(eps * w, eps * t, c)
    dq = (Te[:3, :3] @ q + Te[:3, 3] - q) / eps
    assert torch.allclose(dq, torch.linalg.cross(w, q - c) + t, atol=1e-5)


def test_fragment_poses_batch_shapes():
    piv = torch.randn(3, 3, dtype=torch.float64)
    xi = torch.zeros(5, 3, 6, dtype=torch.float64)
    T = fragment_poses(xi, piv)
    assert T.shape == (5, 3, 4, 4)
    assert torch.allclose(T, torch.eye(4, dtype=torch.float64).expand_as(T))


def test_gmncc_matches_xvr():
    from xvr.register.losses import GradientMultiscaleNormalizedCrossCorrelation2d as XvrGMNCC

    g = torch.Generator().manual_seed(1)
    x = torch.rand(3, 1, 40, 36, generator=g)
    y = 0.7 * x + 0.3 * torch.rand(3, 1, 40, 36, generator=g)
    ours = GMNCC()(x, y)
    ref = XvrGMNCC()(x, y)
    assert torch.allclose(ours, ref, atol=1e-5)
    # float64 path agrees too
    assert torch.allclose(GMNCC()(x.double(), y.double()).float(), ref, atol=1e-5)


def test_ncc_gain_offset_invariance():
    g = torch.Generator().manual_seed(2)
    x = torch.rand(2, 1, 32, 32, generator=g, dtype=torch.float64)
    assert torch.allclose(ncc(x, 3.0 * x + 2.0, eps=0.0), torch.ones(2, dtype=torch.float64), atol=1e-12)


def test_carm_reference_and_angles():
    iso = np.array([1.0, 2.0, 3.0])
    T = carm_rt_inv(0.0, 0.0, iso, 600.0)
    assert np.allclose(T[:3, 2], [0, 1, 0])  # beam toward anterior
    assert np.allclose(T[:3, 1], [0, 0, -1])  # image rows go inferior
    assert np.allclose(T[:3, 3], iso - [0, 600, 0])
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
    assert np.allclose(carm_rt_inv(90.0, 0.0, iso, 600.0)[:3, 2], [-1, 0, 0])  # LAO 90: beam toward left
    assert np.allclose(carm_rt_inv(0.0, 90.0, iso, 600.0)[:3, 2], [0, 0, 1])  # cranial 90: beam toward head
