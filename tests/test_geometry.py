"""Camera geometry conventions (no data needed)."""

import math

import pytest
import torch
from nanodrr.data import Subject

from x1nbv.geometry import Intrinsics, apply, invert_rigid, project, translation

INTR = Intrinsics(sdd=1020.0, delx=0.194 * 1436 / 48, dely=0.194 * 1436 / 48, x0=0.3, y0=-0.7, height=48, width=48)


def random_rigid(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(4, generator=g, dtype=torch.float64)
    q = q / q.norm()
    w, x, y, z = q
    R = torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=torch.float64,
    )
    T = torch.eye(4, dtype=torch.float64)
    T[:3, :3] = R
    T[:3, 3] = 100 * torch.randn(3, generator=g, dtype=torch.float64)
    return T


def test_invert_rigid():
    T = random_rigid(0)
    assert torch.allclose(invert_rigid(T) @ T, torch.eye(4, dtype=torch.float64), atol=1e-12)


def test_resized_keeps_detector_extent():
    r = INTR.resized(17, 23)
    assert math.isclose(r.width * r.delx, INTR.width * INTR.delx)
    assert math.isclose(r.height * r.dely, INTR.height * INTR.dely)
    # principal point keeps its physical position: (cx - W/2) * delx is invariant
    assert math.isclose((r.cx - r.width / 2) * r.delx, (INTR.cx - INTR.width / 2) * INTR.delx)


def test_project_matches_nanodrr_ray_targets():
    """A point on the ray through pixel [r, c] projects to (c + 0.5, r + 0.5)."""
    from nanodrr.drr.renderer import _make_tgt

    rt_inv = random_rigid(1)
    tgt = _make_tgt(INTR.K().inverse()[None], torch.tensor([INTR.sdd], dtype=torch.float64), INTR.height, INTR.width, "cpu", torch.float64)[0]
    for frac in (0.3, 0.7):
        pts = apply(rt_inv, frac * tgt)  # points between source and detector, world frame
        uv, z = project(pts, rt_inv, INTR)
        v, u = torch.meshgrid(torch.arange(INTR.height) + 0.5, torch.arange(INTR.width) + 0.5, indexing="ij")
        assert torch.allclose(uv[:, 0], u.flatten().double(), atol=1e-6)
        assert torch.allclose(uv[:, 1], v.flatten().double(), atol=1e-6)
        assert (z > 0).all()


@pytest.mark.parametrize("backend", ["torch"])
def test_render_blob_centroid_matches_projection(backend):
    """Render a small attenuating ball; its image centroid must equal the projected ball centre."""
    n = 64
    spacing = 1.0
    affine = torch.eye(4, dtype=torch.float64)
    affine[:3, :3] *= spacing
    affine[:3, 3] = torch.tensor([-30.0, 12.0, 400.0])  # arbitrary origin
    centre_vox = torch.tensor([40.3, 21.7, 33.1], dtype=torch.float64)  # (i, j, k)
    centre_world = affine[:3, :3] @ centre_vox + affine[:3, 3]
    k, j, i = torch.meshgrid(torch.arange(n), torch.arange(n), torch.arange(n), indexing="ij")
    d2 = (i - centre_vox[0]) ** 2 + (j - centre_vox[1]) ** 2 + (k - centre_vox[2]) ** 2
    vol = torch.exp(-d2 / (2 * 2.0**2)).float()[None, None]  # (1, 1, D=k, H=j, W=i)
    v2g = Subject._make_voxel_to_grid(vol.shape)
    subj = Subject(
        vol,
        torch.zeros_like(vol),
        affine.float(),
        affine.inverse().float(),
        v2g,
        centre_world.float(),
        convert_to_mu=False,
    )
    # camera ~600 mm from the blob, looking at it
    rt_inv = random_rigid(3)
    R = rt_inv[:3, :3]
    rt_inv[:3, 3] = centre_world - 600 * R[:, 2] + 5 * R[:, 0]
    intr = Intrinsics(sdd=1000.0, delx=0.5, dely=0.5, x0=1.0, y0=-2.0, height=96, width=96)
    img = intr.drr(dtype=torch.float32)(subj, rt_inv[None].float(), n_samples=2000, backend=backend)[0, 0].double()
    v, u = torch.meshgrid(torch.arange(96) + 0.5, torch.arange(96) + 0.5, indexing="ij")
    w = img / img.sum()
    uc, vc = (w * u).sum().item(), (w * v).sum().item()
    uv, _ = project(centre_world[None], rt_inv, intr)
    # a Gaussian blob projects (to first order) to a blob centred at the projected centre
    assert abs(uc - uv[0, 0].item()) < 0.05
    assert abs(vc - uv[0, 1].item()) < 0.05


def test_translation():
    t = torch.tensor([[1.0, 2.0, 3.0]])
    T = translation(t)
    assert T.shape == (1, 4, 4)
    assert torch.equal(T[0, :3, 3], t[0])
