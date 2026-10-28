"""DeepFluoro (xvr-data) loader conventions, cross-checked against diffdrr 0.6.1 as used by xvr."""

from pathlib import Path

import pytest
import torch

from x1nbv.geometry import project
from x1nbv.io.deepfluoro_xvr import DEFAULT_ROOT, QUESTIONABLE, load_subject

pytestmark = pytest.mark.data
needs_data = pytest.mark.skipif(not (DEFAULT_ROOT / "subject03").exists(), reason="xvr-data not downloaded")


@needs_data
def test_subject_inventory():
    counts = {sid: len(load_subject(sid).view_ids) for sid in range(1, 7)}
    assert counts == {1: 111, 2: 104, 3: 24, 4: 48, 5: 55, 6: 24}
    assert QUESTIONABLE == {1: {3, 50}, 4: {2, 4}}


@needs_data
def test_poses_are_proper_and_face_the_anatomy():
    s = load_subject(3)
    for vid in s.view_ids:
        v = s.view(vid, load_masks=False)
        R = v.rt_inv[:3, :3]
        assert torch.allclose(R.T @ R, torch.eye(3, dtype=R.dtype), atol=1e-5)
        assert abs(torch.det(R).item() - 1) < 1e-5
        _, z = project(s.fiducials, v.rt_inv, v.intrinsics)
        assert (z > 300).all() and (z < v.intrinsics.sdd).all(), "fiducials must lie between source and detector"


@needs_data
def test_projection_matches_diffdrr():
    """Our projection equals diffdrr.perspective_projection (as xvr renders) up to the documented
    principal-point choice: diffdrr puts it at (H/2 - 0.5, W/2 - 0.5); ours is (cx, cy)."""
    from diffdrr.data import read
    from diffdrr.drr import DRR
    from diffdrr.pose import RigidTransform

    s = load_subject(3)
    sub = read(str(s.volume_path), orientation="PA")
    for vid in (0, 12):
        meta = torch.load(s.root / "xrays" / f"{vid:03d}.pt", weights_only=True)
        mi = meta["intrinsics"]
        dd = DRR(sub, sdd=mi["sdd"], height=1436, delx=mi["delx"], x0=mi["x0"], y0=mi["y0"], reverse_x_axis=True)
        fid_c = (s.fiducials - s.center)[None].float()
        uv_d = dd.perspective_projection(RigidTransform(meta["pose"]), fid_c)[0].double()
        v = s.view(vid, load_masks=False)
        uv, _ = project(s.fiducials, v.rt_inv, v.intrinsics)
        H, W = v.intrinsics.height, v.intrinsics.width
        assert torch.allclose(uv[:, 0] - uv_d[:, 0], torch.full_like(uv[:, 0], v.intrinsics.cx - (W / 2 - 0.5)), atol=2e-3)
        assert torch.allclose(uv[:, 1] - uv_d[:, 1], torch.full_like(uv[:, 1], v.intrinsics.cy - (H / 2 - 0.5)), atol=2e-3)


@needs_data
@pytest.mark.gpu
def test_render_matches_diffdrr():
    """nanodrr at our pose reproduces diffdrr's render (uncorrected affine, as xvr): high NCC, no shift."""
    from diffdrr.data import read
    from diffdrr.drr import DRR
    from diffdrr.pose import RigidTransform

    from x1nbv.io.deepfluoro_xvr import ct_subject

    if not torch.cuda.is_available():
        pytest.skip("GPU needed")
    dev = torch.device("cuda")
    s = load_subject(3)
    vid = 5
    meta = torch.load(s.root / "xrays" / f"{vid:03d}.pt", weights_only=True)
    mi = meta["intrinsics"]
    H = 179
    dd = DRR(read(str(s.volume_path), orientation="PA"), sdd=mi["sdd"], height=H, delx=mi["delx"] * 1436 / H, x0=mi["x0"], y0=mi["y0"], reverse_x_axis=True).to(dev)
    with torch.no_grad():
        a = dd(RigidTransform(meta["pose"].to(dev)))[0, 0]
        v = s.view(vid, load_masks=False)
        ct = ct_subject(s, voxel_shift=(0.0, 0.0, 0.0)).to(dev)
        b = v.intrinsics.resized(H).drr(device=dev)(ct, v.rt_inv[None].float().to(dev), n_samples=800)[0, 0]

    def ncc(x, y):
        x = (x - x.mean()) / x.std()
        y = (y - y.mean()) / y.std()
        return (x * y).mean().item()

    assert ncc(a, b) > 0.97
    assert ncc(a, b) > ncc(a, b.flip(-1)) + 0.2
    assert ncc(a, b) > ncc(a, b.flip(-2)) + 0.2
    # intensity-weighted centroids agree to a fraction of a pixel
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(H, device=dev) + 0.5, indexing="ij")
    ca = torch.stack([(a * uu).sum() / a.sum(), (a * vv).sum() / a.sum()])
    cb = torch.stack([(b * uu).sum() / b.sum(), (b * vv).sum() / b.sum()])
    assert (ca - cb).abs().max().item() < 0.3


@needs_data
def test_masks_and_image_shapes():
    s = load_subject(6)
    v = s.view(0)
    assert v.image.shape == (1, 1, 1436, 1436)
    assert v.masks2d.shape == (7, 1436, 1436) and v.masks2d.dtype == torch.bool
    assert v.intrinsics.height == v.intrinsics.width == 1436
    assert torch.isfinite(v.image).all()
