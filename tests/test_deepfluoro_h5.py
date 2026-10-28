"""Original DeepFluoro HDF5: specimen mapping, landmark reprojection, femur poses."""

import numpy as np
import pytest
import torch

from x1nbv.geometry import project
from x1nbv.io.deepfluoro_h5 import DEFAULT_H5, SPECIMEN, body_displacement, load_h5_view, lps_to_world, open_h5
from x1nbv.io.deepfluoro_xvr import DEFAULT_ROOT, load_subject

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not DEFAULT_H5.exists() or not DEFAULT_ROOT.exists(), reason="DeepFluoro data not downloaded"),
]


@pytest.fixture(scope="module")
def h5():
    f = open_h5()
    yield f
    f.close()


def test_specimen_mapping(h5):
    import nibabel as nib

    for sid, spec in SPECIMEN.items():
        s = load_subject(sid)
        nii = nib.load(str(s.volume_path))
        g = h5[spec]
        assert tuple(g["vol/pixels"].shape[::-1]) == nii.shape
        assert np.allclose(g["vol/origin"][()].ravel(), nii.affine[:3, 3], atol=1e-3)
        assert len(g["projections"]) == len(s.view_ids)


def test_fiducials_equal_h5_landmarks(h5):
    from x1nbv.geometry import apply
    from x1nbv.io.deepfluoro_xvr import FIDUCIAL_NAMES

    for sid in (1, 6):
        s = load_subject(sid)
        M = lps_to_world(h5, s)
        lps = torch.tensor(np.stack([h5[SPECIMEN[sid]]["vol-landmarks"][n][()].ravel() for n in FIDUCIAL_NAMES]), dtype=torch.float64)
        assert torch.allclose(apply(M, lps), s.fiducials, atol=1e-3)


def test_landmark_reprojection_is_exact(h5):
    """Projected 3D fiducials (xvr pose, our intrinsics) reproduce the HDF5 2D landmarks."""
    for sid in (3, 4):
        s = load_subject(sid)
        for vid in s.view_ids[::4]:
            v = s.view(vid, load_masks=False)
            hv = load_h5_view(h5, sid, vid)
            uv, _ = project(s.fiducials, v.rt_inv, v.intrinsics)
            assert (uv - hv.landmarks2d).norm(dim=1).max().item() < 0.01


@pytest.mark.gpu
def test_femur_pose_matches_2d_segmentation(h5):
    from x1nbv.io.deepfluoro_xvr import silhouette_subject

    if not torch.cuda.is_available():
        pytest.skip("GPU needed")
    dev = torch.device("cuda")
    sid = 6
    s = load_subject(sid)
    M = lps_to_world(h5, s)
    sil = silhouette_subject(s).to(dev)
    checked = 0
    for vid in s.view_ids:
        hv = load_h5_view(h5, sid, vid)
        if not hv.femur_good_fov["right"]:
            continue
        v = s.view(vid)
        cam = torch.linalg.inv(body_displacement(hv, M, "right")) @ v.rt_inv
        with torch.no_grad():
            pf = v.intrinsics.drr(device=dev)(sil, cam[None].float().to(dev), n_samples=600)[0, 6] > 0.5
        gt = v.masks2d[5].to(dev)
        dice = (2 * (pf & gt).sum() / (pf.sum() + gt.sum())).item()
        assert dice > 0.98, (vid, dice)
        checked += 1
        if checked == 3:
            break
    assert checked == 3
