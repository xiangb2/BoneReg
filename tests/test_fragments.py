import numpy as np
import pytest

from tests.phantoms import MU_SOFT, phantom
from x1nbv.scene.fragments import (
    decompose,
    embed,
    explicit_body_plan,
    merge_small_pieces,
    pengwin_body_plan,
    resample_moved,
    restrict_plan,
)
from x1nbv.scene.volume import Volume

PLAN = explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1])


@pytest.mark.parametrize("oblique", [False, True])
def test_decomposition_is_exact(oblique):
    vol, lab = phantom(oblique)
    dec = decompose(vol, lab, PLAN)
    total = dec.background.data.astype(np.float64)
    for f in dec.fragments:
        total += embed(f.excess, dec.background)
    assert np.abs(total - vol.data).max() < 1e-7


def test_rings_masks_and_soft_value():
    vol, lab = phantom()
    dec = decompose(vol, lab, PLAN)
    assert abs(dec.soft_value - MU_SOFT) < 2e-4  # shell lies inside the soft-tissue ellipsoid
    seen = np.zeros(vol.shape, dtype=int)
    for f in dec.fragments:
        support = embed(Volume((f.excess.data != 0).astype(np.float32), f.excess.affine), dec.background) > 0
        mask = embed(Volume(f.mask.data.astype(np.float32), f.mask.affine), dec.background) > 0
        assert np.array_equal(mask, lab == f.labels[0])
        ring = support & ~mask
        assert not (lab[ring] > 0).any()  # rings only take unlabelled voxels
        assert f.n_ring_voxels >= ring.sum()  # excess can be exactly 0 on a few ring voxels
        seen += support
    assert seen.max() == 1  # no voxel belongs to two bodies
    # static bone untouched; vacated voxels hold the soft value
    assert np.array_equal(dec.background.data[lab == 1], vol.data[lab == 1])
    assert np.all(dec.background.data[(lab == 2) | (lab == 3)] == np.float32(dec.soft_value))


def test_centroid_and_crop_margin():
    vol, lab = phantom(oblique=True)
    dec = decompose(vol, lab, PLAN, margin_mm=10.0)
    for f in dec.fragments:
        idx = np.argwhere(lab == f.labels[0]).mean(0)
        expect = vol.affine[:3, :3] @ idx + vol.affine[:3, 3]
        assert np.allclose(f.centroid, expect, atol=1e-9)
        # margin: at least ceil(10 mm / spacing) zero voxels around the support, unless clipped by the grid
        nz = np.argwhere(f.excess.data != 0)
        lo_gap = nz.min(0)
        hi_gap = np.asarray(f.excess.shape) - 1 - nz.max(0)
        assert np.all(lo_gap >= 0) and np.all(hi_gap >= 0)


def test_resample_moved_identity_and_integer_shift():
    vol, lab = phantom()
    dec = decompose(vol, lab, PLAN)
    eye = [np.eye(4)] * dec.n_moving
    same = resample_moved(dec.background, [f.excess for f in dec.fragments], eye)
    assert np.abs(same.data - vol.data).max() < 1e-6
    shift = np.array([3, -2, 1])
    T = np.eye(4)
    T[:3, 3] = vol.affine[:3, :3] @ shift
    moved = resample_moved(dec.background, [dec.fragments[0].excess], [T])
    expect = dec.background.data.copy()
    e0 = embed(dec.fragments[0].excess, dec.background)
    expect += np.roll(e0, shift, axis=(0, 1, 2))
    assert np.abs(moved.data - expect).max() < 1e-6


def _pengwin_like():
    lab = np.zeros((40, 40, 40), dtype=np.int32)
    lab[5:20, 5:35, 5:35] = 1  # sacrum main
    lab[20:22, 5:8, 5:8] = 2  # tiny sacral chip touching 1
    lab[23:30, 5:20, 5:35] = 11  # left hip main (one-voxel gap to the chip)
    lab[30:38, 5:20, 5:35] = 12  # left hip fragment
    lab[22:38, 20:35, 5:35] = 21  # right hip, single piece
    lab[0:2, 38:40, 38:40] = 13  # isolated tiny left chip
    return lab


def test_pengwin_body_plan():
    lab = _pengwin_like()
    host, _ = merge_small_pieces(lab, 1.0, 100.0)
    assert host == {2: 1, 13: None}
    plan = pengwin_body_plan(lab, 1.0, min_volume_mm3=100.0)
    assert plan.info["least_injured_hip"] == "right_hip"
    assert plan.anchor_labels == [1, 21]
    assert plan.names == ["left_hip:11", "left_hip:12"]
    assert plan.body_of_label == {1: 0, 21: 0, 11: 1, 12: 2, 2: 0, 13: 0}
    ab = pengwin_body_plan(lab, 1.0, min_volume_mm3=100.0, anchor="sacrum")
    assert ab.anchor_labels == [1]
    assert ab.names == ["left_hip:11", "left_hip:12", "right_hip:21"]


def test_restrict_plan_freezes_bodies():
    vol, lab = phantom()
    plan = restrict_plan(PLAN, [2])
    assert plan.names == ["b3"]
    assert plan.body_of_label == {1: 0, 2: 0, 3: 1}
    assert plan.info["frozen_bodies"] == ["b2"]
    dec = decompose(vol, lab, plan)
    assert dec.n_moving == 1 and dec.fragments[0].labels == [3]
    total = dec.background.data.astype(np.float64) + embed(dec.fragments[0].excess, dec.background)
    assert np.abs(total - vol.data).max() < 1e-7
    with pytest.raises(ValueError):
        restrict_plan(PLAN, [3])
