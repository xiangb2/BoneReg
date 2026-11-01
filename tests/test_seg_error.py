import numpy as np

from x1nbv.scene.fragments import BodyPlan
from x1nbv.scene.seg_error import perturb_segmentation, smooth_field


def _two_spheres():
    z, y, x = np.mgrid[:40, :40, :60]
    lab = np.zeros((40, 40, 60), dtype=np.int16)
    lab[(z - 20) ** 2 + (y - 20) ** 2 + (x - 18) ** 2 <= 10**2] = 1
    lab[(z - 20) ** 2 + (y - 20) ** 2 + (x - 40) ** 2 <= 10**2] = 2
    lab[(lab == 0) & (x > 55)] = 3  # static bone
    plan = BodyPlan(body_of_label={1: 1, 2: 2, 3: 0}, names=["A", "B"], anchor_labels=[3])
    return lab, plan


def test_zero_sigma_is_identity():
    lab, plan = _two_spheres()
    out, stats = perturb_segmentation(lab, plan, np.ones(3), 0.0, 5.0, np.random.default_rng(0))
    assert np.array_equal(out, lab) and stats == {}


def test_bodies_never_overlap_and_dice_falls_with_sigma():
    lab, plan = _two_spheres()
    dice = []
    for s in (0.5, 1.0, 2.0):
        out, stats = perturb_segmentation(lab, plan, np.ones(3), s, 4.0, np.random.default_rng(1))
        # every voxel belongs to at most one body by construction (one label per voxel); a body's new voxels
        # never come from the other moving body
        assert not np.any((lab == 2) & (out == 1)) and not np.any((lab == 1) & (out == 2))
        assert set(np.unique(out)) <= {0, 1, 2, 3}
        dice.append(stats["A"]["dice"])
        assert 0.5 < stats["A"]["volume_ratio"] < 1.5
    assert dice[0] > dice[1] > dice[2]


def test_smooth_field_unit_variance():
    f = smooth_field((30, 30, 30), np.ones(3), 3.0, np.random.default_rng(0))
    assert abs(f.mean()) < 1e-5 and abs(f.std() - 1.0) < 1e-4
