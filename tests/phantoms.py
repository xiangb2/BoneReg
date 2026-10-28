"""Small synthetic CT-like phantoms for renderer and decomposition tests (no patient data)."""

from __future__ import annotations

import numpy as np

from x1nbv.geometry import Intrinsics
from x1nbv.scene.volume import Volume

MU_SOFT = 0.02


def _rotation(axis: np.ndarray, deg: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def phantom(oblique: bool = False, seed: int = 0, shape=(60, 52, 44), spacing=(1.0, 1.2, 0.9), blur: float = 0.0):
    """Soft-tissue ellipsoid with three bones: label 1 static slab, labels 2 and 3 moving.

    Returns (Volume mu, labels int32 array). Bones 2 and 3 are separated by a one-voxel gap so ring
    voxels between them are contested. With `oblique` the voxel axes are rotated in world. `blur`
    (voxels) applies a Gaussian point-spread function to mu, as a CT scanner does (labels unchanged).
    """
    rng = np.random.default_rng(seed)
    R = _rotation(np.array([0.3, -0.5, 0.8]), 25.0) if oblique else np.eye(3)
    A = np.eye(4)
    A[:3, :3] = R @ np.diag(spacing)
    A[:3, 3] = np.array([-30.0, -25.0, 100.0])
    idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).astype(np.float64)
    center_idx = (np.asarray(shape) - 1) / 2
    # Local metric coordinates (mm) along the voxel axes, centred on the array centre
    p = (idx - center_idx) * np.asarray(spacing)

    mu = np.zeros(shape, dtype=np.float32)
    labels = np.zeros(shape, dtype=np.int32)
    body = ((p / np.array([27.0, 28.0, 18.0])) ** 2).sum(-1) <= 1.0
    mu[body] = MU_SOFT + rng.normal(0.0, 5e-4, size=int(body.sum())).astype(np.float32)

    slab = (np.abs(p[..., 0] + 14.0) <= 3.0) & (np.abs(p[..., 1]) <= 14.0) & (np.abs(p[..., 2]) <= 8.0)
    labels[slab] = 1
    mu[slab] = 0.05

    e2 = ((p - np.array([5.0, 4.0, 0.0])) / np.array([7.0, 9.0, 6.0])) ** 2
    b2 = e2.sum(-1) <= 1.0
    labels[b2] = 2
    mu[b2] = np.where(e2.sum(-1)[b2] > 0.6, 0.08, 0.045)

    c3 = np.array([5.0, 4.0 - 9.0 - 1.2 - 4.5, 0.0])  # about one voxel (1.2 mm) gap below body 2 along j
    b3 = (((p - c3) / 4.5) ** 2).sum(-1) <= 1.0
    labels[b3] = 3
    mu[b3] = 0.07
    if blur > 0:
        from scipy.ndimage import gaussian_filter

        mu = gaussian_filter(mu, blur).astype(np.float32)
    return Volume(mu, A), labels


def small_detector(size: int = 64, extent_mm: float = 128.0) -> Intrinsics:
    d = extent_mm / size
    return Intrinsics(sdd=1020.0, delx=d, dely=d, x0=0.0, y0=0.0, height=size, width=size)
