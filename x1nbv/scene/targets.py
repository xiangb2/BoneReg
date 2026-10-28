"""TRE targets per body (brief Section 4.5): decimated surface points of the body mask."""

from __future__ import annotations

import numpy as np

from .volume import Volume


def farthest_point_sample(pts: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Indices of n points spread over `pts` (M, 3) by greedy farthest-point sampling."""
    M = len(pts)
    if M <= n:
        return np.arange(M)
    rng = np.random.default_rng(seed)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(M)
    d = np.linalg.norm(pts - pts[idx[0]], axis=1)
    for i in range(1, n):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(pts - pts[idx[i]], axis=1))
    return idx


def surface_points(mask: Volume, n: int = 300, seed: int = 0) -> np.ndarray:
    """(n, 3) world points on the marching-cubes surface (level 0.5) of a binary mask."""
    from skimage.measure import marching_cubes

    m = np.pad((mask.data > 0).astype(np.float32), 1)
    verts, _, _, _ = marching_cubes(m, level=0.5)
    verts = verts - 1.0  # undo the pad: voxel index coordinates of the mask grid
    A = mask.affine
    world = verts @ A[:3, :3].T + A[:3, 3]
    return world[farthest_point_sample(world, n, seed)]
