"""Ground-truth fragment displacements (brief Section 4.3).

Per moving body: rotation angle ~ U[rot_deg] about a uniformly random axis through the body's
centroid (the pivot), translation magnitude ~ U[trans_mm] in a uniformly random direction.
Returned as xi = (omega [rad], t [mm]) for `x1nbv.reg.pose.fragment_poses`. The ranges are
placeholders (DECISIONS.md TODO: justify from the fracture-displacement literature).
Synthetic fracture cutting of intact CTs (also 4.2) will live here as well (M7).
"""

from __future__ import annotations

import numpy as np


def random_unit(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def sample_displacements(
    rng: np.random.Generator,
    n_bodies: int,
    rot_deg: tuple[float, float] = (0.0, 10.0),
    trans_mm: tuple[float, float] = (0.0, 15.0),
) -> np.ndarray:
    """(K, 6) displacement parameters xi_k = (omega_k, t_k)."""
    ang = np.deg2rad(rng.uniform(*rot_deg, size=n_bodies))
    mag = rng.uniform(*trans_mm, size=n_bodies)
    omega = random_unit(rng, n_bodies) * ang[:, None]
    t = random_unit(rng, n_bodies) * mag[:, None]
    return np.concatenate([omega, t], 1)
