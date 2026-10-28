"""Synthetic C-arm poses in a RAS+ patient world (brief Section 4.3).

Reference view (orbital = angular = 0): source posterior (under the table), beam toward anterior,
as in DeepFluoro. Camera axes in world at the reference view:
    z_cam (beam, source -> detector) = +A, y_cam (image rows, downward) = -S, x_cam = y x z = +R.
So row 0 is superior and columns increase toward the patient's right (the view from the source).
Angles in degrees at this boundary:
- orbital > 0 = LAO: detector rotates toward the patient's left about the long (S) axis;
- angular > 0 = cranial: detector tilts toward the head, about the patient's left-right axis.
R_cam_to_world = R_S(orbital) R_R(angular) R_0; the source sits at isocenter - sid * beam.
"""

from __future__ import annotations

import numpy as np

R0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # columns: x_cam, y_cam, z_cam in RAS


def _rot(axis: int, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def carm_rt_inv(orbital_deg: float, angular_deg: float, isocenter: np.ndarray, sid: float) -> np.ndarray:
    """Camera-to-world (4, 4) float64 for a C-arm at the given angles."""
    R = _rot(2, orbital_deg) @ _rot(0, angular_deg) @ R0
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(isocenter, dtype=np.float64) - sid * R[:, 2]
    return T
