"""Candidate C-arm views (brief 4.3) and the fixed clinical protocol (brief 5.8).

Candidates: orbital (LAO > 0 / RAO < 0, about the patient's long axis) and angular (cranial > 0 /
caudal < 0, about the left-right axis) from -45 to +45 deg in 5 deg steps (19 x 19 = 361), all about
the scene's isocenter (x1nbv.scene.synth: centre of the moving bodies' bounding box), SID from the
DeepFluoro geometry. The detector's field of view is part of each candidate: a body partly off the
detector simply contributes less information.

Fixed clinical protocol (pelvic ring and acetabulum): AP, inlet (25 deg), outlet (40 deg), then the
Judet obliques (45 deg LAO and RAO; which one is "iliac" or "obturator" depends on the side). Five
views; the brief's budget is six shots, so the protocol has no sixth view.
"""

from __future__ import annotations

import numpy as np

from ..scene.carm import CLINICAL_VIEWS, beam_direction, carm_rt_inv

FIXED_PROTOCOL = [("AP", CLINICAL_VIEWS["AP"]), ("inlet", CLINICAL_VIEWS["inlet"]), ("outlet", CLINICAL_VIEWS["outlet"]),
                  ("oblique_LAO45", (45.0, 0.0)), ("oblique_RAO45", (-45.0, 0.0))]


def grid_angles(half: float = 45.0, step: float = 5.0) -> list[tuple[float, float]]:
    """(orbital, angular) pairs on the grid, orbital-major."""
    ax = np.arange(-half, half + 1e-9, step)
    return [(float(o), float(a)) for o in ax for a in ax]


def view_angle_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    """Angle between the two beams (deg)."""
    c = float(np.clip(beam_direction(*v1) @ beam_direction(*v2), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def min_angle_to(v: tuple[float, float], acquired: list[tuple[float, float]]) -> float:
    return min(view_angle_deg(v, a) for a in acquired) if acquired else 180.0


def candidate_rt_inv(angles: list[tuple[float, float]], isocenter: np.ndarray, sid: float) -> np.ndarray:
    """(N, 4, 4) camera-to-world for each (orbital, angular)."""
    return np.stack([carm_rt_inv(o, a, isocenter, sid) for o, a in angles])
