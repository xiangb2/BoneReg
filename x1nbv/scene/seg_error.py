"""Model-side segmentation error (sensitivity study S5; DECISIONS 2026-11-01).

The registration model is built from a perturbed segmentation while the measured images come from the true
one, so the model is wrong in the same way in every view (a persistent, anatomy-tied mismatch, unlike the
independent per-view noise of x1nbv.render.realistic_noise).

Every moving body's region R_k is grown or shrunk by a smooth random boundary displacement delta_k(x): a
Gaussian random field with standard deviation `sigma_mm` and correlation length `corr_mm` (Gaussian kernel of
that standard deviation, field rescaled to unit variance on the body's crop). With s_k(x) the signed distance
to the boundary of R_k (negative inside, mm), the perturbed region is {x : s_k(x) < delta_k(x)}:
  - a voxel of R_k at depth d_in leaves it where delta < -d_in (the field shrinks the body by more than the
    voxel's depth); leaving voxels become unlabelled (label 0), so they stay static in the model with their
    own attenuation;
  - an outside voxel at distance d_out joins body k where delta > d_out, unless it belongs to another moving
    body (growth into soft tissue or static bone, e.g. the anchor).
Voxel distances are between voxel centres (scipy's exact Euclidean distance transform with the CT spacing).
Bodies are processed in order on the labels as perturbed so far, so two bodies never claim one voxel.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .fragments import BodyPlan


def _crop(mask: np.ndarray, pad: np.ndarray) -> tuple[slice, ...]:
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def smooth_field(shape: tuple[int, ...], spacing: np.ndarray, corr_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-variance Gaussian random field with a Gaussian correlation kernel of `corr_mm`."""
    f = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma=corr_mm / np.asarray(spacing), mode="reflect")
    f -= f.mean()
    sd = f.std()
    return f / sd if sd > 0 else f


def perturb_segmentation(labels: np.ndarray, plan: BodyPlan, spacing: np.ndarray, sigma_mm: float, corr_mm: float,
                         rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Labels with every moving body's boundary displaced by a smooth random field; returns the new labels
    and per-body statistics (Dice with the true region, voxels gained and lost, volume change)."""
    spacing = np.asarray(spacing, dtype=np.float64)
    out = labels.copy()
    if sigma_mm <= 0:
        return out, {}
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int16)
    for lab, b in plan.body_of_label.items():
        if lab <= labels.max():
            lut[lab] = b
    stats = {}
    reach = sigma_mm * 4.0 + 1.0  # the field rarely exceeds 4 SD
    pad = np.ceil(reach / spacing).astype(int) + 2
    for k in range(1, plan.n_moving + 1):
        body = lut[out] == k
        if not body.any():
            continue
        sl = _crop(body, pad)
        b = body[sl]
        d_in = ndimage.distance_transform_edt(b, sampling=spacing)
        d_out = ndimage.distance_transform_edt(~b, sampling=spacing)
        s = np.where(b, -d_in, d_out)
        delta = sigma_mm * smooth_field(b.shape, spacing, corr_mm, rng)
        new = s < delta
        other_moving = (lut[out[sl]] > 0) & (lut[out[sl]] != k)
        new &= ~other_moving
        gained, lost = new & ~b, b & ~new
        host = next(lab for lab, bb in sorted(plan.body_of_label.items()) if bb == k)  # any label of body k
        sub = out[sl]
        sub[gained] = host
        sub[lost] = 0
        out[sl] = sub
        inter = float((new & b).sum())
        stats[plan.names[k - 1]] = {"dice": 2 * inter / float(new.sum() + b.sum()), "gained_voxels": int(gained.sum()),
                                    "lost_voxels": int(lost.sum()), "volume_ratio": float(new.sum() / b.sum())}
    return out, stats
