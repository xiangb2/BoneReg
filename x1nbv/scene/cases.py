"""Attenuation volumes and label maps for each dataset, ready for `fragments.decompose`.

mu = nanodrr's piecewise-linear HU -> mu map (mu_water 0.0192, mu_bone 0.0573 at 1000 HU; 1/mm), the
same conversion nanodrr applies when it renders a HU volume, so `render_volume(mu)` equals
nanodrr's own CT render.
"""

from __future__ import annotations

import numpy as np
import torch
from nanodrr.data.preprocess import hu_to_mu

from ..io import deepfluoro_xvr, pengwin
from .volume import Volume


def hu_volume_to_mu(hu: torch.Tensor) -> np.ndarray:
    return hu_to_mu(hu.to(torch.float32)).numpy()


def pengwin_case(case_id: int) -> tuple[Volume, np.ndarray]:
    case = pengwin.load_case(case_id)
    img, lab = case.image(), case.labels()
    if not np.allclose(img.affine, lab.affine, atol=1e-4) or img.shape != lab.shape:
        raise ValueError(f"PENGWIN case {case_id}: image and label grids differ")
    mu = Volume(hu_volume_to_mu(img.data[0]), np.asarray(img.affine, dtype=np.float64))
    return mu, lab.data[0].numpy().astype(np.int16)


def deepfluoro_case(subject_id: int) -> tuple[Volume, np.ndarray]:
    """DeepFluoro CT with the corrected (+0.5 voxel) affine, see CLAUDE.md."""
    subj = deepfluoro_xvr.load_subject(subject_id)
    img, lab = subj.ct_image(), subj.label_image()
    mu = Volume(hu_volume_to_mu(img.data[0]), np.asarray(img.affine, dtype=np.float64))
    return mu, lab.data[0].numpy().astype(np.int16)


def bone_centroid(volume: Volume, labels: np.ndarray, which: tuple[int, ...] | None = None) -> np.ndarray:
    mask = labels > 0 if which is None else np.isin(labels, which)
    idx = np.argwhere(mask).mean(0)
    return volume.affine[:3, :3] @ idx + volume.affine[:3, 3]
