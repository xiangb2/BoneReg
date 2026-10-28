"""Original DeepFluoro HDF5 (`ipcai_2020_full_res_data.h5`, Grupp et al. 2020): 2D landmarks, femur poses.

We use the xvr-data volumes and pelvis poses (x1nbv.io.deepfluoro_xvr) as the primary source and take
from the HDF5 only what xvr-data lacks: 2D ground-truth landmarks, left/right femur poses and their
good-field-of-view flags.

Frames:
- HDF5 3D quantities are in the CT's ITK/LPS frame: voxel ijk -> L @ ijk with L built from
  vol/origin, vol/spacing, vol/dir-mat (voxel centres at integer indices).
- Our world (x1nbv.io.deepfluoro_xvr) maps voxel ijk -> A @ ijk with the xvr-data NIfTI affine A
  as stored. Hence LPS -> our world is M = A @ inv(L) (verified: HDF5 landmarks map exactly onto
  xvr-data fiducials).
- Poses `cam-to-*-vol` map Grupp's camera frame to the LPS frame. A rigid displacement of body b
  relative to the pelvis, expressed in our world, is D_b = M @ P @ inv(F_b) @ inv(M), where
  P = cam-to-pelvis-vol and F_b = cam-to-<b>-vol. Rendering body b with camera inv(D_b) @ rt_inv
  (equivalently moving its volume by D_b) reproduces view v.
- 2D landmarks are (col, row) in the raw 1536 px HDF5 image with pixel centres at integers. The
  xvr-data DICOM equals the HDF5 image rotated by 180 degrees when `rot-180-for-up` is 1. We map
  to our image frame: rotate if flagged, +0.5 (centre convention), crop 50 px, flip rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from .deepfluoro_xvr import CROP, FIDUCIAL_NAMES, DeepFluoroSubject

DEFAULT_H5 = Path(__file__).resolve().parents[2] / "data" / "deepfluoro_h5" / "ipcai_2020_full_res_data.h5"
# xvr-data subject id -> HDF5 specimen (matched by volume shape, origin and view count; see tests)
SPECIMEN = {1: "17-1882", 2: "18-1109", 3: "18-0725", 4: "18-2799", 5: "18-2800", 6: "17-1905"}
RAW_PX = 1536


@dataclass
class H5View:
    subject_id: int
    view_id: int
    landmarks2d: torch.Tensor  # (14, 2) float64 (u, v) in our image frame, order FIDUCIAL_NAMES
    cam_to_pelvis: torch.Tensor  # (4, 4) float64, Grupp camera -> LPS
    cam_to_femur: dict[str, torch.Tensor]  # "left"/"right" -> (4, 4)
    femur_good_fov: dict[str, bool]
    rot180: bool


def open_h5(path: Path | str = DEFAULT_H5) -> h5py.File:
    return h5py.File(path, "r")


def lps_affine(h5: h5py.File, subject_id: int) -> np.ndarray:
    g = h5[SPECIMEN[subject_id]]["vol"]
    L = np.eye(4)
    L[:3, :3] = g["dir-mat"][()] @ np.diag(g["spacing"][()].ravel())
    L[:3, 3] = g["origin"][()].ravel()
    return L


def lps_to_world(h5: h5py.File, subject: DeepFluoroSubject) -> torch.Tensor:
    """M = A @ inv(L): HDF5 LPS mm -> our world mm (A = xvr-data NIfTI affine as stored)."""
    import nibabel as nib

    A = nib.load(str(subject.volume_path)).affine
    return torch.from_numpy(A @ np.linalg.inv(lps_affine(h5, subject.subject_id)))


def h5_landmarks_to_ours(xy: np.ndarray, rot180: bool, crop: int = CROP) -> np.ndarray:
    """(N, 2) raw HDF5 (col, row), integer-centred -> (N, 2) continuous (u, v) in our image frame."""
    xy = np.asarray(xy, dtype=np.float64)
    if rot180:
        xy = (RAW_PX - 1) - xy
    h = RAW_PX - crop
    u = xy[:, 0] + 0.5 - crop // 2
    v = xy[:, 1] + 0.5 - crop // 2
    return np.stack([u, h - v], axis=1)


def load_h5_view(h5: h5py.File, subject_id: int, view_id: int) -> H5View:
    P = h5[SPECIMEN[subject_id]]["projections"][f"{view_id:03d}"]
    rot180 = bool(int(P["rot-180-for-up"][()]))
    xy = np.stack([P["gt-landmarks"][n][()].ravel() for n in FIDUCIAL_NAMES])
    poses = P["gt-poses"]
    return H5View(
        subject_id=subject_id,
        view_id=view_id,
        landmarks2d=torch.from_numpy(h5_landmarks_to_ours(xy, rot180)),
        cam_to_pelvis=torch.from_numpy(poses["cam-to-pelvis-vol"][()].astype(np.float64)),
        cam_to_femur={
            "left": torch.from_numpy(poses["cam-to-left-femur-vol"][()].astype(np.float64)),
            "right": torch.from_numpy(poses["cam-to-right-femur-vol"][()].astype(np.float64)),
        },
        femur_good_fov={
            "left": bool(int(poses["left-femur-good-fov"][()])),
            "right": bool(int(poses["right-femur-good-fov"][()])),
        },
        rot180=rot180,
    )


def body_displacement(view: H5View, M: torch.Tensor, side: str) -> torch.Tensor:
    """Rigid displacement (4, 4) of the femur relative to the pelvis in our world frame."""
    P = view.cam_to_pelvis
    F_b = view.cam_to_femur[side]
    return M @ P @ torch.linalg.inv(F_b) @ torch.linalg.inv(M)
