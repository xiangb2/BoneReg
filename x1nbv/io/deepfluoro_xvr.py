"""DeepFluoro as distributed in HuggingFace `eigenvivek/xvr-data` (folder `deepfluoro/`).

Frames (verified in tests/test_deepfluoro_xvr.py against diffdrr's own projection):
- World: RAS+ mm of `volume.nii.gz` as loaded by torchio (NOT recentred).
- xvr-data stores each view's pose as a diffdrr camera matrix E for a volume recentred at its
  torchio centre c, rendered with orientation="PA" and reverse_x_axis=True. A diffdrr detector
  point p maps to centred world as E @ R_PA @ p, where R_PA has det = -1 (a mirror).
- diffdrr's renderer integrates along the whole line through source and pixel, so its camera is
  only defined up to a point reflection about the source (projections are identical). For xvr-data
  poses the diffdrr camera's +z points AWAY from the volume. The physically correct, proper
  nanodrr camera-to-world matrix (source posterior, beam towards +y/anterior, det = +1) is
      rt_inv = T(c) @ E @ R_PA @ diag(1, 1, -1)
  nanodrr renders at this pose match diffdrr 0.6.1 renders (NCC 0.985).
- The DICOM pixel arrays (and xvr-data's 2D segmentations, which agree with them) are the
  VERTICAL MIRROR of these renders: NCC(real, DRR) is 0.82-0.94 after flipping rows and much
  lower otherwise, on every subject tested. (Likely xvr-data was made with an older diffdrr whose
  detector rows ran the other way.) We keep cameras proper and flip the real image, the 2D masks
  and any 2D landmarks vertically at load time; the principal point becomes y0' = Y0_SIGN * y0
  (sign measured from mask centroids at full resolution, see experiments/m1_deepfluoro_geometry.py).
- `fiducials.pt` is in the centred world frame; we add c to put it in RAS world.
- Half-voxel origin correction: with the NIfTI affine A as stored, GT-pose renders of the CT and of
  its labels are offset ~4-6 px (full res) from the real images and the 2D segmentations, for every
  subject, and diffdrr shows the same offset. A least-squares 3D shift fitted per subject to
  mask-centroid offsets is about +0.5 voxel along each well-determined axis on all 6 subjects
  (experiments/m1_deepfluoro_geometry.py logs the check). We therefore place the CT at
  A' = A @ T_vox(+0.5, +0.5, +0.5), i.e. A stores voxel CORNERS. Poses, the centre c used to
  convert poses, and fiducials are left unchanged (they share the pose frame).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pydicom import dcmread
from torchio import LabelMap, ScalarImage

from ..geometry import Intrinsics, translation

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "xvr-data" / "deepfluoro"

# Views that xvr flags as questionable ground truth (excluded from evaluation).
QUESTIONABLE = {1: {3, 50}, 4: {2, 4}}

# Labels in mask.nii.gz (bit i of segmentations_multichannel is label i + 1).
LABELS = {
    1: "left_hemipelvis",
    2: "right_hemipelvis",
    3: "vertebrae",
    4: "upper_sacrum",
    5: "left_femur",
    6: "right_femur",
    7: "lower_sacrum",
}
PELVIS_LABELS = (1, 2, 3, 4, 7)

# diffdrr's "PA" reorientation (diffdrr.data.read); det = -1.
_R_PA = torch.tensor([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=torch.float64)
# diffdrr camera axes -> nanodrr camera axes (diag(-1,-1,1)), composed with the point reflection
# diag(-1,-1,-1) that makes the camera face the volume: diag(1, 1, -1).
_CAM_FIX = torch.diag(torch.tensor([1.0, 1.0, -1.0, 1.0], dtype=torch.float64))

CROP = 100  # total pixels removed per axis (50 per side), as in xvr read_xray(crop=100)
# Sign applied to the stored y0 after the vertical flip (a 0.097 mm = half-pixel question).
Y0_SIGN = -1.0
# Voxel-index offset added before applying the stored NIfTI affine (see module docstring).
VOXEL_SHIFT = (0.5, 0.5, 0.5)


def corrected_affine(affine: np.ndarray, shift: tuple[float, float, float] = VOXEL_SHIFT) -> np.ndarray:
    """A' = A @ T_vox(shift): world position of voxel ijk is A @ (ijk + shift)."""
    T = np.eye(4)
    T[:3, 3] = shift
    return np.asarray(affine, dtype=np.float64) @ T


def xvr_pose_to_rt_inv(pose: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Convert an xvr-data diffdrr pose (1, 4, 4) or (4, 4) to a proper nanodrr camera-to-world (4, 4)."""
    E = pose.reshape(4, 4).to(torch.float64)
    T = translation(center.to(torch.float64))
    return T @ E @ _R_PA @ _CAM_FIX


def xvr_intrinsics_to_ours(intr: dict, crop: int = CROP, y0_sign: float | None = None) -> Intrinsics:
    """Intrinsics for the cropped, vertically flipped image."""
    y0_sign = Y0_SIGN if y0_sign is None else y0_sign
    H = int(intr["height"])
    W = int(intr["width"])
    if (H, W) != (1536 - crop, 1536 - crop):
        raise ValueError(f"unexpected detector size {(H, W)} for crop {crop}")
    return Intrinsics(
        sdd=float(intr["sdd"]),
        delx=float(intr["delx"]),
        dely=float(intr["dely"]),
        x0=float(intr["x0"]),
        y0=y0_sign * float(intr["y0"]),
        height=H,
        width=W,
    )


def preprocess_xray(raw: torch.Tensor, mode: str = "neglog", crop: int = CROP) -> torch.Tensor:
    """Crop collimation and log-linearise a raw DeepFluoro image (1, 1, 1536, 1536) -> (1, 1, H, W).

    mode="xvr": exactly xvr's read_xray(crop, linearize=True): min-max to [0, 1], then
        log(max + 1) - log(x + 1).
    mode="neglog": p = log(I0) - log(I) with I0 the 99.9th percentile of the cropped image
        (an estimate of unattenuated intensity) and I clamped to >= 1.
    """
    H, W = raw.shape[-2:]
    h0, w0 = crop // 2, crop // 2
    img = raw[..., h0 : H - (crop - h0), w0 : W - (crop - w0)].to(torch.float32)
    if mode == "xvr":
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        img = img + 1
        return img.max().log() - img.log()
    if mode == "neglog":
        I0 = torch.quantile(img.flatten()[:: max(1, img.numel() // 1_000_000)], 0.999)
        return (I0.log() - img.clamp(min=1.0).log()).clamp(min=0.0)
    raise ValueError(mode)


def resize(img: torch.Tensor, height: int, width: int | None = None) -> torch.Tensor:
    """Resize (B, C, H, W) keeping the detector extent fixed (matches Intrinsics.resized)."""
    width = height if width is None else width
    if img.shape[-2:] == (height, width):
        return img
    return F.interpolate(img, size=(height, width), mode="bilinear", antialias=True, align_corners=False)


@dataclass
class DeepFluoroView:
    subject_id: int
    view_id: int
    image: torch.Tensor  # (1, 1, H, W) log-linearised, cropped, rows flipped vs DICOM
    rt_inv: torch.Tensor  # (4, 4) float64 camera-to-world, RAS mm, det +1
    intrinsics: Intrinsics
    masks2d: torch.Tensor | None  # (7, H, W) bool, channel i = label i + 1; cropped, rows flipped
    questionable: bool


@dataclass
class DeepFluoroSubject:
    subject_id: int
    root: Path
    volume_path: Path
    mask_path: Path
    center: torch.Tensor  # (3,) torchio centre of the volume, RAS mm
    fiducials: torch.Tensor  # (14, 3) RAS mm
    view_ids: list[int] = field(default_factory=list)

    def view(self, view_id: int, mode: str = "neglog", load_masks: bool = True) -> DeepFluoroView:
        return load_view(self, view_id, mode=mode, load_masks=load_masks)

    def ct_image(self, voxel_shift=VOXEL_SHIFT) -> ScalarImage:
        """CT (HU) as a torchio image with the corrected affine (world = RAS mm, pose frame)."""
        img = ScalarImage(self.volume_path)
        return ScalarImage(tensor=img.data, affine=corrected_affine(img.affine, voxel_shift))

    def label_image(self, voxel_shift=VOXEL_SHIFT) -> LabelMap:
        lab = LabelMap(self.mask_path)
        return LabelMap(tensor=lab.data, affine=corrected_affine(lab.affine, voxel_shift))


def load_subject(subject_id: int, root: Path | str = DEFAULT_ROOT) -> DeepFluoroSubject:
    sdir = Path(root) / f"subject{subject_id:02d}"
    volume_path = sdir / "volume.nii.gz"
    mask_path = sdir / "mask.nii.gz"
    vol = ScalarImage(volume_path)
    center = torch.tensor(vol.get_center(), dtype=torch.float64)
    fid = torch.load(sdir / "fiducials.pt", weights_only=True).reshape(-1, 3).to(torch.float64)
    view_ids = sorted(int(p.stem) for p in (sdir / "xrays").glob("*.dcm"))
    return DeepFluoroSubject(subject_id, sdir, volume_path, mask_path, center, fid + center, view_ids)


def load_view(subject: DeepFluoroSubject, view_id: int, mode: str = "neglog", load_masks: bool = True) -> DeepFluoroView:
    xdir = subject.root / "xrays"
    meta = torch.load(xdir / f"{view_id:03d}.pt", weights_only=True)
    ds = dcmread(xdir / f"{view_id:03d}.dcm")
    if getattr(ds, "PatientOrientation", None) is not None:
        raise NotImplementedError("DICOM with PatientOrientation: xvr would flip; not expected for DeepFluoro")
    raw = torch.from_numpy(ds.pixel_array.astype(np.int32)).to(torch.float32)[None, None]
    image = preprocess_xray(raw, mode=mode).flip(-2)

    masks2d = None
    if load_masks:
        packed = torch.load(subject.root / "segmentations_multichannel" / f"{view_id:03d}.pt", weights_only=True)
        bits = (packed[None].to(torch.int32) >> torch.arange(7)[:, None, None]) & 1
        h0 = CROP // 2
        masks2d = bits[:, h0 : 1536 - (CROP - h0), h0 : 1536 - (CROP - h0)].bool().flip(-2)

    return DeepFluoroView(
        subject_id=subject.subject_id,
        view_id=view_id,
        image=image,
        rt_inv=xvr_pose_to_rt_inv(meta["pose"], subject.center),
        intrinsics=xvr_intrinsics_to_ours(meta["intrinsics"]),
        masks2d=masks2d,
        questionable=view_id in QUESTIONABLE.get(subject.subject_id, set()),
    )


def ct_subject(subject: DeepFluoroSubject, with_labels: bool = False, voxel_shift=VOXEL_SHIFT):
    """CT as a nanodrr Subject (HU -> mu, corrected affine), optionally with the label map."""
    from nanodrr.data import Subject

    vol = subject.ct_image(voxel_shift)
    lab = subject.label_image(voxel_shift) if with_labels else None
    return Subject.from_images(vol, lab, max_label=max(LABELS) if with_labels else None)


def silhouette_subject(subject: DeepFluoroSubject, voxel_shift=VOXEL_SHIFT):
    """Binary bone volume with labels: rendering gives per-label path length (mm) per pixel."""
    from nanodrr.data import Subject

    lab = subject.label_image(voxel_shift)
    binary = ScalarImage(tensor=(lab.data > 0).float(), affine=lab.affine)
    return Subject.from_images(binary, lab, max_label=max(LABELS), convert_to_mu=False)
