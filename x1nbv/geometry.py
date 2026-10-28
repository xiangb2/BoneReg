"""Camera geometry shared by every module.

Conventions (see CLAUDE.md):
- World frame: RAS+ millimetres, as given by the CT affine loaded with torchio.
- Camera frame (nanodrr): X-ray source at the origin, detector plane at z = +sdd.
  `rt_inv` is the 4x4 camera-to-world matrix; we keep it a proper rigid transform (det = +1).
- Pixels: image tensor index [row, col]; continuous pixel coordinates (u, v) put the centre of
  pixel [r, c] at (u, v) = (c + 0.5, r + 0.5). This matches nanodrr's ray targets.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from nanodrr.drr import DRR


@dataclass(frozen=True)
class Intrinsics:
    """Cone-beam C-arm intrinsics in nanodrr's convention.

    The principal point offset (x0, y0) is in mm from the detector centre:
    cx = x0 / delx + width / 2, cy = y0 / dely + height / 2 (pixels).
    """

    sdd: float
    delx: float
    dely: float
    x0: float
    y0: float
    height: int
    width: int

    @property
    def fx(self) -> float:
        return self.sdd / self.delx

    @property
    def fy(self) -> float:
        return self.sdd / self.dely

    @property
    def cx(self) -> float:
        return self.x0 / self.delx + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.y0 / self.dely + self.height / 2.0

    def resized(self, height: int, width: int | None = None) -> "Intrinsics":
        """Same physical detector sampled with a different number of pixels.

        Consistent with resizing the image by `F.interpolate(..., align_corners=False)` or
        area averaging, which keep the detector extent fixed.
        """
        width = height if width is None else width
        return replace(
            self,
            delx=self.delx * self.width / width,
            dely=self.dely * self.height / height,
            height=height,
            width=width,
        )

    def K(self, dtype=torch.float64, device=None) -> torch.Tensor:
        return torch.tensor(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=dtype, device=device
        )

    def drr(self, device=None, dtype=torch.float32) -> DRR:
        return DRR.from_carm_intrinsics(
            self.sdd, self.delx, self.dely, self.x0, self.y0, self.height, self.width, dtype=dtype, device=device
        )


def invert_rigid(T: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of (..., 4, 4) rigid transforms."""
    R = T[..., :3, :3]
    t = T[..., :3, 3:]
    out = torch.zeros_like(T)
    out[..., :3, :3] = R.transpose(-1, -2)
    out[..., :3, 3:] = -R.transpose(-1, -2) @ t
    out[..., 3, 3] = 1.0
    return out


def apply(T: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Apply a 4x4 transform (or batch (B, 4, 4)) to points (..., N, 3)."""
    return pts @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]


def project(pts_world: torch.Tensor, rt_inv: torch.Tensor, intr: Intrinsics) -> tuple[torch.Tensor, torch.Tensor]:
    """Project world points to continuous pixel coordinates (u, v) and camera depth z.

    Args:
        pts_world: (..., N, 3) points in world mm.
        rt_inv: (4, 4) or (B, 4, 4) camera-to-world.
    Returns:
        uv (..., N, 2) with pixel [r, c] centred at (c + 0.5, r + 0.5), and z (..., N) in mm.
    """
    cam = apply(invert_rigid(rt_inv), pts_world)
    K = intr.K(dtype=cam.dtype, device=cam.device)
    h = cam @ K.T
    z = cam[..., 2]
    return h[..., :2] / h[..., 2:3], z


def translation(t: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 4, 4) pure translations."""
    T = torch.eye(4, dtype=t.dtype, device=t.device).expand(*t.shape[:-1], 4, 4).clone()
    T[..., :3, 3] = t
    return T
