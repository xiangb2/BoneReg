"""A 3D array with its voxel-to-world affine, and conversion to a nanodrr Subject.

Layout: `data[i, j, k]` with the affine mapping voxel index (i, j, k, 1) to world (RAS+, mm), i.e.
torchio's spatial layout (`ScalarImage.data[0]`). nanodrr stores the same array permuted to
(1, 1, k, j, i); `to_subject` does that permutation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Volume:
    data: np.ndarray  # (I, J, K)
    affine: np.ndarray  # (4, 4) float64, voxel index -> world mm

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(s) for s in self.data.shape)  # type: ignore[return-value]

    @property
    def spacing(self) -> np.ndarray:
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    @property
    def voxel_volume(self) -> float:
        return float(abs(np.linalg.det(self.affine[:3, :3])))

    def center(self) -> np.ndarray:
        """World coordinates of the array centre (torchio `get_center`)."""
        idx = (np.asarray(self.shape, dtype=np.float64) - 1.0) / 2.0
        return self.affine[:3, :3] @ idx + self.affine[:3, 3]

    def corners(self) -> np.ndarray:
        """World coordinates of the 8 outer corners of the voxel grid (voxel edges, not centres)."""
        lo, hi = -0.5, np.asarray(self.shape, dtype=np.float64) - 0.5
        idx = np.array([[x, y, z] for x in (lo, hi[0]) for y in (lo, hi[1]) for z in (lo, hi[2])])
        return idx @ self.affine[:3, :3].T + self.affine[:3, 3]

    def diagonal_mm(self) -> float:
        c = self.corners()
        return float(np.linalg.norm(c.max(0) - c.min(0)))

    def crop(self, lo: np.ndarray, hi: np.ndarray) -> "Volume":
        """Sub-array data[lo:hi] (per axis, hi exclusive) with the affine shifted accordingly."""
        lo = np.asarray(lo, dtype=int)
        hi = np.asarray(hi, dtype=int)
        data = self.data[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        shift = np.eye(4)
        shift[:3, 3] = lo
        return Volume(np.ascontiguousarray(data), self.affine @ shift)

    def pad(self, n: int | np.ndarray, value: float = 0.0) -> "Volume":
        """Grow the grid by n voxels per side (per axis), filled with `value` (0 for mu, -1000 for HU)."""
        n = np.broadcast_to(np.asarray(n, dtype=int), (3,))
        data = np.pad(self.data, [(int(a), int(a)) for a in n], constant_values=value)
        shift = np.eye(4)
        shift[:3, 3] = -n
        return Volume(data, self.affine @ shift)

    def world_to_index(self, pts: np.ndarray) -> np.ndarray:
        inv = np.linalg.inv(self.affine)
        return pts @ inv[:3, :3].T + inv[:3, 3]

    def to_subject(self, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32):
        """nanodrr Subject that renders `data` as-is (no HU conversion), with a single class.

        The label buffer is a 1-voxel dummy: with one class nanodrr never reads it, and a full-size
        zero label map would double the memory of large volumes.
        """
        subj = make_subject(torch.from_numpy(np.ascontiguousarray(self.data)), self.affine, dtype)
        return subj.to(device) if device is not None else subj


def make_subject(data: torch.Tensor, affine: np.ndarray, dtype: torch.dtype = torch.float32):
    """nanodrr Subject from a (I, J, K) tensor (any device, signed values allowed) and its affine.

    Same layout and conventions as `Volume.to_subject`; the Subject lives on `data`'s device.
    Geometry buffers are float64 when `dtype` is float64, else float32.
    """
    from nanodrr.data import Subject

    img = data.to(dtype).permute(2, 1, 0)[None, None].contiguous()  # (1, 1, K, J, I)
    gd = torch.float64 if dtype == torch.float64 else torch.float32  # geometry dtype
    A = torch.from_numpy(np.asarray(affine, dtype=np.float64))
    center = A[:3, :3] @ ((torch.tensor(data.shape, dtype=torch.float64) - 1.0) / 2.0) + A[:3, 3]
    subj = Subject(
        imagedata=img,
        labeldata=torch.zeros(1, 1, 1, 1, 1, dtype=dtype, device=img.device),
        voxel_to_world=A.to(gd),
        world_to_voxel=A.inverse().to(gd),
        voxel_to_grid=Subject._make_voxel_to_grid(img.shape).to(gd),
        isocenter=center.to(gd),
        convert_to_mu=False,
    )
    return subj.to(img.device)


def from_torchio(image) -> Volume:
    """Volume from a torchio ScalarImage / LabelMap (first channel)."""
    return Volume(image.data[0].numpy(), np.asarray(image.affine, dtype=np.float64))
