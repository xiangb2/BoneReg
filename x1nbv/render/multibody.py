"""Additive multi-body DRR renderer (brief Section 4.1).

R_v(xi) = render(f_B, camera v) + sum_k render(f_k, camera v composed with T_k^{-1}).
Moving body k by the world transform T_k equals rendering its (static) excess volume with the camera
moved by T_k^{-1}: the sample at camera point p lies at world x = rt_inv p, and the moved body's
value there is f_k(T_k^{-1} x), so the effective camera-to-world matrix is T_k^{-1} rt_inv.

Each volume is a separate nanodrr Subject (one fused-kernel call per volume, batched over poses).
nanodrr spreads `n_samples` evenly over the part of each ray inside a volume's box, so we choose
n_samples per volume as ceil(box diagonal / step_mm): no ray is sampled coarser than step_mm, and the
small fragment crops get proportionally finer sampling.
Poses are composed in float64 and cast to the render dtype at the kernel boundary.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from nanodrr.drr import render

from ..geometry import Intrinsics, invert_rigid
from ..scene.fragments import Decomposition
from ..scene.volume import Volume


def n_samples_for(volume: Volume, step_mm: float) -> int:
    return max(2, math.ceil(volume.diagonal_mm() / step_mm))


class MultiBodyRenderer(torch.nn.Module):
    def __init__(
        self,
        decomposition: Decomposition,
        intrinsics: Intrinsics,
        device: torch.device | str = "cuda",
        step_mm: float | None = None,
        dtype: torch.dtype = torch.float32,
        backend: str = "auto",
        supersample: int = 1,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.backend = backend
        self.supersample = int(supersample)
        self.max_samples_torch = 3e7  # per torch-backend call (~1 GB in float64); see _render
        bg = decomposition.background
        self.step_mm = float(step_mm if step_mm is not None else bg.spacing.min())
        vol_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        self.background = bg.to_subject(self.device, vol_dtype)
        self.fragments = torch.nn.ModuleList(
            [f.excess.to_subject(self.device, vol_dtype) for f in decomposition.fragments]
        )
        self.n_bg = n_samples_for(bg, self.step_mm)
        self.n_frag = [n_samples_for(f.excess, self.step_mm) for f in decomposition.fragments]
        self.names = [f.name for f in decomposition.fragments]
        self.register_buffer("pivots", torch.from_numpy(decomposition.pivots()).to(torch.float64).to(self.device))
        self.set_intrinsics(intrinsics)

    @property
    def n_bodies(self) -> int:
        return len(self.fragments)

    def set_intrinsics(self, intrinsics: Intrinsics) -> None:
        """Output detector; with supersampling the rays are traced on an s-times finer grid."""
        self.intrinsics = intrinsics
        s = self.supersample
        fine = intrinsics.resized(intrinsics.height * s, intrinsics.width * s) if s > 1 else intrinsics
        self.k_inv = fine.K(dtype=torch.float64).inverse().to(self.device)
        self.height, self.width = intrinsics.height, intrinsics.width

    def set_resolution(self, height: int, width: int | None = None) -> None:
        self.set_intrinsics(self.intrinsics.resized(height, width))

    def _render(self, subject, rt_inv: torch.Tensor, n_samples: int) -> torch.Tensor:
        """rt_inv (B, 4, 4) camera-to-world -> (B, 1, H, W) line integrals.

        With supersample s > 1, s x s rays per pixel are averaged (the pixel's area integral, as for
        a detector pixel or an area-downsampled image; consistent with `Intrinsics.resized`).
        """
        B = rt_inv.shape[0]
        s = self.supersample
        rays = self.height * s * self.width * s
        # nanodrr's torch backend materializes every sample (coordinates + values, ~32 bytes each in
        # float64): render the batch in chunks of at most `max_samples_torch` samples (whole views; at
        # least one). The fused Triton kernel streams the samples and needs no chunking.
        chunk = B
        if self.backend == "torch" or (self.backend == "auto" and self.device.type != "cuda"):
            chunk = max(1, int(self.max_samples_torch // (rays * n_samples)))
        if chunk < B:
            return torch.cat([self._render(subject, rt_inv[i : i + chunk], n_samples) for i in range(0, B, chunk)])
        k_inv = self.k_inv.to(self.dtype).expand(B, 3, 3)
        sdd = torch.full((B,), self.intrinsics.sdd, dtype=self.dtype, device=self.device)
        img = render(
            subject,
            k_inv,
            rt_inv.to(self.dtype),
            sdd,
            self.height * s,
            self.width * s,
            n_samples=n_samples,
            backend=self.backend,
        )
        return torch.nn.functional.avg_pool2d(img, s) if s > 1 else img

    def render_background(self, rt_inv: torch.Tensor, n_samples: int | None = None) -> torch.Tensor:
        return self._render(self.background, rt_inv, n_samples or self.n_bg)

    def render_fragment(
        self, k: int, rt_inv: torch.Tensor, pose: torch.Tensor | None = None, n_samples: int | None = None
    ) -> torch.Tensor:
        """Body k moved by world pose (B, 4, 4) or (4, 4) (None = identity), seen by cameras rt_inv (B, 4, 4)."""
        rt_inv = rt_inv.to(self.device, torch.float64)
        cam = rt_inv if pose is None else invert_rigid(pose.to(self.device, torch.float64)) @ rt_inv
        return self._render(self.fragments[k], cam, n_samples or self.n_frag[k])

    def forward(
        self, rt_inv: torch.Tensor, poses: torch.Tensor | None = None, parts: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi-body DRR.

        Args:
            rt_inv: (B, 4, 4) camera-to-world.
            poses: (K, 4, 4) shared by the batch, or (B, K, 4, 4); None = all bodies at identity.
            parts: also return the background (B, 1, H, W) and per-body renders (B, K, H, W).
        """
        rt_inv = rt_inv.to(self.device, torch.float64)
        bg = self.render_background(rt_inv)
        frags = []
        for k in range(self.n_bodies):
            pose = None if poses is None else poses[..., k, :, :]
            frags.append(self.render_fragment(k, rt_inv, pose))
        total = bg + torch.stack(frags, 0).sum(0) if frags else bg
        if parts:
            fr = torch.cat(frags, 1) if frags else bg.new_zeros(bg.shape[0], 0, *bg.shape[2:])
            return total, bg, fr
        return total


class FixedExtrasRenderer(MultiBodyRenderer):
    """Multi-body renderer whose bodies n_free.. are not estimated: they are rendered at fixed,
    per-view poses as part of the background (e.g. DeepFluoro femurs, which move between shots and
    whose per-view ground-truth poses are known, while the pelvic pieces are registered).

    Set `fixed_poses` (E, V, 4, 4) for the current view set before rendering; E = number of fixed
    bodies, V = the number of cameras passed to `render_background`. Or set `fixed_lookup`, a function
    cameras (V, 4, 4) -> (E, V, 4, 4), when the cameras vary between calls (e.g. planning over a set of
    real views, each with its own fixed-body poses). Everything that iterates over `n_bodies`
    (registration, Jacobians, Fisher information) sees only the free bodies.
    """

    def __init__(self, decomposition: Decomposition, intrinsics: Intrinsics, n_free: int, **kwargs) -> None:
        super().__init__(decomposition, intrinsics, **kwargs)
        if not 0 < n_free <= len(self.fragments):
            raise ValueError(f"n_free {n_free} not in 1..{len(self.fragments)}")
        self.n_free = int(n_free)
        self.pivots = self.pivots[: self.n_free].clone()
        self.fixed_poses: torch.Tensor | None = None
        self.fixed_lookup = None  # optional: cameras (V, 4, 4) -> fixed poses (E, V, 4, 4)

    @property
    def n_bodies(self) -> int:
        return self.n_free

    def render_background(self, rt_inv: torch.Tensor, n_samples: int | None = None) -> torch.Tensor:
        bg = super().render_background(rt_inv, n_samples)
        n_fixed = len(self.fragments) - self.n_free
        if n_fixed == 0:
            return bg
        poses = self.fixed_lookup(rt_inv) if self.fixed_lookup is not None else self.fixed_poses
        if poses is None or poses.shape[:2] != (n_fixed, rt_inv.shape[0]):
            raise ValueError(f"fixed poses must be ({n_fixed}, {rt_inv.shape[0]}, 4, 4) for this view set")
        for e in range(n_fixed):
            bg = bg + self.render_fragment(self.n_free + e, rt_inv, poses[e])
        return bg


def render_volume(
    volume: Volume,
    intrinsics: Intrinsics,
    rt_inv: torch.Tensor,
    step_mm: float | None = None,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
    backend: str = "auto",
    n_samples: int | None = None,
    subject=None,
) -> torch.Tensor:
    """Single-volume DRR with the same sampling rule (reference renders in tests and checks).

    Pass `subject` (= volume.to_subject(device)) to avoid re-uploading a large volume per call.
    """
    device = torch.device(device)
    subj = subject if subject is not None else volume.to_subject(device)
    step = float(step_mm if step_mm is not None else volume.spacing.min())
    n = n_samples or n_samples_for(volume, step)
    B = rt_inv.shape[0]
    k_inv = intrinsics.K(dtype=torch.float64).inverse().to(device, dtype).expand(B, 3, 3)
    sdd = torch.full((B,), intrinsics.sdd, dtype=dtype, device=device)
    return render(subj, k_inv, rt_inv.to(device, dtype), sdd, intrinsics.height, intrinsics.width, n_samples=n, backend=backend)


def as_tensor(T: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.from_numpy(np.asarray(T, dtype=np.float64)).to(device)
