"""On-demand measured images for the planning loop (deterministic per view).

`LightMeasurement`: the brief's light simulator (x1nbv.render.measure_sim) applied to the physically
moved attenuation volume of a scene: full-resolution line integrals of the requested view (one ray per
detector pixel, step 0.5 x min spacing), detector physics and noise, area downsampling in intensity,
-log, random gain / offset / gamma. The noise and the intensity transform are seeded by (seed, view),
so every policy that acquires the same view sees the same image (paired comparisons).
"""

from __future__ import annotations

import numpy as np
import torch

from ..geometry import Intrinsics
from ..render.measure_sim import LightSimConfig, light_counts, neglog_pyramid, random_intensity_transform
from ..render.multibody import render_volume
from ..scene.carm import carm_rt_inv
from ..scene.volume import Volume


def view_seed(seed: int, view: tuple[float, float]) -> np.random.Generator:
    return np.random.default_rng([seed, int(round(view[0] * 10)) + 10_000, int(round(view[1] * 10)) + 10_000])


def execution_error(seed: int, view: tuple[float, float], sigma_rot_rad: float, sigma_trans_mm: float) -> np.ndarray:
    """Deterministic per-view repositioning error c = (w rad, t mm) ~ N(0, diag(sigma_rot^2, sigma_trans^2))."""
    rng = np.random.default_rng([seed, int(round(view[0] * 10)) + 30_000, int(round(view[1] * 10)) + 30_000, 7])
    return rng.standard_normal(6) * np.array([sigma_rot_rad] * 3 + [sigma_trans_mm] * 3)


class LightMeasurement:
    """`execution(view)` (optional) returns the executed scene motion C_true (4, 4): the image is rendered
    with the camera inv(C_true) @ rt_plan (C-arm repositioning error)."""

    def __init__(self, moved_mu: Volume, intr_full: Intrinsics, isocenter: np.ndarray, sid: float, cfg: LightSimConfig,
                 sizes: list[int], seed: int, device: torch.device | str = "cuda", step_factor: float = 0.5, execution=None) -> None:
        self.vol, self.intr, self.iso, self.sid, self.cfg = moved_mu, intr_full, isocenter, sid, cfg
        self.sizes, self.seed, self.device = list(sizes), seed, torch.device(device)
        self.execution = execution
        self.step = step_factor * float(moved_mu.spacing.min())
        self.subj = moved_mu.to_subject(self.device)
        self.cache: dict[tuple[float, float], dict[int, torch.Tensor]] = {}

    def pyramid(self, view: tuple[float, float]) -> dict[int, torch.Tensor]:
        view = (float(view[0]), float(view[1]))
        if view not in self.cache:
            rt = torch.from_numpy(carm_rt_inv(*view, self.iso, self.sid))[None].to(self.device)
            if self.execution is not None:
                C = torch.as_tensor(self.execution(view), dtype=torch.float64, device=self.device)
                rt = torch.linalg.inv(C)[None] @ rt
            p = render_volume(self.vol, self.intr, rt, step_mm=self.step, device=self.device, subject=self.subj)[:, 0].float()
            rng = view_seed(self.seed, view)
            gen = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**31)))
            counts = light_counts(p, self.intr, self.cfg, gen)
            tr = random_intensity_transform(1, self.cfg, rng)
            self.cache[view] = {s: v.cpu() for s, v in neglog_pyramid(counts, self.cfg.n0, self.sizes, tr).items()}
            del p, counts
        return self.cache[view]
