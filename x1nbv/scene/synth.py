"""Synthetic PENGWIN fracture scenes for registration and planning experiments (brief 4.2-4.3).

A scene is one PENGWIN CT with its body plan (anchor = main sacral piece + main piece of the
least-injured hip, DECISIONS 2026-10-28), a C-arm (SDD 1020 mm, 1436 px at 0.194 mm, SID from the
DeepFluoro geometry), a set of views, ground-truth displacements of the moving bodies
(`fracture_sim.sample_displacements`) and TRE targets (surface points, brief 4.5).

Field of view. The detector covers about 210 mm at the isocenter, less than a pelvis, so peripheral
pieces can fall off the detector. The isocenter is the centre of the bounding box of all moving
bodies at the CT pose (a surgeon centres the C-arm on the injured region). A body is visible in a
view when at least `min_visible_frac` of its projected excess signal (positive part, rendered at
the CT pose) lands on the detector; the total comes from a virtual detector `wide` times larger.
Bodies visible in fewer than `min_views` views cannot be registered from these views: they are held
static (part of the known background, never displaced) and listed in `frozen`.

Poses: body k's ground truth is T_k = fragment_poses(xi_gt_k, pivot_k) with the pivot at its CT
centroid; T = identity is the CT (pre-operative) pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ..geometry import Intrinsics
from ..reg.pose import fragment_poses
from ..render.multibody import MultiBodyRenderer
from .carm import carm_rt_inv
from .cases import pengwin_case
from .fracture_sim import sample_displacements
from .fragments import BodyPlan, Decomposition, decompose, pengwin_body_plan, restrict_plan
from .targets import surface_points
from .volume import Volume

PENGWIN_INTR = Intrinsics(sdd=1020.0, delx=0.194, dely=0.194, x0=0.0, y0=0.0, height=1436, width=1436)


@dataclass
class SynthScene:
    case_id: int
    plan: BodyPlan  # restricted to the registrable bodies
    dec: Decomposition  # attenuation (mu) decomposition for that plan
    names: list[str]
    frozen: list[str]
    visibility: dict[str, list[float]]  # every moving body of the full plan: on-detector fraction per view
    view_names: list[str]
    angles: list[tuple[float, float]]  # (orbital, angular) deg
    isocenter: np.ndarray
    sid: float
    rt_inv: np.ndarray  # (V, 4, 4)
    pivots: np.ndarray  # (K, 3) CT centroids
    xi_gt: np.ndarray  # (K, 6)
    T_gt: np.ndarray  # (K, 4, 4)
    targets: list[np.ndarray]  # per body (M, 3), CT frame
    volumes_cm3: list[float]
    info: dict = field(default_factory=dict)

    @property
    def n_bodies(self) -> int:
        return len(self.names)


def moving_bbox_center(dec: Decomposition) -> np.ndarray:
    """Centre of the world bounding box of all moving bodies' masks."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for f in dec.fragments:
        idx = np.argwhere(f.mask.data > 0)
        w = idx @ f.mask.affine[:3, :3].T + f.mask.affine[:3, 3]
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    return 0.5 * (lo + hi)


def on_detector_fraction(
    dec: Decomposition, intr: Intrinsics, rt_inv: torch.Tensor, device: str = "cuda", wide: int = 3
) -> np.ndarray:
    """(K, V) fraction of each body's projected excess signal (positive part, CT pose) on the detector.

    Renders on a virtual detector `wide` times larger with the same pixels and principal point, whose
    central block is the real detector (x0 = y0 = 0 is required).
    """
    if intr.x0 != 0 or intr.y0 != 0:
        raise ValueError("on_detector_fraction assumes a centred principal point")
    big = replace(intr, height=intr.height * wide, width=intr.width * wide)
    r = MultiBodyRenderer(dec, big, device=device, backend="triton")
    rt = rt_inv.to(device, torch.float64)
    h0, w0 = intr.height * (wide - 1) // 2, intr.width * (wide - 1) // 2
    out = np.zeros((dec.n_moving, rt.shape[0]))
    with torch.no_grad():
        for k in range(dec.n_moving):
            img = r.render_fragment(k, rt)[:, 0].clamp(min=0).double()  # (V, H, W)
            inside = img[:, h0 : h0 + intr.height, w0 : w0 + intr.width].sum((-2, -1))
            out[k] = (inside / img.sum((-2, -1)).clamp(min=1e-12)).cpu().numpy()
    del r
    return out


def build_pengwin_scene(
    case_id: int,
    views: dict[str, tuple[float, float]],
    sid: float,
    rng: np.random.Generator,
    rot_deg: tuple[float, float] = (0.0, 10.0),
    trans_mm: tuple[float, float] = (0.0, 15.0),
    intr_full: Intrinsics = PENGWIN_INTR,
    vis_res: int = 128,
    min_visible_frac: float = 0.5,
    min_views: int = 2,
    n_targets: int = 300,
    target_seed: int = 0,
    anchor: str = "sacrum+hip",
    device: str = "cuda",
    volume_labels: tuple[Volume, np.ndarray] | None = None,
) -> SynthScene | None:
    """Build a scene; None if no moving body is visible in `min_views` views.

    `rng` draws the ground-truth displacements (after the visibility rule, one draw per registrable
    body). Pass `volume_labels` = pengwin_case(case_id) to reuse a loaded CT.
    """
    vol, lab = volume_labels if volume_labels is not None else pengwin_case(case_id)
    plan = pengwin_body_plan(lab, vol.voxel_volume, anchor=anchor)
    dec_all = decompose(vol, lab, plan)
    iso = moving_bbox_center(dec_all)
    names_v, angles = list(views), [tuple(float(a) for a in views[n]) for n in views]
    rt_inv = np.stack([carm_rt_inv(o, a, iso, sid) for o, a in angles])
    frac = on_detector_fraction(dec_all, intr_full.resized(vis_res), torch.from_numpy(rt_inv), device)
    n_vis = (frac >= min_visible_frac).sum(1)
    keep = [k + 1 for k in range(dec_all.n_moving) if n_vis[k] >= min_views]
    visibility = {f.name: [round(float(v), 4) for v in frac[k]] for k, f in enumerate(dec_all.fragments)}
    if not keep:
        return None
    if len(keep) < dec_all.n_moving:
        plan = restrict_plan(plan, keep)
        dec = decompose(vol, lab, plan)
    else:
        dec = dec_all
    frozen = [f.name for k, f in enumerate(dec_all.fragments) if k + 1 not in keep]
    K = dec.n_moving
    xi_gt = sample_displacements(rng, K, rot_deg, trans_mm)
    pivots = dec.pivots()
    T_gt = fragment_poses(torch.from_numpy(xi_gt), torch.from_numpy(pivots)).numpy()
    targets = [surface_points(f.mask, n_targets, seed=target_seed) for f in dec.fragments]
    return SynthScene(
        case_id=case_id, plan=plan, dec=dec, names=[f.name for f in dec.fragments], frozen=frozen,
        visibility=visibility, view_names=names_v, angles=angles, isocenter=iso, sid=sid, rt_inv=rt_inv,
        pivots=pivots, xi_gt=xi_gt, T_gt=T_gt, targets=targets,
        volumes_cm3=[round(f.volume_mm3 / 1e3, 2) for f in dec.fragments],
        info={"n_moving_full_plan": dec_all.n_moving, "soft_value": dec.soft_value},
    )


def initial_poses(scene: SynthScene, rng: np.random.Generator, sigma_rot_deg: float, sigma_trans_mm: float,
                  scales: list[float]) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Initial poses T_init = fragment_poses(xi_gt + s * delta) for each scale s, with one standard
    draw delta ~ N(0, diag(sigma_rot^2 (x3), sigma_trans^2 (x3))) per body shared by all scales
    (common random numbers across the capture-range ladder). Returns (delta (K, 6), {s: (K, 4, 4)})."""
    K = scene.n_bodies
    z = rng.standard_normal((K, 6))
    delta = z * np.array([np.deg2rad(sigma_rot_deg)] * 3 + [sigma_trans_mm] * 3)
    piv = torch.from_numpy(scene.pivots)
    out = {s: fragment_poses(torch.from_numpy(scene.xi_gt + s * delta), piv).numpy() for s in scales}
    return delta, out
