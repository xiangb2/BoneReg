"""Untracked C-arm: per-view camera corrections estimated with the fragments (brief 5.3, 5.5).

Model. The C-arm is commanded to a planned view (camera-to-world `rt_plan`, from the encoders) but
executes a slightly different pose. The difference is written as a rigid motion C_v of the whole
scene about a fixed pivot p (the isocenter) in view v: the executed camera is inv(C_v) @ rt_plan, and
body k (world pose T_k) is seen through inv(C_v T_k) @ rt_plan = inv(T_k) @ inv(C_v) @ rt_plan.
C_v = [R(w), p + t - R(w) p] with c_v = (w, t) ~ N(0, diag(sigma_rot^2 I, sigma_trans^2 I)) (the
repositioning error; `CameraPrior`). The anchor and static bones are in the CT frame, so the
corrections absorb any global motion per view (gauge).

Registration (`register_untracked`): block coordinate descent on the MAP objective,
    sum_v L_v(C_v, T) / tau + prior_bodies(T) + sum_v 0.5 c_v^T P_cam c_v,
alternating (i) the camera step: all views' corrections with the bodies fixed (Adam coarse to fine with
a per-view trust region, the camera prior added once tau is known; the views are independent given T)
and (ii) the body step: the tracked registration (`register`, MAP polish) at the corrected cameras.
Each step does not increase the objective, so the iterates approach a joint stationary point.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from ..geometry import Intrinsics, invert_rigid
from ..render.multibody import MultiBodyRenderer
from .pose import pivot_transform
from .register import RegConfig, register

f64 = torch.float64


@dataclass
class CameraPrior:
    sigma_rot: float  # rad per axis
    sigma_trans: float  # mm per axis
    pivot: torch.Tensor  # (3,) world, the scene motion pivot (isocenter)

    def precision(self, n_views: int, device=None) -> torch.Tensor:
        d = torch.tensor([self.sigma_rot**-2] * 3 + [self.sigma_trans**-2] * 3, dtype=f64, device=device)
        return torch.diag(d.repeat(n_views))

    def neg_log(self, c: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((c[:, :3] ** 2).sum() / self.sigma_rot**2 + (c[:, 3:] ** 2).sum() / self.sigma_trans**2)

    def mahalanobis(self, c: torch.Tensor) -> torch.Tensor:
        """(V, 6) corrections -> (V,) prior Mahalanobis distances (sigmas)."""
        return torch.sqrt((c[:, :3] ** 2).sum(1) / self.sigma_rot**2 + (c[:, 3:] ** 2).sum(1) / self.sigma_trans**2)


def confine(d: torch.Tensor, C: torch.Tensor, prior: CameraPrior, region: float) -> torch.Tensor:
    """Step d (V, 6) about C (V, 4, 4) changed so that every composed correction camera_params(camera_motion(d) C)
    lies within `region` prior sigmas: an outside one is scaled back radially onto the boundary."""
    p = prior.pivot.to(C)
    c = camera_params(camera_motion(d, p) @ C, p)
    m = prior.mahalanobis(c)
    out = m > region
    if not bool(out.any()):
        return d
    c_in = c[out] * (region / m[out])[:, None]
    d = d.clone()
    d[out] = camera_params(camera_motion(c_in, p) @ invert_rigid(C[out]), p)
    return d


def camera_motion(c: torch.Tensor, pivot: torch.Tensor) -> torch.Tensor:
    """(V, 6) corrections -> (V, 4, 4) scene motions C_v about the pivot."""
    return pivot_transform(c[:, :3], c[:, 3:], pivot.to(c))


def corrected(rt_plan: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Executed (estimated) cameras inv(C_v) @ rt_plan, (V, 4, 4)."""
    return invert_rigid(C.to(rt_plan)) @ rt_plan


def scene_image(r: MultiBodyRenderer, rt: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """Background plus every body at world poses T (K, 4, 4) through cameras rt (V, 4, 4): (V, 1, H, W)."""
    img = r.render_background(rt)
    for k in range(r.n_bodies):
        img = img + r.render_fragment(k, rt, T[k])
    return img


def adam_cameras(
    r: MultiBodyRenderer,
    rt_plan: torch.Tensor,
    y: torch.Tensor,
    loss: torch.nn.Module,
    T: torch.Tensor,
    C: torch.Tensor,
    pivot: torch.Tensor,
    cfg: RegConfig,
    lr_scale: float = 1.0,
    prior: CameraPrior | None = None,
    tau: float | None = None,
    region: float | None = None,
) -> tuple[torch.Tensor, dict]:
    """Adam on corrections about the current C (V, 4, 4) at the renderer's resolution; bodies fixed.

    Same schedule, plateau rule and trust region as `register.adam_stage`. With `prior` and `tau`,
    the objective is sum_v L_v / tau + prior (the corrections composed with C are penalized as a whole).
    With `prior` and `region` (used while tau is unknown, so the prior cannot be weighed against the
    data), every composed correction is kept within `region` prior sigmas after each step (`confine`).
    """
    dev = r.device
    V = rt_plan.shape[0]
    zr = torch.zeros(V, 3, dtype=f64, device=dev, requires_grad=True)
    zt = torch.zeros(V, 3, dtype=f64, device=dev, requires_grad=True)
    if prior is not None and region is not None:  # a start outside the region (warm start) is moved onto it
        with torch.no_grad():
            dc = confine(torch.zeros(V, 6, dtype=f64, device=dev), C, prior, region)
            zr.copy_(dc[:, :3])
            zt.copy_(dc[:, 3:])
    opt = torch.optim.Adam([{"params": [zr], "lr": cfg.lr_rot * lr_scale}, {"params": [zt], "lr": cfg.lr_trans * lr_scale}])
    # current corrections as parameters (for the prior): C = camera_motion(c0) exactly, recover c0
    c0 = camera_params(C, pivot)
    best, best_d = math.inf, torch.zeros(V, 6, dtype=f64, device=dev)
    ref, bad, n_plateau, it = math.inf, 0, 0, 0
    t0 = time.perf_counter()
    for it in range(1, cfg.max_iter + 1):
        opt.zero_grad()
        d = torch.cat([zr, zt], 1)
        Cn = camera_motion(d, pivot) @ C
        L = (1.0 - loss(scene_image(r, corrected(rt_plan, Cn), T), y)).sum()
        if prior is not None and tau is not None:
            L = L + tau * prior.neg_log(camera_params(Cn, pivot))
        Lf = float(L.detach())
        if Lf < best:
            best, best_d = Lf, d.detach().clone()
        if Lf < ref * (1.0 - cfg.rel_tol):
            ref, bad = Lf, 0
        else:
            bad += 1
        if bad >= cfg.patience:
            n_plateau, bad = n_plateau + 1, 0
            if n_plateau > cfg.max_plateaus:
                break
            for g in opt.param_groups:
                g["lr"] *= cfg.factor
        L.backward()
        opt.step()
        if cfg.trust_trans_mm > 0:
            with torch.no_grad():
                for z, R in ((zr, math.radians(cfg.trust_rot_deg) * lr_scale), (zt, cfg.trust_trans_mm * lr_scale)):
                    n = z.norm(dim=1, keepdim=True)
                    z.mul_(torch.clamp(R / n.clamp(min=1e-12), max=1.0))
        if prior is not None and region is not None:
            with torch.no_grad():
                dc = confine(torch.cat([zr, zt], 1), C, prior, region)
                zr.copy_(dc[:, :3])
                zt.copy_(dc[:, 3:])
    with torch.no_grad():
        C_new = camera_motion(best_d, pivot) @ C
    return C_new, {"loss": best, "n_iter": it, "seconds": time.perf_counter() - t0, "c0_norm": float(c0.norm())}


def camera_params(C: torch.Tensor, pivot: torch.Tensor) -> torch.Tensor:
    """Inverse of `camera_motion`: (V, 4, 4) -> (V, 6) (w from the rotation, t = C p - p)."""
    R = C[:, :3, :3]
    v = 0.5 * torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    s = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-30)
    cth = 0.5 * (torch.diagonal(R, dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1.0)
    w = v * torch.atan2(s, cth) / s
    p = pivot.to(C)
    t = (R @ p[..., None])[..., 0] + C[:, :3, 3] - p
    return torch.cat([w, t], 1)


def register_cameras(
    r: MultiBodyRenderer,
    intr_full: Intrinsics,
    rt_plan: torch.Tensor,
    pyramid: dict[int, torch.Tensor],
    T: torch.Tensor,
    C0: torch.Tensor,
    loss: torch.nn.Module,
    cfg: RegConfig,
    prior: CameraPrior,
    tau: float | None = None,
    region: float | None = None,
) -> tuple[torch.Tensor, dict]:
    """Coarse-to-fine camera step for all views (bodies fixed at T). Without tau, the prior enters only
    through `region` (corrections kept within that many prior sigmas; None: unconstrained)."""
    dev = r.device
    C = C0.to(dev, f64)
    s0 = cfg.scales[0]
    info = []
    for s in cfg.scales:
        r.set_intrinsics(intr_full.resized(s))
        C, st = adam_cameras(r, rt_plan.to(dev, f64), pyramid[s].to(dev, r.dtype), loss, T.to(dev, f64), C, prior.pivot.to(dev),
                             cfg, lr_scale=s0 / s, prior=prior if (tau is not None or region is not None) else None, tau=tau,
                             region=region if tau is None else None)
        info.append({"scale": s, **st})
    r.set_intrinsics(intr_full.resized(cfg.scales[-1]))
    return C, {"stages": info}


def register_untracked(
    r: MultiBodyRenderer,
    intr_full: Intrinsics,
    rt_plan: torch.Tensor,
    pyramid: dict[int, torch.Tensor],
    T0: torch.Tensor,
    C0: torch.Tensor,
    loss: torch.nn.Module,
    cfg: RegConfig,
    targets: list[torch.Tensor],
    cam_prior: CameraPrior,
    r_polish: MultiBodyRenderer | None = None,
    prior=None,
    rounds: int = 2,
    extra_inits: list[torch.Tensor] | None = None,
    region: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Alternate camera and body steps; returns (T_hat (K, 4, 4), C_hat (V, 4, 4), info).

    extra_inits: further initial body poses for every body step (as `register`; e.g. the prior mean
    when T0 is a warm start). region: the first camera step (tau not yet known) keeps every camera
    within this many prior sigmas (None: unconstrained, the behaviour before 2026-10-30)."""
    dev = r.device
    T, C = T0.to(dev, f64), C0.to(dev, f64)
    tau = None
    rounds_info = []
    for _ in range(rounds):
        C, ci = register_cameras(r, intr_full, rt_plan, pyramid, T, C, loss, cfg, cam_prior, tau, region=region)
        T, bi = register(r, intr_full, corrected(rt_plan.to(dev, f64), C), pyramid, T, loss, cfg, targets, r_polish=r_polish, prior=prior,
                         extra_inits=extra_inits)
        tau = bi.get("polish", {}).get("tau", tau)
        rounds_info.append({"camera": ci, "bodies": {k: v for k, v in bi.items() if k not in ("start_poses", "polished_start_poses", "hop")}})
    C, ci = register_cameras(r, intr_full, rt_plan, pyramid, T, C, loss, cfg, cam_prior, tau)
    rounds_info.append({"camera": ci})
    keep = ("starts", "start_poses", "polished_start_objectives", "polished_start_data_loss", "polished_start_poses", "hop",
            "final_f32", "start_objectives", "select_tau")  # the last body step's diagnostics (wrong-basin checks)
    return T, C, {"rounds": rounds_info, "tau": tau, "polish": bi.get("polish", {}), "best_start": bi.get("best_start"),
                  **{k: bi[k] for k in keep if k in bi}}
