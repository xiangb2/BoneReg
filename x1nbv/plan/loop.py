"""Sequential plan - acquire - register loop (brief 5.7, 8.1) and view-selection policies (5.8).

One trajectory: start with AP; after every shot, MAP-register all acquired views (warm start from the
previous estimate; the prior stays at the CT pose), compute the calibrated posterior (x1nbv.plan.info),
its 95% bounds and the certification decision, log true and predicted errors, then let the policy pick
the next view among the candidates not yet acquired. Runs to the shot budget (so every policy's true
error is known at every shot); the stopping rule is evaluated per shot, not enforced.

Certification (DECISIONS, M5): calibrated worst-body 95% bound <= threshold AND every body within
`maha_threshold` prior sigmas of the prior mean (plausibility check).

Policies: "minimax" (ours), "aopt", "dopt", "eopt", "eig_full", "eig_diag" (whole-model criteria from
the same predicted covariances), "random" (uniform over remaining candidates), "fixed" (clinical
protocol; stops when exhausted), "max_angle" (largest minimum angle to the acquired views),
"gradient" (largest mean Sobel gradient magnitude of the predicted DRR among candidates >= 20 deg from
every acquired view; Vijayan-style content heuristic).
Measurements come from a `Measurement` object: `pyramid(view)` returns {size: (1, 1, s, s)} and must be
deterministic per view (policies that acquire the same view see the same image).

C-arm settings: tracked without repositioning error (the planned pose is the executed pose); tracked with
repositioning error (`ctx.execution(view)` = the executed scene motion C_true, known to the registration);
untracked (`cfg.tracked = False`): the registration starts from the planned pose and estimates each view's
camera correction (x1nbv.reg.camera.register_untracked); the posterior and the candidate predictions
marginalize the cameras (x1nbv.plan.info). The estimated cameras of earlier views warm-start later shots.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
import torch

from ..fisher.predict import tre_bounds
from ..fisher.tre import pose_tre
from ..reg.losses import sobel
from ..geometry import invert_rigid
from ..reg.camera import camera_params, corrected, register_untracked
from ..reg.register import RegConfig, register
from ..render.multibody import MultiBodyRenderer
from .candidates import FIXED_PROTOCOL, candidate_rt_inv, min_angle_to
from .info import candidate_hessians, criteria, posterior_state, predicted_covariances

INFO_POLICIES = ("minimax", "aopt", "dopt", "eopt", "eig_full", "eig_diag")
f64 = torch.float64


class Measurement(Protocol):
    def pyramid(self, view: tuple[float, float]) -> dict[int, torch.Tensor]: ...


@dataclass
class LoopConfig:
    budget: int = 6
    threshold_mm: float = 2.0
    maha_threshold: float = 4.10  # sqrt(chi2_6(0.99))
    alpha: float = 1.0
    n_mc: int = 2000
    first_view: tuple[float, float] = (0.0, 0.0)
    min_sep_gradient: float = 20.0
    candidates: list[tuple[float, float]] = field(default_factory=list)
    tracked: bool = True
    untracked_rounds: int = 2


@dataclass
class TrajectoryContext:
    r32: MultiBodyRenderer
    r64: MultiBodyRenderer
    intr_full: object
    isocenter: np.ndarray
    sid: float
    T_start: torch.Tensor  # (K, 4, 4) CT pose
    T_gt: torch.Tensor
    targets_ref: list[torch.Tensor]
    prior: object
    loss: torch.nn.Module
    reg_cfg: RegConfig
    measure: Measurement
    cam_prior: object = None  # x1nbv.reg.camera.CameraPrior (untracked)
    execution: Callable | None = None  # view -> executed scene motion C_true (4, 4) (repositioning error)


def choose(policy: str, state, ctx: TrajectoryContext, cfg: LoopConfig, acquired: list, T: torch.Tensor,
           rng: np.random.Generator, shot: int) -> tuple[tuple[float, float] | None, dict]:
    """Next view (None: the policy has no further view) and selection info."""
    remaining = [v for v in cfg.candidates if min_angle_to(v, acquired) > 1e-6]
    if policy == "fixed":
        return (FIXED_PROTOCOL[shot][1] if shot < len(FIXED_PROTOCOL) else None), {}
    if policy == "random":
        return remaining[int(rng.integers(len(remaining)))], {}
    if policy == "max_angle":
        sep = np.array([min_angle_to(v, acquired) for v in remaining])
        return remaining[int(np.argmax(sep))], {"min_angle": float(sep.max())}
    dev = ctx.r32.device
    rt_c = torch.from_numpy(candidate_rt_inv(remaining, ctx.isocenter, ctx.sid)).to(dev)
    if policy == "gradient":
        ok = [i for i, v in enumerate(remaining) if min_angle_to(v, acquired) >= cfg.min_sep_gradient]
        with torch.no_grad():
            sc = []
            for i in range(0, len(ok), 64):
                x = ctx.r32(rt_c[ok[i : i + 64]], T)
                x = (x - x.mean((-2, -1), keepdim=True)) / x.std((-2, -1), keepdim=True)
                sc.append(sobel(x).norm(dim=1).mean((-2, -1)))  # (B, 2, H, W) -> (B,)
            sc = torch.cat(sc)
        return remaining[ok[int(torch.argmax(sc))]], {"score": float(sc.max())}
    if policy in INFO_POLICIES:
        cam = None if cfg.tracked else ctx.cam_prior
        Hv = candidate_hessians(ctx.r32, rt_c, T, ctx.loss, state.rel_var, cam_prior=cam, tau=state.tau)
        Sig = predicted_covariances(state, Hv)
        crit = criteria(Sig, state, Hv)
        j = int(torch.argmin(crit[policy]))
        return remaining[j], {"criterion": float(crit[policy][j]), "pred_minimax": float(crit["minimax"][j])}
    raise ValueError(policy)


def run_trajectory(ctx: TrajectoryContext, cfg: LoopConfig, policy: str, rng: np.random.Generator,
                   log: Callable[[dict], None] | None = None) -> list[dict]:
    acquired = [cfg.first_view]
    T = ctx.T_start.clone()
    C_prev: dict = {}
    rows = []
    K = T.shape[0]
    dev = ctx.r32.device
    sizes = list(ctx.reg_cfg.scales)
    for shot in range(1, cfg.budget + 1):
        t0 = time.perf_counter()
        pyrs = [ctx.measure.pyramid(v) for v in acquired]
        pyr = {s: torch.cat([p[s] for p in pyrs]).to(dev) for s in sizes}
        rt_plan = torch.from_numpy(candidate_rt_inv(acquired, ctx.isocenter, ctx.sid)).to(dev)
        C_true = None
        if ctx.execution is not None:
            C_true = torch.stack([torch.as_tensor(ctx.execution(v), dtype=f64, device=dev) for v in acquired])
        ctx.r32.set_intrinsics(ctx.intr_full.resized(sizes[-1]))
        cam_err = None
        if cfg.tracked:
            rt = rt_plan if C_true is None else invert_rigid(C_true) @ rt_plan  # the executed pose is known
            T, info = register(ctx.r32, ctx.intr_full, rt, pyr, T, ctx.loss, ctx.reg_cfg, ctx.targets_ref, r_polish=ctx.r64, prior=ctx.prior)
        else:
            I4 = torch.eye(4, dtype=f64, device=dev)
            C0 = torch.stack([C_prev.get(v, I4) for v in acquired])
            T, C, info = register_untracked(ctx.r32, ctx.intr_full, rt_plan, pyr, T, C0, ctx.loss, ctx.reg_cfg, ctx.targets_ref,
                                            ctx.cam_prior, r_polish=ctx.r64, prior=ctx.prior, rounds=cfg.untracked_rounds)
            C_prev = {v: C[i] for i, v in enumerate(acquired)}
            rt = corrected(rt_plan, C)
            if C_true is not None:  # estimated vs executed camera, as a scene motion about the pivot
                d = camera_params(C @ invert_rigid(C_true), ctx.cam_prior.pivot.to(dev))
                cam_err = {"cam_rot_err_deg": torch.rad2deg(d[:, :3].norm(dim=1)).tolist(), "cam_trans_err_mm": d[:, 3:].norm(dim=1).tolist()}
        t_reg = time.perf_counter() - t0
        t0 = time.perf_counter()
        tau = info["polish"]["tau"]
        with torch.no_grad():
            x = ctx.r64(rt, T)[:, 0]
        state = posterior_state(ctx.r32, x, pyr[sizes[-1]][:, 0], rt, T, ctx.loss, ctx.prior, tau, cfg.alpha, ctx.targets_ref,
                                cam_prior=None if cfg.tracked else ctx.cam_prior)
        Sig = state.body_covariance()
        gen = torch.Generator().manual_seed(int(rng.integers(2**31)))
        b = tre_bounds(Sig, state.targets, state.pivots, n_mc=cfg.n_mc, generator=gen)
        maha = ctx.prior.mahalanobis(T).tolist()
        plausible = max(maha) <= cfg.maha_threshold
        certified = b["case_bound"] <= cfg.threshold_mm and plausible
        true = [float(pose_tre(T[k], ctx.T_gt[k], ctx.targets_ref[k]).mean()) for k in range(K)]
        # depth sanity: largest translation uncertainty of each body vs the first view's ray through it
        src = rt[0, :3, 3]
        weak = []
        for k in range(K):
            _, U = torch.linalg.eigh(Sig[6 * k + 3 : 6 * k + 6, 6 * k + 3 : 6 * k + 6])
            ray = state.pivots[k] - src
            weak.append(float(torch.rad2deg(torch.arccos(((U[:, -1] @ ray).abs() / ray.norm()).clamp(max=1.0)))))
        t_post = time.perf_counter() - t0
        row = {"shot": shot, "view": acquired[-1], "views": list(acquired), "true_mtre": true, "true_max": max(true),
               "bound": b["bound"], "case_bound": b["case_bound"], "pred_rms": b["rms_tre"], "maha": maha,
               "plausible": plausible, "certified": certified, "tau": tau, "rel_var": state.rel_var,
               "pred_rms_max": max(b["rms_tre"]), "weak_dir_angle_to_first_ray_deg": weak,
               "reg_seconds": t_reg, "post_seconds": t_post, **(cam_err or {})}
        torch.cuda.empty_cache()
        if shot < cfg.budget:
            t0 = time.perf_counter()
            nxt, sel = choose(policy, state, ctx, cfg, acquired, T, rng, shot)
            row.update({"plan_seconds": time.perf_counter() - t0, "next_view": nxt, **{f"sel_{k}": v for k, v in sel.items()}})
            torch.cuda.empty_cache()
        rows.append(row)
        if log:
            log(row)
        if shot >= cfg.budget or row.get("next_view") is None:
            break
        acquired.append(row["next_view"])
    return rows
