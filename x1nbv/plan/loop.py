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
`restart_from_prior` adds the prior mean as a body start in both settings (untracked only since
2026-10-30). Untracked with `camera_region`: the first camera step (before tau is known) keeps every
camera within that many prior sigmas, and a final camera beyond `maha_threshold` prior sigmas
(`cam_maha`, logged per view) flags every body, so the shot cannot certify.

Shared work (`PathCache`): a shot's result depends only on the ordered list of acquired views (it fixes
the images, the warm start and the estimated cameras), so it is computed once per path and reused by
every policy that reaches the same path (all policies share shot 1). The Monte-Carlo bounds are seeded
by the path, not by the policy, so a reused result is identical to a recomputed one. The candidate
Hessians at a path's estimate are cached too (shared by all information-based policies).

Oracle start (`cfg.oracle_start`, ablation, brief 8.2; not a deployable method): every shot's
registration starts at the ground-truth poses alone (one start, no per-body global search, no prior-mean
restart; the coarse-to-fine stages, the tempered MAP polish, the posterior and the flags are unchanged),
so the estimate stays in the truth's basin unless the objective itself prefers another. It separates the
planner's information gain from registration failures (wrong basins). Tracked setting only.
Result (results/m7_oracle, m7_oracle_failure_diagnostic): the coarse stages (32 and 64 px) often moved small
pieces out of the truth's basin although it had the lower objective, so the oracle start did not remove
wrong basins. Oracle basin (`cfg.oracle_basin`, ablation): the pipeline's finest stage alone
(`local_fine_config`: 128 px Adam with that stage's step sizes and trust radii, then the tempered MAP polish)
from the ground truth, i.e. the local optimum of the truth's basin at every shot. Tracked setting only.

Views are C-arm angle pairs (orbital, angular) by default. A context can instead use other view ids
(e.g. the real views of a DeepFluoro specimen) by giving `view_rt` (views -> cameras) and `view_angle`
(angle between two views' beams); the "fixed" policy needs angle-pair views.

Per-body diagnostics for a wrong-basin detector (evaluated offline): `start_losses` (final 128 px data
loss of each registration start), `start_prior` (its negative log prior; with `tau` this gives each
start's MAP objective) and `start_dist` (per start, per body mean TRE between that start's
result and the selected start's), and `fp_corr` (per body, gradient correlation between the render at
the estimate and the measurement inside the body's projected footprint, footprint-weighted over views).
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field, replace
from typing import Callable, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from ..fisher.predict import tre_bounds
from ..fisher.tre import pose_tre
from ..geometry import invert_rigid
from ..reg.camera import camera_params, corrected, register_untracked
from ..reg.losses import global_standardize, sobel
from ..reg.register import RegConfig, register
from ..render.multibody import MultiBodyRenderer
from .candidates import FIXED_PROTOCOL, candidate_rt_inv, view_angle_deg
from .info import PosteriorState, candidate_hessians, criteria, posterior_state, predicted_covariances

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
    mc_seed: int = 0  # Monte-Carlo bounds: seeded by (mc_seed, path)
    flag_unregistered: bool = False  # flagged bodies (implausible or ambiguous) keep only the prior in the state
    restart_from_prior: bool = False  # also start the registration from the prior mean (CT pose), not only the warm start
    # (untracked too since 2026-10-30; before, the untracked branch ignored it: results/m7_untracked_parts)
    camera_region: float | None = 4.10  # untracked: the first camera step (tau unknown) keeps cameras within this many
    # prior sigmas; a final camera beyond maha_threshold prior sigmas flags every body (None: neither, the pre-2026-10-30 behaviour)
    ambiguity_mm: float = 2.0  # an alternative optimum of a body at least this far (mean TRE) ...
    ambiguity_nats: float = 2.995732  # ... within this of the best calibrated objective makes the body ambiguous (calibrated on calib)
    flag_alpha: float | None = None  # temperature factor of the ambiguity check (None: the estimator's temper)
    oracle_start: bool = False  # ablation: register every shot from the ground truth alone (module docstring)
    oracle_basin: bool = False  # ablation: the pipeline's finest stage alone, from the ground truth (module docstring)


def local_fine_config(cfg: RegConfig) -> RegConfig:
    """The registration's own finest stage alone: one start, no search or hop, Adam at the finest scale with
    that stage's step sizes and trust radii (the pipeline scales both by coarsest / current scale), then the
    usual tempered MAP polish. From the ground truth it returns the local optimum of the truth's basin."""
    ls = cfg.scales[0] / cfg.scales[-1]
    return replace(cfg, scales=(cfg.scales[-1],), n_starts=1, search_cycles=0, search_starts="none", body_hop=False,
                   lr_rot=cfg.lr_rot * ls, lr_trans=cfg.lr_trans * ls, trust_trans_mm=cfg.trust_trans_mm * ls,
                   trust_rot_deg=cfg.trust_rot_deg * ls)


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
    view_rt: Callable | None = None  # list of views -> (V, 4, 4) camera-to-world; default: C-arm angle pairs
    view_angle: Callable | None = None  # (view, view) -> angle between the beams (deg); default: C-arm angle pairs
    sequence: list | None = None  # policy "sequence": acquire exactly these views in order (e.g. PolyPose's published pairs)

    def rt(self, views: list) -> torch.Tensor:
        if self.view_rt is not None:
            return self.view_rt(list(views)).to(self.r32.device, f64)
        return torch.from_numpy(candidate_rt_inv(list(views), self.isocenter, self.sid)).to(self.r32.device)

    def min_angle(self, v, acquired: list) -> float:
        f = self.view_angle or view_angle_deg
        return min(f(v, a) for a in acquired) if acquired else 180.0


@dataclass
class ShotResult:
    T: torch.Tensor  # (K, 4, 4) estimate after this shot
    C: dict  # view -> estimated camera correction (untracked; empty when tracked)
    state: PosteriorState
    row: dict  # logged fields of the shot (no policy-specific fields)
    seconds: float  # compute time when it was first evaluated


class PathCache:
    """Per-case cache keyed by the ordered tuple of acquired views (see the module docstring)."""

    def __init__(self) -> None:
        self.shots: dict[tuple, ShotResult] = {}
        self.hv: dict[tuple, torch.Tensor] = {}
        self.hits = 0
        self.misses = 0


def norm_view(v):
    return (float(v[0]), float(v[1])) if isinstance(v, (tuple, list)) else int(v)


def path_key(acquired: list) -> tuple:
    return tuple(norm_view(v) for v in acquired)


def _path_seed(base: int, key: tuple) -> int:
    return (zlib.crc32(repr(key).encode()) + 1_000_003 * base) % 2**31


def start_diagnostics(info: dict, prior, targets_ref: list[torch.Tensor], T_final: torch.Tensor | None = None) -> dict:
    """Wrong-basin diagnostics of a registration: each start's final 128 px data loss, negative log prior
    and per-body mean TRE to the selected start (pre-polish poses). With select = "map_polished" and the
    final estimate T_final: every polished start's data loss and prior (float32, finest scale) and its
    per-body distance to the final estimate; with the per-body global search, each alternative as
    [body, data loss, prior, distance to the final estimate]; and the final estimate's own data loss and
    prior on the same renderer (`final_data`, `final_prior`), so alternatives compare with the final
    estimate even when the global search moved a body after the start selection. {} if not available."""
    sp, best = info.get("start_poses"), info.get("best_start")
    if sp is None or best is None or info.get("starts") is None:
        return {}
    dev = targets_ref[0].device
    K = len(targets_ref)
    out = {"start_losses": [float(s["loss"]) for s in info["starts"]],
           "start_prior": [float(prior.neg_log(sp[j].to(dev))) for j in range(len(sp))],
           "start_dist": [[float(pose_tre(sp[j][k].to(dev), sp[best][k].to(dev), targets_ref[k]).mean()) for k in range(K)]
                          for j in range(len(sp))],
           "best_start": int(best)}
    if info.get("polished_start_poses") is not None and T_final is not None and info.get("final_f32") is not None:
        tu = float(info["polish"]["tau"])
        Tf = T_final.to(dev, f64)
        pp = info["polished_start_poses"]
        out.update({"final_data": info["final_f32"]["data"], "final_prior": info["final_f32"]["prior"],
                    "polished_data_loss": info["polished_start_data_loss"],
                    "polished_prior": [o - d / tu for o, d in zip(info["polished_start_objectives"], info["polished_start_data_loss"])],
                    "polished_dist": [[float(pose_tre(pp[j][k].to(dev), Tf[k], targets_ref[k]).mean()) for k in range(K)]
                                      for j in range(len(pp))]})
        if info.get("hop"):
            out.update({"hop_alts": [[a["body"], a["data"], a["prior"], float(pose_tre(a["pose"].to(dev), Tf[a["body"]], targets_ref[a["body"]]).mean())]
                                     for a in info["hop"]["alternatives"]],
                        "hop_accepted": info["hop"]["accepted"], "hop_seconds": info["hop"]["seconds"]})
    return out


def ambiguous_bodies(diag: dict, tau_est: float, alpha: float, min_mm: float, nats: float) -> tuple[list[bool], list[float]]:
    """Per body: is there an alternative optimum of it (a polished start, or a per-body global-search
    alternative) >= min_mm (mean TRE) from the final estimate whose calibrated objective is within `nats`
    of the final estimate's? Calibrated objective = data loss / (alpha tau_est) + prior: the Gibbs
    posterior whose data term has the calibrated score covariance alpha V (V = tau_est H in the efficient
    case), so exp(-difference) is the ratio of the two optima's posterior densities. All objectives are
    on the same renderer and scale (`start_diagnostics`). Returns the flags and, per body, the smallest
    difference over distant optima (inf if none); ([], []) without the needed diagnostics."""
    D, Pr, dist = diag.get("polished_data_loss"), diag.get("polished_prior"), diag.get("polished_dist")
    if D is None or Pr is None or dist is None or diag.get("final_data") is None:
        return [], []
    Df, Pf = diag["final_data"], diag["final_prior"]
    K = len(dist[0])
    gap = [float("inf")] * K
    cands = [(k, D[j], Pr[j], dist[j][k]) for j in range(len(D)) for k in range(K)] + [tuple(a) for a in diag.get("hop_alts", [])]
    for k, d, p, d_mm in cands:
        if d_mm >= min_mm:
            gap[int(k)] = min(gap[int(k)], (d - Df) / (alpha * tau_est) + (p - Pf))
    return [g < nats for g in gap], gap


def footprint_correlation(r: MultiBodyRenderer, rt: torch.Tensor, T: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                          rel_thresh: float = 0.05, dilate: int = 2) -> list[float]:
    """Per body: gradient correlation sum(gx . gy) / sqrt(sum |gx|^2 sum |gy|^2) between the render x and
    the measurement y (both (V, H, W), globally standardized per view) inside the body's projected
    footprint (its own render > rel_thresh x its max, dilated by `dilate` px), pooled over views.
    NaN when the body has no footprint on any view."""
    gx = sobel(global_standardize(x[:, None].to(f64)))
    gy = sobel(global_standardize(y[:, None].to(f64)))
    out = []
    with torch.no_grad():
        for k in range(r.n_bodies):
            f = r.render_fragment(k, rt, T[k]).to(f64)  # (V, 1, H, W)
            m = (f > rel_thresh * f.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)).to(f64)
            if dilate > 0:
                m = F.max_pool2d(m, 2 * dilate + 1, stride=1, padding=dilate)
            num = float((m * (gx * gy).sum(1, keepdim=True)).sum())
            den = float((m * (gx**2).sum(1, keepdim=True)).sum() * (m * (gy**2).sum(1, keepdim=True)).sum()) ** 0.5
            out.append(num / den if den > 0 else float("nan"))
    return out


def evaluate_shot(ctx: TrajectoryContext, cfg: LoopConfig, acquired: list, T_warm: torch.Tensor, C_prev: dict) -> ShotResult:
    """Register all acquired views (warm start T_warm, cameras C_prev), posterior, bounds, diagnostics."""
    t_start = time.perf_counter()
    K = T_warm.shape[0]
    dev = ctx.r32.device
    sizes = list(ctx.reg_cfg.scales)
    key = path_key(acquired)
    t0 = time.perf_counter()
    pyrs = [ctx.measure.pyramid(v) for v in acquired]
    pyr = {s: torch.cat([p[s] for p in pyrs]).to(dev) for s in sizes}
    rt_plan = ctx.rt(list(key))
    C_true = None
    if ctx.execution is not None:
        C_true = torch.stack([torch.as_tensor(ctx.execution(v), dtype=f64, device=dev) for v in key])
    ctx.r32.set_intrinsics(ctx.intr_full.resized(sizes[-1]))
    extra: dict = {}
    C_new: dict = {}
    reg_cfg, T_init, inits = ctx.reg_cfg, T_warm, ([ctx.T_start] if cfg.restart_from_prior else None)
    if cfg.oracle_start or cfg.oracle_basin:
        if not cfg.tracked:
            raise ValueError("oracle_start / oracle_basin are implemented for the tracked setting only")
        reg_cfg, T_init, inits = replace(ctx.reg_cfg, n_starts=1, body_hop=False), ctx.T_gt.to(T_warm), None
        if cfg.oracle_basin:
            reg_cfg = local_fine_config(ctx.reg_cfg)
    if cfg.tracked:
        rt = rt_plan if C_true is None else invert_rigid(C_true) @ rt_plan  # the executed pose is known
        T, info = register(ctx.r32, ctx.intr_full, rt, pyr, T_init, ctx.loss, reg_cfg, ctx.targets_ref, r_polish=ctx.r64, prior=ctx.prior,
                           extra_inits=inits)
    else:
        I4 = torch.eye(4, dtype=f64, device=dev)
        C0 = torch.stack([C_prev.get(v, I4) for v in key])
        T, C, info = register_untracked(ctx.r32, ctx.intr_full, rt_plan, pyr, T_warm, C0, ctx.loss, ctx.reg_cfg, ctx.targets_ref,
                                        ctx.cam_prior, r_polish=ctx.r64, prior=ctx.prior, rounds=cfg.untracked_rounds,
                                        extra_inits=[ctx.T_start] if cfg.restart_from_prior else None, region=cfg.camera_region)
        C_new = {v: C[i] for i, v in enumerate(key)}
        rt = corrected(rt_plan, C)
        extra["cam_maha"] = ctx.cam_prior.mahalanobis(camera_params(C, ctx.cam_prior.pivot.to(dev))).tolist()
        if C_true is not None:  # estimated vs executed camera, as a scene motion about the pivot
            d = camera_params(C @ invert_rigid(C_true), ctx.cam_prior.pivot.to(dev))
            extra.update({"cam_rot_err_deg": torch.rad2deg(d[:, :3].norm(dim=1)).tolist(), "cam_trans_err_mm": d[:, 3:].norm(dim=1).tolist()})
    t_reg = time.perf_counter() - t0
    extra.update(start_diagnostics(info, ctx.prior, ctx.targets_ref, T))
    t0 = time.perf_counter()
    tau = info["polish"]["tau"]  # the estimator's (tempered) temperature
    temper = float(info["polish"].get("temper", 1.0))
    tau_est = tau / temper  # the residual's own: the calibrated posterior's temperature is alpha x tau_est
    with torch.no_grad():
        x = ctx.r64(rt, T)[:, 0]
    y = pyr[sizes[-1]][:, 0]
    maha = ctx.prior.mahalanobis(T).tolist()
    plausible = max(maha) <= cfg.maha_threshold
    amb, gap = ambiguous_bodies(extra, tau_est, cfg.flag_alpha if cfg.flag_alpha is not None else temper, cfg.ambiguity_mm,
                                cfg.ambiguity_nats)
    flagged = [k for k in range(K) if maha[k] > cfg.maha_threshold or (amb and amb[k])]
    cam_implausible = cfg.camera_region is not None and max(extra.get("cam_maha", [0.0])) > cfg.maha_threshold
    if cam_implausible:  # an implausible camera (same rule as a body) leaves every body's pose in doubt
        flagged = list(range(K))
        plausible = False
    extra.update({"ambiguous": amb, "ambiguity_gap": gap, "flagged": flagged, "cam_implausible": cam_implausible})
    cam = None if cfg.tracked else ctx.cam_prior
    state = posterior_state(ctx.r32, x, y, rt, T, ctx.loss, ctx.prior, tau, cfg.alpha, ctx.targets_ref, cam_prior=cam,
                            unregistered=flagged if cfg.flag_unregistered else None, temper=temper)
    Sig = state.body_covariance()
    gen = torch.Generator().manual_seed(_path_seed(cfg.mc_seed, key))
    b = tre_bounds(Sig, state.targets, state.pivots, n_mc=cfg.n_mc, generator=gen)
    if cfg.flag_unregistered and flagged:  # also the local bounds (no flags), for the predictor's own coverage
        st0 = posterior_state(ctx.r32, x, y, rt, T, ctx.loss, ctx.prior, tau, cfg.alpha, ctx.targets_ref, cam_prior=cam, temper=temper)
        b0 = tre_bounds(st0.body_covariance(), st0.targets, st0.pivots, n_mc=cfg.n_mc,
                        generator=torch.Generator().manual_seed(_path_seed(cfg.mc_seed, key)))
        extra.update({"bound_local": b0["bound"], "case_bound_local": b0["case_bound"]})
    else:
        extra.update({"bound_local": b["bound"], "case_bound_local": b["case_bound"]})
    certified = b["case_bound"] <= cfg.threshold_mm and plausible and not flagged
    true = [float(pose_tre(T[k], ctx.T_gt[k], ctx.targets_ref[k]).mean()) for k in range(K)]
    # sequential stability: how far each body moved when the newest view was added (mean TRE between the
    # previous shot's estimate, the warm start, and this one), and the estimate itself
    extra["shift_from_previous"] = [float(pose_tre(T[k], T_warm[k].to(T), ctx.targets_ref[k]).mean()) for k in range(K)]
    extra["poses"] = T.cpu().numpy().round(6).tolist()
    # depth sanity: largest translation uncertainty of each body vs the first view's ray through it
    src = rt[0, :3, 3]
    weak = []
    for k in range(K):
        _, U = torch.linalg.eigh(Sig[6 * k + 3 : 6 * k + 6, 6 * k + 3 : 6 * k + 6])
        ray = state.pivots[k] - src
        weak.append(float(torch.rad2deg(torch.arccos(((U[:, -1] @ ray).abs() / ray.norm()).clamp(max=1.0)))))
    extra["fp_corr"] = footprint_correlation(ctx.r32, rt, T, x, y)
    t_post = time.perf_counter() - t0
    row = {"shot": len(key), "view": key[-1], "views": [list(v) if isinstance(v, tuple) else v for v in key], "true_mtre": true, "true_max": max(true),
           "bound": b["bound"], "case_bound": b["case_bound"], "pred_rms": b["rms_tre"], "maha": maha,
           "plausible": plausible, "certified": certified, "tau": tau, "tau_est": tau_est, "rel_var": state.rel_var,
           "pred_rms_max": max(b["rms_tre"]), "weak_dir_angle_to_first_ray_deg": weak,
           "reg_seconds": t_reg, "post_seconds": t_post, **extra}
    torch.cuda.empty_cache()
    return ShotResult(T, C_new, state, row, time.perf_counter() - t_start)


def all_candidate_hessians(ctx: TrajectoryContext, cfg: LoopConfig, res: ShotResult) -> torch.Tensor:
    """(N, 6K, 6K) candidate Hessians for every view in cfg.candidates at the shot's estimate."""
    rt_c = ctx.rt(cfg.candidates)
    cam = None if cfg.tracked else ctx.cam_prior
    return candidate_hessians(ctx.r32, rt_c, res.T, ctx.loss, res.state.rel_var, cam_prior=cam, tau=res.state.tau)


def separated_views(remaining: list, min_angle: Callable, min_sep: float) -> tuple[list, float]:
    """The views at least `min_sep` deg from every acquired view (`min_angle(v)`), for the gradient
    policy. When no view is (clustered real views, e.g. DeepFluoro after a few shots), the threshold
    is halved until one is, and 0 (all remaining views) below 0.5 deg. Returns (views, threshold)."""
    sep = [min_angle(v) for v in remaining]
    thr = float(min_sep)
    while thr >= 0.5 and not any(s >= thr for s in sep):
        thr /= 2.0
    if thr < 0.5:
        thr = 0.0
    return [v for v, s in zip(remaining, sep) if s >= thr], thr


def choose(policy: str, res: ShotResult, ctx: TrajectoryContext, cfg: LoopConfig, acquired: list, rng: np.random.Generator,
           shot: int, hv_all: Callable[[], torch.Tensor] | None = None) -> tuple[tuple[float, float] | None, dict]:
    """Next view (None: the policy has no further view) and selection info. `hv_all()` returns the
    candidate Hessians of all of cfg.candidates (cached by the caller); computed here when None."""
    idx = [i for i, v in enumerate(cfg.candidates) if norm_view(v) not in set(path_key(acquired))]
    remaining = [cfg.candidates[i] for i in idx]
    if policy == "fixed":
        return (FIXED_PROTOCOL[shot][1] if shot < len(FIXED_PROTOCOL) else None), {}
    if policy == "sequence":  # first view = ctx.sequence[0] (set cfg.first_view accordingly)
        return (ctx.sequence[shot] if ctx.sequence is not None and shot < len(ctx.sequence) else None), {}
    if policy == "random":
        return remaining[int(rng.integers(len(remaining)))], {}
    if policy == "max_angle":
        sep = np.array([ctx.min_angle(v, acquired) for v in remaining])
        return remaining[int(np.argmax(sep))], {"min_angle": float(sep.max())}
    T = res.T
    if policy == "gradient":
        ok, thr = separated_views(remaining, lambda v: ctx.min_angle(v, acquired), cfg.min_sep_gradient)
        rt_c = ctx.rt(ok)
        with torch.no_grad():
            sc = []
            for i in range(0, len(ok), 64):
                x = ctx.r32(rt_c[i : i + 64], T)
                x = (x - x.mean((-2, -1), keepdim=True)) / x.std((-2, -1), keepdim=True)
                sc.append(sobel(x).norm(dim=1).mean((-2, -1)))  # (B, 2, H, W) -> (B,)
            sc = torch.cat(sc)
        return ok[int(torch.argmax(sc))], {"score": float(sc.max()), "min_sep_used": thr}
    if policy in INFO_POLICIES:
        Hall = hv_all() if hv_all is not None else all_candidate_hessians(ctx, cfg, res)
        Hv = Hall[torch.as_tensor(idx, device=Hall.device)]
        Sig = predicted_covariances(res.state, Hv)
        crit = criteria(Sig, res.state, Hv)
        j = int(torch.argmin(crit[policy]))
        return remaining[j], {"criterion": float(crit[policy][j]), "pred_minimax": float(crit["minimax"][j])}
    raise ValueError(policy)


def run_trajectory(ctx: TrajectoryContext, cfg: LoopConfig, policy: str, rng: np.random.Generator,
                   log: Callable[[dict], None] | None = None, cache: PathCache | None = None) -> list[dict]:
    cache = cache if cache is not None else PathCache()
    acquired = [cfg.first_view]
    T = ctx.T_start.clone()
    C_prev: dict = {}
    rows = []
    for shot in range(1, cfg.budget + 1):
        key = path_key(acquired)
        hit = key in cache.shots
        if hit:
            res = cache.shots[key]
            cache.hits += 1
        else:
            res = evaluate_shot(ctx, cfg, acquired, T, C_prev)
            cache.shots[key] = res
            cache.misses += 1
        T, C_prev = res.T, res.C
        row = dict(res.row)
        row["cached"] = hit
        if shot < cfg.budget:
            t0 = time.perf_counter()

            def hv_all(key=key, res=res):
                if key not in cache.hv:
                    cache.hv[key] = all_candidate_hessians(ctx, cfg, res)
                    torch.cuda.empty_cache()
                return cache.hv[key]

            nxt, sel = choose(policy, res, ctx, cfg, acquired, rng, shot, hv_all)
            row.update({"plan_seconds": time.perf_counter() - t0, "next_view": nxt, **{f"sel_{k}": v for k, v in sel.items()}})
        rows.append(row)
        if log:
            log(row)
        if shot >= cfg.budget or row.get("next_view") is None:
            break
        acquired.append(norm_view(row["next_view"]))
    return rows
