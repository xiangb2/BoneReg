"""Multi-body 2D/3D registration (brief Section 5.3).

Loss: sum over views of (1 - similarity(R_v, y_v)) with the background (anchor, static bodies, soft
tissue) fixed and known (tracked C-arm). Poses are world transforms T_k (K, 4, 4); every stage
optimizes a perturbation xi (K, 6) = (omega rad, t mm) about the current poses, pivoting about each
body's current centroid (x1nbv.reg.pose, x1nbv.fisher.jacobian.body_poses).

- `refine_newton` (M3): quasi-Newton from a given metric with Armijo backtracking, run to a zero
  gradient. Used as the final "polish" so that the estimate is the loss's stationary point, which the
  covariance predictions (x1nbv.fisher) describe.
- `refine_lbfgs` (M3): L-BFGS reference (stops early in flat valleys).
- `adam_stage` + `register` (M4): coarse to fine over `RegConfig.scales` with Adam (brief: lr 1e-2 rad
  and 1 mm, reduce-on-plateau by 0.1, at most 2 reductions), multi-start (the initial pose plus
  perturbations along the weakest directions of the loss's Gauss-Newton Hessian at the start,
  measured in TRE: generalized eigenvectors of (H, M) with M the mean-squared-TRE metric), keep the
  start with the lowest final loss, then polish with `refine_newton` in float64. Optional
  (`search_cycles`): at the coarsest scale, before Adam, an exhaustive grid search of each body's
  translation with the others fixed (`translation_search`; most visible body first), which extends
  the capture range of small bodies whose start does not overlap their true projection. With
  `search_starts="alternate"` the starts alternate between the pipeline without and with the search
  (start 0: initial pose, no search; start 1: initial pose, search; then the perturbed starts), and the
  lowest loss at the finest scale decides: at 32 px a piece of a few cm^3 spans 1-2 pixels, and with
  a simulator that differs from the renderer (DeepDRR) the coarse loss can prefer moving it away
  (seen in M4), while the 128 px loss prefers the truth. Each Adam stage also has a per-body trust
  region (see `adam_stage`).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import torch

from ..fisher.fisher import flat, loss_hessian
from ..fisher.jacobian import body_poses, current_pivots, jacobian_fd
from ..fisher.tre import pose_tre, tre_metric
from ..geometry import Intrinsics, apply
from ..render.multibody import MultiBodyRenderer
from .pose import fragment_poses
from .prior import PosePrior

f64 = torch.float64


def multibody_image(r: MultiBodyRenderer, rt_inv: torch.Tensor, xi: torch.Tensor, base: torch.Tensor | None, bg: torch.Tensor) -> torch.Tensor:
    """Background (pre-rendered) plus every body at perturbation xi (K, 6): (V, 1, H, W)."""
    poses = body_poses(r, xi, base)
    img = bg
    for k in range(r.n_bodies):
        img = img + r.render_fragment(k, rt_inv, poses[k])
    return img


def loss_and_gradient(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    xi: torch.Tensor,
    base: torch.Tensor | None,
    bg: torch.Tensor,
    loss: torch.nn.Module,
    targets: torch.Tensor,
    data_scale: float = 1.0,
    view_chunk: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """data_scale * sum_v (1 - similarity) and its gradient (K, 6), computed body by body (and in chunks
    of `view_chunk` views).

    dL/dxi_k = <dL/dimage, dR_k/dxi_k>: the loss gradient with respect to the image is taken once,
    then each body's render is differentiated on its own, so only one body's graph is alive at a time
    (a joint float64 torch-backend graph of K bodies x V views needs several GB; same gradient).
    """
    K = r.n_bodies
    dev = r.device
    with torch.no_grad():
        poses = body_poses(r, xi, base)
        img = bg + sum(r.render_fragment(k, rt_inv, poses[k]) for k in range(K))
    img = img.detach().requires_grad_(True)
    L = data_scale * (1.0 - loss(img, targets)).sum().double()
    (g_img,) = torch.autograd.grad(L, img)
    c_now = current_pivots(r, base)
    base64 = None if base is None else base.to(dev, torch.float64)
    g = torch.zeros(K, 6, dtype=torch.float64, device=dev)
    V = rt_inv.shape[0]
    for k in range(K):
        for v0 in range(0, V, view_chunk):  # also chunk the views: one body x 6 views of float64 graph is GBs
            vk = xi[k : k + 1].detach().clone().requires_grad_(True)
            Pk = fragment_poses(vk, c_now[k : k + 1], None if base64 is None else base64[k : k + 1])[0]
            s = (r.render_fragment(k, rt_inv[v0 : v0 + view_chunk], Pk) * g_img[v0 : v0 + view_chunk]).sum()
            (gk,) = torch.autograd.grad(s, vk)
            g[k] += gk[0]
    return L.detach(), g


def refine_newton(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    targets: torch.Tensor,
    loss: torch.nn.Module,
    metric: torch.Tensor,
    base: torch.Tensor | None = None,
    xi0: torch.Tensor | None = None,
    max_iter: int = 100,
    tol_step: float = 1e-7,
    rot_scale: float = 50.0,
    bfgs: bool = True,
    data_scale: float = 1.0,
    prior: PosePrior | None = None,
) -> tuple[torch.Tensor, dict]:
    """Local minimization by iterations xi <- xi - t B^{-1} grad L, B starting at `metric` (p x p).

    L = data_scale * sum_v (1 - similarity) [+ prior.neg_log(poses)] (MAP when a prior is given;
    data_scale = 1 / tau, the loss temperature). With a positive definite B and an Armijo
    backtracking line search the iterates converge to a stationary point of L, which does not
    depend on B; B only sets the convergence rate (pass the Hessian of L, prior included). With
    `bfgs`, B gets BFGS updates (skipped unless the curvature condition holds), otherwise it stays
    fixed. Stops when the step, with rotations scaled by `rot_scale` mm, is below `tol_step` mm.
    Returns xi (K, 6) float64 and convergence info (`loss` = L; `data_loss` = sum_v (1 - similarity)).
    """
    dev = r.device
    rt_inv = rt_inv.to(dev, torch.float64)
    targets = targets.to(dev, r.dtype)
    K = r.n_bodies
    xi = torch.zeros(K, 6, dtype=torch.float64, device=dev) if xi0 is None else xi0.to(dev, torch.float64).clone()
    scale = torch.tensor([rot_scale] * 3 + [1.0] * 3, dtype=torch.float64, device=dev).repeat(K)
    B = metric.to(dev, torch.float64).clone()
    prior = prior.to(dev) if prior is not None else None
    with torch.no_grad():
        bg = r.render_background(rt_inv)

    def data(v):
        return (1.0 - loss(multibody_image(r, rt_inv, v, base, bg), targets)).sum().double()

    def value(v):
        out = data_scale * data(v)
        if prior is not None:
            out = out + prior.neg_log(body_poses(r, v, base))
        return out

    def value_grad(v):
        L, g = loss_and_gradient(r, rt_inv, v, base, bg, loss, targets, data_scale)
        if prior is not None:
            vv = v.clone().requires_grad_(True)
            Lp = prior.neg_log(body_poses(r, vv, base))
            (gp,) = torch.autograd.grad(Lp, vv)
            g, L = g + gp, L + Lp.detach()
        return L, g.flatten()

    L, g = value_grad(xi)
    n_eval, it, step_norm, n_updates = 1, 0, float("inf"), 0
    for it in range(1, max_iter + 1):
        d = -torch.linalg.solve(B, g)
        slope = float(g @ d)
        if slope >= 0:  # B lost positive definiteness numerically: restart from the metric
            B = metric.to(dev, torch.float64).clone()
            d = -torch.linalg.solve(B, g)
            slope = float(g @ d)
        t = 1.0
        with torch.no_grad():
            for _ in range(30):
                L_new = value(xi + t * d.reshape(K, 6))
                n_eval += 1
                if float(L_new) <= float(L) + 1e-4 * t * slope:
                    break
                t *= 0.5
        s = t * d
        xi = xi + s.reshape(K, 6)
        step_norm = float((s * scale).norm())
        L, g_new = value_grad(xi)
        n_eval += 1
        y = g_new - g
        g = g_new
        if bfgs and float(y @ s) > 1e-12 * float(y.norm() * s.norm()):
            Bs = B @ s
            B = B - torch.outer(Bs, Bs) / float(s @ Bs) + torch.outer(y, y) / float(y @ s)
            n_updates += 1
        if step_norm < tol_step:
            break
    with torch.no_grad():
        data_loss = float(data(xi))
    return xi.detach(), {"loss": float(L), "data_loss": data_loss, "n_iter": it, "n_eval": n_eval, "last_step_mm": step_norm,
                         "grad_inf": float((g / scale).abs().max()), "n_bfgs_updates": n_updates}


def refine_lbfgs(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    targets: torch.Tensor,
    loss: torch.nn.Module,
    base: torch.Tensor | None = None,
    xi0: torch.Tensor | None = None,
    rot_scale: float = 50.0,
    max_iter: int = 300,
    tol_grad: float = 1e-9,
    tol_change: float = 1e-14,
    history: int = 20,
) -> tuple[torch.Tensor, dict]:
    """Local minimization with L-BFGS (strong Wolfe line search) from xi0 (default 0).

    Rotations are optimized as omega * rot_scale (mm at a 50 mm lever arm) so both blocks have
    comparable scales. Returns xi (K, 6) float64 and convergence info.
    """
    dev = r.device
    rt_inv = rt_inv.to(dev, torch.float64)
    targets = targets.to(dev, r.dtype)
    K = r.n_bodies
    scale = torch.tensor([rot_scale] * 3 + [1.0] * 3, dtype=torch.float64, device=dev)
    xi0 = torch.zeros(K, 6, dtype=torch.float64, device=dev) if xi0 is None else xi0.to(dev, torch.float64)
    z = (xi0 * scale).clone().requires_grad_(True)
    with torch.no_grad():
        bg = r.render_background(rt_inv)
    n_eval = 0

    def objective():
        img = multibody_image(r, rt_inv, z / scale, base, bg)
        return (1.0 - loss(img, targets)).sum()

    def closure():
        nonlocal n_eval
        n_eval += 1
        opt.zero_grad()
        L = objective()
        L.backward()
        return L

    opt = torch.optim.LBFGS(
        [z],
        lr=1.0,
        max_iter=max_iter,
        max_eval=int(max_iter * 1.5),
        tolerance_grad=tol_grad,
        tolerance_change=tol_change,
        history_size=history,
        line_search_fn="strong_wolfe",
    )
    opt.step(closure)
    z.grad = None
    L = objective()
    L.backward()
    info = {
        "loss": float(L.detach()),
        "grad_inf": float(z.grad.abs().max()),
        "n_eval": n_eval,
        "n_iter": int(opt.state[opt._params[0]]["n_iter"]),
    }
    return (z / scale).detach(), info


# ----------------------------------------------------------------------------------------------
# M4: coarse-to-fine, multi-start registration
# ----------------------------------------------------------------------------------------------


@dataclass
class RegConfig:
    scales: tuple[int, ...] = (32, 64, 128)  # working resolutions (px), coarse to fine
    lr_rot: float = 1e-2  # Adam step size for rotations (rad)
    lr_trans: float = 1.0  # Adam step size for translations (mm)
    max_iter: int = 300  # Adam iterations per scale (upper bound)
    patience: int = 10  # iterations without relative improvement > rel_tol before a plateau
    factor: float = 0.1  # learning-rate reduction at a plateau
    max_plateaus: int = 2  # the stage stops at the plateau after this many reductions
    rel_tol: float = 1e-4
    n_starts: int = 4
    start_rms_mm: float = 5.0  # RMS TRE (mean over bodies of msTRE, square-rooted) of each start offset
    polish: bool = True
    polish_tol_mm: float = 1e-4
    polish_max_iter: int = 100
    rot_scale: float = 50.0
    search_cycles: int = 2  # per-body translation grid search cycles at the coarsest scale (0 = off)
    search_starts: str = "alternate"  # which starts search: "alternate" (odd starts), "all", "none"
    search_half_mm: float = 30.0  # grid half-width per axis (world axes, about the body's current pose)
    search_step_mm: float = 5.0
    search_chunk: int = 256  # candidates per batched render at 3 views (scaled by 3 / V)
    trust_trans_mm: float = 20.0  # per-body Adam trust radius at the coarsest scale (x coarsest/current); 0 = off
    obs_ratio: float = 1e-2  # search skips translation axes whose information < obs_ratio x the body's largest
    trust_rot_deg: float = 30.0
    select: str = "data"  # start selection: "data" (lowest 128 px data loss), "map" (lowest MAP objective; needs a prior),
    # "map_polished" (polish every start with a common tau, keep the lowest polished MAP objective)
    coarse_prior: bool = False  # MAP in every stage (search and Adam): data + tau_s * prior, tau_s re-estimated per stage
    body_hop: bool = False  # after the starts: per-body global MAP translation search with local refinement (`body_hop`)
    temper: float = 1.0  # estimator temperature = temper x the residual tau (calibrated Gibbs posterior; see `register`)
    hop_scale: int = 64  # resolution of the per-body grid search
    hop_top: int = 2  # alternatives refined per body
    hop_min_sep_mm: float = 7.5  # alternatives at least this far from the current pose and from each other
    hop_iter: int = 60  # Adam iterations per scale for refining an alternative (body alone)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["scales"] = list(self.scales)
        return d


def adam_stage(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    y: torch.Tensor,
    loss: torch.nn.Module,
    base: torch.Tensor,
    cfg: RegConfig,
    bg: torch.Tensor,
    lr_scale: float = 1.0,
    prior: PosePrior | None = None,
    prior_weight: float = 0.0,
    free: list[int] | None = None,
    max_iter: int | None = None,
) -> tuple[torch.Tensor, dict]:
    """Adam on xi about `base` (K, 4, 4) at the renderer's current resolution (only the bodies in
    `free` move when given; `max_iter` overrides cfg.max_iter).

    Objective: sum_v (1 - similarity) [+ prior_weight * prior.neg_log(poses)] (MAP with the loss
    temperature prior_weight = tau; Adam's step sizes do not depend on the overall scale). The stage
    info reports the objective (`loss`) and its data part (`data_loss`) at the best iterate.

    Step sizes are cfg.lr_rot and cfg.lr_trans times `lr_scale` (`register` passes coarsest scale /
    current scale, so every scale starts with the same step in pixels). Plateau rule as torch's
    ReduceLROnPlateau (relative threshold): an iteration improves if its loss is below
    best * (1 - rel_tol); after `patience` iterations without improvement the step sizes are
    multiplied by `factor`; the stage stops at the plateau after `max_plateaus` reductions or after
    `max_iter` iterations. Returns the pose of the lowest loss seen and the stage info.

    Trust region (cfg.trust_trans_mm > 0): after every step each body's rotation and translation
    about `base` are projected back into balls of radius trust_rot_deg and trust_trans_mm (times
    `lr_scale`). Adam normalizes each parameter by its own gradient size, so a small body with weak
    gradients moves as fast as a large one (about lr per iteration) and can drift off the detector
    over a few hundred iterations (seen on an 8.5 cm^3 piece with DeepDRR images); each stage is a
    local refinement, and large moves come from the translation search.
    """
    dev = r.device
    K = r.n_bodies
    zr = torch.zeros(K, 3, dtype=f64, device=dev, requires_grad=True)
    zt = torch.zeros(K, 3, dtype=f64, device=dev, requires_grad=True)
    opt = torch.optim.Adam([{"params": [zr], "lr": cfg.lr_rot * lr_scale}, {"params": [zt], "lr": cfg.lr_trans * lr_scale}])
    best, best_xi, best_data = math.inf, torch.zeros(K, 6, dtype=f64, device=dev), math.inf
    ref, bad, n_plateau, it = math.inf, 0, 0, 0
    use_prior = prior is not None and prior_weight > 0
    prior = prior.to(dev) if use_prior else None
    fixed = None
    if free is not None:
        fixed = torch.ones(K, dtype=torch.bool, device=dev)
        fixed[list(free)] = False
    t0 = time.perf_counter()
    for it in range(1, (cfg.max_iter if max_iter is None else max_iter) + 1):
        opt.zero_grad()
        xi = torch.cat([zr, zt], 1)
        Ld = (1.0 - loss(multibody_image(r, rt_inv, xi, base, bg), y)).sum()
        L = Ld + prior_weight * prior.neg_log(body_poses(r, xi, base)).to(Ld) if use_prior else Ld
        Lf = float(L.detach())
        if Lf < best:
            best, best_xi, best_data = Lf, xi.detach().clone(), float(Ld.detach())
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
        if fixed is not None:
            zr.grad[fixed] = 0.0
            zt.grad[fixed] = 0.0
        opt.step()
        if cfg.trust_trans_mm > 0:  # trust region: project each body's step back into the ball
            with torch.no_grad():
                for z, R in ((zr, math.radians(cfg.trust_rot_deg) * lr_scale), (zt, cfg.trust_trans_mm * lr_scale)):
                    n = z.norm(dim=1, keepdim=True)
                    z.mul_(torch.clamp(R / n.clamp(min=1e-12), max=1.0))
    with torch.no_grad():
        T = body_poses(r, best_xi, base)
        at_bound = int(((best_xi[:, 3:].norm(dim=1) >= 0.999 * cfg.trust_trans_mm * lr_scale)
                        | (best_xi[:, :3].norm(dim=1) >= 0.999 * math.radians(cfg.trust_rot_deg) * lr_scale)).sum()) \
            if cfg.trust_trans_mm > 0 else 0
    return T, {"loss": best, "data_loss": best_data, "n_iter": it, "n_plateaus": n_plateau, "n_at_trust_bound": at_bound,
               "prior_weight": prior_weight if use_prior else 0.0, "seconds": time.perf_counter() - t0}


def translation_search(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    y: torch.Tensor,
    loss: torch.nn.Module,
    T: torch.Tensor,
    k: int,
    bg: torch.Tensor,
    cfg: RegConfig,
    axes: torch.Tensor | None = None,
    searched: torch.Tensor | None = None,
    prior: PosePrior | None = None,
    prior_weight: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Exhaustive search of body k's translation on a grid (including 0) with the other bodies fixed
    at T; returns T with body k moved to the grid point of lowest loss (with `prior` and
    prior_weight = tau > 0: lowest data loss + tau * body k's negative log prior; a world offset o
    adds o to the body's prior translation, x1nbv.reg.prior).

    Grid: +-search_half_mm in search_step_mm steps along the world axes, or along the columns of
    `axes` (3, 3) with only the axes flagged in `searched` (3,) bool (the others held at 0: directions
    the views do not observe, e.g. depth with a single view, are left to the prior). The offsets t move
    body k to [I, t] T_k. Each chunk renders body k at all candidates for all views in one call.
    """
    dev = r.device
    V = rt_inv.shape[0]
    n = int(round(cfg.search_half_mm / cfg.search_step_mm))
    ax = torch.arange(-n, n + 1, dtype=f64, device=dev) * cfg.search_step_mm
    zero = torch.zeros(1, dtype=f64, device=dev)
    if axes is None:
        offs = torch.cartesian_prod(ax, ax, ax)  # (N, 3), contains 0
    else:
        grids = [ax if bool(searched[i]) else zero for i in range(3)]
        offs = torch.cartesian_prod(*grids) @ axes.to(dev, f64).T
    vals = translation_values(r, rt_inv, y, loss, T, k, bg, offs, cfg.search_chunk, prior, prior_weight)
    j = int(torch.argmin(vals))
    best_val, best_off = float(vals[j]), offs[j].clone()
    T = T.clone()
    T[k, :3, 3] = T[k, :3, 3] + best_off
    return T, {"loss": best_val, "offset_mm": best_off.tolist(), "n_candidates": int(offs.shape[0])}


def translation_values(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    y: torch.Tensor,
    loss: torch.nn.Module,
    T: torch.Tensor,
    k: int,
    bg: torch.Tensor,
    offs: torch.Tensor,
    search_chunk: int = 256,
    prior: PosePrior | None = None,
    prior_weight: float = 0.0,
) -> torch.Tensor:
    """Objective (N,) of body k moved by each world offset in offs (N, 3), the other bodies at T: data
    loss summed over views [+ prior_weight * body k's negative log prior]. Body k is rendered at all
    candidates for all views per call (about search_chunk x 3 images)."""
    dev = r.device
    V = rt_inv.shape[0]
    use_prior = prior is not None and prior_weight > 0
    out = []
    with torch.no_grad():
        if use_prior:
            prior = prior.to(dev)
            th, tk = prior.delta(T)
            th_k, t_k = th[k], tk[k]
        others = bg.clone()
        for i in range(r.n_bodies):
            if i != k:
                others = others + r.render_fragment(i, rt_inv, T[i])
        chunk = max(16, search_chunk * 3 // V)
        for c0 in range(0, offs.shape[0], chunk):
            o = offs[c0 : c0 + chunk]
            B = o.shape[0]
            P = T[k].expand(B, 4, 4).clone()
            P[:, :3, 3] = P[:, :3, 3] + o
            cams = rt_inv[:, None].expand(V, B, 4, 4).reshape(V * B, 4, 4)
            poses = P[None].expand(V, B, 4, 4).reshape(V * B, 4, 4)
            img = r.render_fragment(k, cams, poses).reshape(V, B, 1, r.height, r.width) + others[:, None]
            yy = y[:, None].expand(V, B, *y.shape[1:])
            vals = (1.0 - loss(img.reshape(V * B, 1, r.height, r.width), yy.reshape(V * B, *y.shape[1:]))).reshape(V, B).sum(0)
            if use_prior:
                pk = 0.5 * (th_k**2 / prior.sigma_rot**2 + ((t_k[None] + o) ** 2).sum(-1) / prior.sigma_trans**2)
                vals = vals + prior_weight * pk.to(vals)
            out.append(vals.to(f64))
    return torch.cat(out)


def loss_temperature(r: MultiBodyRenderer, rt_inv: torch.Tensor, T: torch.Tensor, y: torch.Tensor, loss: torch.nn.Module) -> float:
    """tau at the renderer's current scale from the residual at T (spectral model; misfit included)."""
    from ..fisher.predict import data_terms, estimate_tau, residual_model

    with torch.no_grad():
        x = r(rt_inv, T)
    terms = data_terms(flat(jacobian_fd(r, rt_inv, T)), x[:, 0], residual_model(x[:, 0], y.to(r.device)[:, 0]), loss)
    return estimate_tau(terms.H, terms.V["spectral"])


def map_objective(r: MultiBodyRenderer, rt_inv: torch.Tensor, T: torch.Tensor, y: torch.Tensor, loss: torch.nn.Module, tau: float,
                  prior: PosePrior) -> tuple[float, float, float]:
    """(data / tau + prior, data, prior) at the renderer's current scale."""
    with torch.no_grad():
        x = r(rt_inv, T)
        data = float((1.0 - loss(x, y.to(x))).sum())
        pr = float(prior.neg_log(T))
    return data / tau + pr, data, pr


def body_hop(
    r: MultiBodyRenderer,
    intr_full: Intrinsics,
    rt_inv: torch.Tensor,
    pyramid: dict[int, torch.Tensor],
    T: torch.Tensor,
    loss: torch.nn.Module,
    cfg: RegConfig,
    prior: PosePrior,
    tau: float,
    targets: list[torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    """Per-body global search in the MAP objective (bodies are nearly separable in the images).

    For each body in turn (the others at the current estimate): its translation on the search grid
    (+-search_half_mm, search_step_mm, world axes) at cfg.hop_scale px, scored by the data loss + tau_s x
    prior (tau_s estimated there); the hop_top best grid points at least hop_min_sep_mm from the current
    pose and from each other are refined with the body alone free (Adam at hop_scale, then at the finest
    scale, MAP) and scored by the finest-scale MAP objective O = data / tau + prior (the registration's
    tau). Improvements are adopted best first (then the other improving bodies are re-explored). Every refined
    alternative is returned with its objective split (data, prior) and its distance (mean TRE over the
    body's targets) to the pose it was compared with, and its absolute data loss, prior and body pose
    ("pose"), so the caller can compare it with the final estimate (x1nbv.plan.loop.start_diagnostics).
    Under realistic structured noise the coarse (32 px) search confuses small fragments with noise
    blobs, while the finest-scale MAP objective ranks the true basin first (M7 failure diagnostic).
    """
    dev = r.device
    fine, sh, s0 = cfg.scales[-1], cfg.hop_scale, cfg.scales[0]
    t0 = time.perf_counter()
    n = int(round(cfg.search_half_mm / cfg.search_step_mm))
    ax = torch.arange(-n, n + 1, dtype=f64, device=dev) * cfg.search_step_mm
    offs = torch.cartesian_prod(ax, ax, ax)
    with torch.no_grad():
        r.set_intrinsics(intr_full.resized(sh))
        bg_h = r.render_background(rt_inv)
        r.set_intrinsics(intr_full.resized(fine))
        bg_f = r.render_background(rt_inv)
    y_h, y_f = pyramid[sh].to(dev, r.dtype), pyramid[fine].to(dev, r.dtype)
    O_cur, D_cur, P_cur = map_objective(r, rt_inv, T, y_f, loss, tau, prior)

    def explore(k: int, T: torch.Tensor, O_cur: float, D_cur: float, P_cur: float) -> tuple[list[dict], tuple | None]:
        """Refined alternatives of body k (others at T) and the best improving one (O, D, P, T1) or None."""
        r.set_intrinsics(intr_full.resized(sh))
        tau_h = cfg.temper * loss_temperature(r, rt_inv, T, y_h, loss)
        chunk = max(16, int(cfg.search_chunk * (s0 / sh) ** 2))  # search_chunk is sized for the coarsest scale
        vals = translation_values(r, rt_inv, y_h, loss, T, k, bg_h, offs, chunk, prior, tau_h)
        far = offs.norm(dim=1) >= cfg.hop_min_sep_mm
        order = torch.argsort(torch.where(far, vals, torch.full_like(vals, math.inf)))
        picks: list[torch.Tensor] = []
        for j in order.tolist():
            if not bool(far[j]) or len(picks) >= cfg.hop_top:
                break
            if all(float((offs[j] - q).norm()) >= cfg.hop_min_sep_mm for q in picks):
                picks.append(offs[j])
        out, best = [], None
        for o in picks:
            T1 = T.clone()
            T1[k, :3, 3] = T1[k, :3, 3] + o
            r.set_intrinsics(intr_full.resized(sh))
            T1, _ = adam_stage(r, rt_inv, y_h, loss, T1, cfg, bg_h, lr_scale=s0 / sh, prior=prior, prior_weight=tau_h, free=[k],
                               max_iter=cfg.hop_iter)
            r.set_intrinsics(intr_full.resized(fine))
            T1, _ = adam_stage(r, rt_inv, y_f, loss, T1, cfg, bg_f, lr_scale=s0 / fine, prior=prior, prior_weight=tau, free=[k],
                               max_iter=cfg.hop_iter)
            O1, D1, P1 = map_objective(r, rt_inv, T1, y_f, loss, tau, prior)
            dist = float(pose_tre(T1[k], T[k], targets[k].to(dev)).mean())
            out.append({"body": k, "offset_mm": o.tolist(), "O": O1, "data": D1, "prior": P1, "dO": O1 - O_cur,
                        "d_data": D1 - D_cur, "d_prior": P1 - P_cur, "dist_mm": dist, "pose": T1[k].cpu()})
            if O1 < O_cur and (best is None or O1 < best[0]):
                best = (O1, D1, P1, T1)
        return out, best

    # best improvement first: explore every body, adopt only the largest improvement, then re-explore
    # the bodies that also improved (a correct body may "improve" by covering a misplaced neighbour)
    alts_of: dict[int, list[dict]] = {}
    found: dict[int, tuple] = {}
    for k in range(r.n_bodies):
        alts_of[k], b = explore(k, T, O_cur, D_cur, P_cur)
        if b is not None:
            found[k] = b
    accepted, replaced = [], []
    while found:
        k = min(found, key=lambda i: found[i][0])
        O1, D1, P1, T1 = found.pop(k)
        dist = float(pose_tre(T1[k], T[k], targets[k].to(dev)).mean())
        replaced.append({"body": k, "offset_mm": None, "O": O_cur, "data": D_cur, "prior": P_cur, "dO": O_cur - O1,
                         "d_data": D_cur - D1, "d_prior": P_cur - P1, "dist_mm": dist, "replaced": True, "pose": T[k].cpu()})
        accepted.append({"body": k, "dO": O1 - O_cur, "dist_mm": dist})
        T, O_cur, D_cur, P_cur = T1, O1, D1, P1
        for i in list(found):  # re-explore with the adopted pose
            alts_of[i], b = explore(i, T, O_cur, D_cur, P_cur)
            if b is None:
                found.pop(i)
            else:
                found[i] = b
    alts = [a for k in sorted(alts_of) for a in alts_of[k]] + replaced
    r.set_intrinsics(intr_full.resized(fine))
    return T, {"alternatives": alts, "accepted": accepted, "seconds": time.perf_counter() - t0}


def observed_axes(
    r: MultiBodyRenderer, rt_inv: torch.Tensor, T: torch.Tensor, loss: torch.nn.Module, obs_ratio: float
) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
    """Per body, (axes, searched) for `translation_search`, or (None, None) when every translation axis
    is observed. Translation information = Schur complement of the body's 6 x 6 Gauss-Newton block over
    its rotations (rotations unknown); axes = its eigenvectors; an axis is searched if its eigenvalue
    is >= obs_ratio x the largest. Computed at the renderer's current resolution."""
    with torch.no_grad():
        x = r(rt_inv, T)
    H = loss_hessian(flat(jacobian_fd(r, rt_inv, T)), x[:, 0], loss).sum(0)
    out = []
    for k in range(r.n_bodies):
        B = H[6 * k : 6 * k + 6, 6 * k : 6 * k + 6]
        Hrr = B[:3, :3] + 1e-9 * torch.trace(B[:3, :3]).clamp(min=1e-30) * torch.eye(3, dtype=f64, device=H.device)
        It = B[3:, 3:] - B[3:, :3] @ torch.linalg.solve(Hrr, B[:3, 3:])
        lam, U = torch.linalg.eigh(0.5 * (It + It.T))
        searched = lam >= obs_ratio * lam.max().clamp(min=1e-30)
        out.append((None, None) if bool(searched.all()) else (U, searched))
    return out


def weakest_directions(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    base: torch.Tensor,
    loss: torch.nn.Module,
    targets: list[torch.Tensor],
    n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The n least constrained joint perturbations at `base`, measured in TRE.

    H = Gauss-Newton Hessian of the loss at the rendered image (closed form, FD Jacobian; it does not
    use the measurement), M = block-diag of each body's mean-squared-TRE metric / K, so xi^T M xi is
    the mean over bodies of the msTRE. Solves H v = lambda M v and returns (n, K, 6) directions with
    v^T M v = 1 (1 mm RMS TRE) and their eigenvalues, smallest first.
    """
    K = r.n_bodies
    with torch.no_grad():
        x = r(rt_inv, base)  # (V, 1, H, W)
    J = flat(jacobian_fd(r, rt_inv, base))
    H = loss_hessian(J, x[:, 0], loss).sum(0)
    c = current_pivots(r, base)
    M = torch.zeros_like(H)
    for k in range(K):
        q = apply(base[k], targets[k].to(H))  # targets at the base pose
        M[6 * k : 6 * k + 6, 6 * k : 6 * k + 6] = tre_metric(q, c[k]) / K
    Lc = torch.linalg.cholesky(M)
    A = torch.linalg.solve_triangular(Lc, torch.linalg.solve_triangular(Lc, H, upper=False).T, upper=False)
    lam, U = torch.linalg.eigh(0.5 * (A + A.T))
    V = torch.linalg.solve_triangular(Lc.T, U[:, :n], upper=True)  # (p, n)
    return V.T.reshape(n, K, 6), lam[:n]


def register(
    r: MultiBodyRenderer,
    intr_full: Intrinsics,
    rt_inv: torch.Tensor,
    pyramid: dict[int, torch.Tensor],
    T0: torch.Tensor,
    loss: torch.nn.Module,
    cfg: RegConfig,
    targets: list[torch.Tensor],
    r_polish: MultiBodyRenderer | None = None,
    prior: PosePrior | None = None,
    extra_inits: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Coarse-to-fine multi-start registration of every moving body; returns T_hat (K, 4, 4) float64.

    With `prior`, the final polish minimizes the MAP objective sum_v L_v / tau + prior (tau from the
    residual at the selected start, `fisher.predict.estimate_tau` with the spectral residual model):
    needed when the views leave directions unobserved (one view: depth). The coarse stages stay
    data-only unless cfg.coarse_prior (then every search and Adam stage minimizes data + tau_s x prior,
    tau_s estimated from the residual at the stage's start); the translation search skips directions
    the views do not observe (`observed_axes`). cfg.select = "map" picks the start with the lowest
    MAP objective (data loss / tau + prior) instead of the lowest data loss. cfg.temper multiplies
    every tau estimated from the residual (the loss temperature of a MAP stage, the selection, the
    polish): the estimator is then the mode of the tempered (calibrated) Gibbs posterior
    exp(-sum_v L_v / (temper tau) - prior) (Syring & Martin 2019), whose prior holds weakly informed
    bodies against noise-induced optima; temper = 1 is the plain MAP of M5/M6. info["polish"] reports
    the tempered tau ("tau"), the residual's own ("tau_est") and the factor.

    Args:
        r: float32 renderer (Triton); its resolution is switched to each scale.
        intr_full: full-detector intrinsics (each scale is `intr_full.resized(s)`).
        rt_inv: (V, 4, 4) camera-to-world of the views.
        pyramid: {scale: (V, 1, s, s)} measured images (every scale in cfg.scales).
        T0: (K, 4, 4) initial body poses.
        targets: per body (M_k, 3) TRE targets in the body's reference (CT) frame, for the start
            directions only.
        r_polish: float64 renderer at the finest scale for the final `refine_newton` (cfg.polish).
        prior: Gaussian pose prior (MAP polish); None = data-only polish (M4).
        extra_inits: further initial poses (K, 4, 4), e.g. the prior mean when T0 is a warm start; each
            adds the same pipelines as T0 (without and with the search) in place of perturbed starts.
            An init equal to T0 is ignored.
    """
    dev = r.device
    rt_inv = rt_inv.to(dev, f64)
    T0 = T0.to(dev, f64)
    fine = cfg.scales[-1]
    bgs = {}
    with torch.no_grad():
        for s in cfg.scales:
            r.set_intrinsics(intr_full.resized(s))
            bgs[s] = r.render_background(rt_inv)
    # starts: the initial pose (twice with alternating search: once without, once with), then
    # +v1, -v1, +v2, ... along the weakest TRE-scaled Hessian directions (brief 5.3)
    n_plain = 2 if (cfg.search_starts == "alternate" and cfg.search_cycles > 0 and cfg.n_starts > 1) else 1
    starts, start_lams = [T0] * n_plain, []
    for E in extra_inits or []:
        E = E.to(dev, f64)
        if float((E - T0).abs().max()) > 1e-9 and len(starts) + n_plain <= max(cfg.n_starts, n_plain):
            starts += [E] * n_plain
    n_pert = cfg.n_starts - len(starts)
    if n_pert > 0:
        r.set_intrinsics(intr_full.resized(fine))
        D, lam = weakest_directions(r, rt_inv, T0, loss, targets, math.ceil(n_pert / 2))
        start_lams = lam.tolist()
        for i in range(n_pert):
            d = (1.0 if i % 2 == 0 else -1.0) * cfg.start_rms_mm * D[i // 2]
            with torch.no_grad():
                starts.append(body_poses(r, d, T0))
    runs = []
    s0 = cfg.scales[0]
    use_cp = cfg.coarse_prior and prior is not None

    def stage_tau(T: torch.Tensor, y: torch.Tensor) -> float:
        """Loss temperature at the renderer's current scale from the residual at T (misfit included:
        large early in the pipeline, which weights the prior more while the bodies are far off)."""
        return loss_temperature(r, rt_inv, T, y, loss)

    for i_start, T in enumerate(starts):
        stages = []
        use_search = cfg.search_cycles > 0 and (cfg.search_starts == "all" or (cfg.search_starts == "alternate" and i_start % 2 == 1))
        # coarsest scale: (translation search per body, then Adam) x search_cycles, or Adam alone
        for cyc in range(cfg.search_cycles if use_search else 1):
            r.set_intrinsics(intr_full.resized(s0))
            y0 = pyramid[s0].to(dev, r.dtype)
            pw = cfg.temper * stage_tau(T, y0) if use_cp else 0.0
            if use_search:
                t0 = time.perf_counter()
                with torch.no_grad():
                    signal = [float(r.render_fragment(k, rt_inv, T[k]).clamp(min=0).sum()) for k in range(r.n_bodies)]
                axes = observed_axes(r, rt_inv, T, loss, cfg.obs_ratio)
                found = []
                for k in sorted(range(r.n_bodies), key=lambda i: -signal[i]):  # most visible body first
                    ax_k, sea_k = axes[k]
                    T, sinfo = translation_search(r, rt_inv, y0, loss, T, k, bgs[s0], cfg, ax_k, sea_k, prior=prior, prior_weight=pw)
                    found.append({"body": k, "n_axes": 3 if ax_k is None else int(sea_k.sum()), **sinfo})
                stages.append({"scale": s0, "search": found, "seconds": time.perf_counter() - t0})
            T, info = adam_stage(r, rt_inv, y0, loss, T, cfg, bgs[s0], prior=prior, prior_weight=pw)
            stages.append({"scale": s0, **info})
        for s in cfg.scales[1:]:
            r.set_intrinsics(intr_full.resized(s))
            ys = pyramid[s].to(dev, r.dtype)
            pw = cfg.temper * stage_tau(T, ys) if use_cp else 0.0
            T, info = adam_stage(r, rt_inv, ys, loss, T, cfg, bgs[s], lr_scale=s0 / s, prior=prior, prior_weight=pw)
            stages.append({"scale": s, **info})
        runs.append({"T": T, "loss": stages[-1]["data_loss"], "stages": stages, "search": use_search})
    best = min(range(len(runs)), key=lambda i: runs[i]["loss"])
    sel: dict = {}
    if cfg.select in ("map", "map_polished") and prior is not None and len(runs) > 1:
        # MAP objective sum_v L_v / tau + prior at each start's result (128 px data loss; tau at the
        # data-best start, as the polish would estimate it): the estimator is MAP, so the start is too
        from ..fisher.predict import data_terms, estimate_tau, residual_model

        r.set_intrinsics(intr_full.resized(fine))
        Tb = runs[best]["T"]
        with torch.no_grad():
            xb = r(rt_inv, Tb)
        terms_b = data_terms(flat(jacobian_fd(r, rt_inv, Tb)), xb[:, 0], residual_model(xb[:, 0], pyramid[fine].to(dev)[:, 0]), loss)
        tau_sel = cfg.temper * estimate_tau(terms_b.H, terms_b.V["spectral"])
        pr = prior.to(dev)
        objs = [float(u["loss"]) / tau_sel + float(pr.neg_log(u["T"])) for u in runs]
        sel = {"best_start_data": best, "select_tau": tau_sel, "start_objectives": objs}
        best = min(range(len(runs)), key=lambda i: objs[i])
    T_hat = runs[best]["T"]
    info: dict = {
        **sel,
        "best_start": best,
        "start_used_search": [u["search"] for u in runs],
        "start_eigenvalues": start_lams,
        "starts": [{"loss": u["loss"], "stages": u["stages"]} for u in runs],
        "start_poses": [u["T"].cpu() for u in runs],
        "adam_seconds": sum(st["seconds"] for u in runs for st in u["stages"] if "search" not in st),
        "search_seconds": sum(st["seconds"] for u in runs for st in u["stages"] if "search" in st),
    }
    def polish_from(T0p: torch.Tensor, tau_fixed: float | None = None, rp: MultiBodyRenderer | None = None,
                    tol: float | None = None) -> tuple[torch.Tensor, dict]:
        """Newton polish from T0p with renderer rp (default the float64 r_polish; MAP with a prior: tau
        estimated at T0p unless given)."""
        rp = r_polish if rp is None else rp
        t0 = time.perf_counter()
        r.set_intrinsics(intr_full.resized(fine))
        with torch.no_grad():
            x = r(rt_inv, T0p)
        J = flat(jacobian_fd(r, rt_inv, T0p))
        tau, map_info = 1.0, {}
        if prior is None:
            H = loss_hessian(J, x[:, 0], loss).sum(0)
            metric = H
        else:
            from ..fisher.predict import data_terms, estimate_tau, prior_hessian, residual_model

            res = residual_model(x[:, 0], pyramid[fine].to(dev)[:, 0])
            terms = data_terms(J, x[:, 0], res, loss)
            tau = cfg.temper * estimate_tau(terms.H, terms.V["spectral"]) if tau_fixed is None else tau_fixed
            P = prior_hessian(prior, r, T0p)
            metric = terms.H / tau + P
            map_info = {"tau": tau, "tau_est": tau / cfg.temper, "temper": cfg.temper, "rel_var": res.rel_var.tolist(),
                        "kappa": res.kappa.tolist()}
        # the metric only sets the convergence rate; a tiny ridge keeps it invertible when a body
        # has no signal (e.g. it left the detector), which then simply does not move
        metric = metric + 1e-6 * torch.diagonal(metric).mean() * torch.eye(metric.shape[0], dtype=f64, device=dev)
        xi, pinfo = refine_newton(
            rp, rt_inv, pyramid[fine].to(dev, rp.dtype), loss, metric, base=T0p,
            max_iter=cfg.polish_max_iter, tol_step=cfg.polish_tol_mm if tol is None else tol, rot_scale=cfg.rot_scale,
            data_scale=1.0 / tau, prior=prior,
        )
        pinfo.update(map_info)
        with torch.no_grad():
            Tp = body_poses(rp, xi, T0p)
        scale = torch.tensor([cfg.rot_scale] * 3 + [1.0] * 3, dtype=f64, device=dev)
        return Tp, {**pinfo, "seconds": time.perf_counter() - t0, "step_norm_mm": float((xi * scale).norm())}

    if cfg.polish and r_polish is not None:
        if cfg.select == "map_polished" and prior is not None and len(runs) > 1:
            # every start polished (float32 renderer, common tau); the lowest polished MAP objective
            # decides, then the float64 polish finishes it. The polished starts are kept: two separated
            # optima with similar objectives = an ambiguous body
            r.set_intrinsics(intr_full.resized(fine))
            pols = [polish_from(u["T"], sel["select_tau"], rp=r, tol=1e-3) for u in runs]
            best = min(range(len(pols)), key=lambda j: pols[j][1]["loss"])
            T_sel = pols[best][0]
            if cfg.body_hop:
                T_sel, info["hop"] = body_hop(r, intr_full, rt_inv, pyramid, T_sel, loss, cfg, prior, sel["select_tau"], targets)
            T_hat, info["polish"] = polish_from(T_sel, sel["select_tau"])
            # the final estimate scored like the alternatives (float32 renderer, finest scale)
            r.set_intrinsics(intr_full.resized(fine))
            _, Df, Pf = map_objective(r, rt_inv, T_hat, pyramid[fine].to(dev, r.dtype), loss, sel["select_tau"], prior)
            info["final_f32"] = {"data": Df, "prior": Pf}
            info["polish"]["candidate_seconds"] = sum(pp[1]["seconds"] for pp in pols)
            info["best_start"] = best
            info["polished_start_objectives"] = [float(pp[1]["loss"]) for pp in pols]
            info["polished_start_data_loss"] = [float(pp[1]["data_loss"]) for pp in pols]
            info["polished_start_poses"] = [pp[0].cpu() for pp in pols]
        else:
            T_hat, info["polish"] = polish_from(T_hat)
    r.set_intrinsics(intr_full.resized(fine))
    return T_hat, info
