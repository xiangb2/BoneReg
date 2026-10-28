"""Multi-body 2D/3D registration (brief Section 5.3).

M3 provides the local step: `refine_lbfgs` minimizes sum_v (1 - similarity(R_v(xi), y_v)) over the
moving bodies' perturbations xi (K, 6) about their current poses, with the background fixed. The
multiscale, multi-start and camera-refinement layers come in M4.
"""

from __future__ import annotations

import torch

from ..fisher.jacobian import body_poses
from ..render.multibody import MultiBodyRenderer


def multibody_image(r: MultiBodyRenderer, rt_inv: torch.Tensor, xi: torch.Tensor, base: torch.Tensor | None, bg: torch.Tensor) -> torch.Tensor:
    """Background (pre-rendered) plus every body at perturbation xi (K, 6): (V, 1, H, W)."""
    poses = body_poses(r, xi, base)
    img = bg
    for k in range(r.n_bodies):
        img = img + r.render_fragment(k, rt_inv, poses[k])
    return img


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
) -> tuple[torch.Tensor, dict]:
    """Local minimization by iterations xi <- xi - t B^{-1} grad L, B starting at `metric` (p x p).

    With a positive definite B and an Armijo backtracking line search the iterates converge to a
    stationary point of the loss, which does not depend on B; B only sets the convergence rate.
    With `bfgs`, B gets BFGS updates (skipped unless the curvature condition holds), otherwise it
    stays fixed. Stops when the step, with rotations scaled by `rot_scale` mm, is below `tol_step`
    mm. Returns xi (K, 6) float64 and convergence info.
    """
    dev = r.device
    rt_inv = rt_inv.to(dev, torch.float64)
    targets = targets.to(dev, r.dtype)
    K = r.n_bodies
    xi = torch.zeros(K, 6, dtype=torch.float64, device=dev) if xi0 is None else xi0.to(dev, torch.float64).clone()
    scale = torch.tensor([rot_scale] * 3 + [1.0] * 3, dtype=torch.float64, device=dev).repeat(K)
    B = metric.to(dev, torch.float64).clone()
    with torch.no_grad():
        bg = r.render_background(rt_inv)

    def value(v):
        return (1.0 - loss(multibody_image(r, rt_inv, v, base, bg), targets)).sum().double()

    def value_grad(v):
        v = v.clone().requires_grad_(True)
        L = value(v)
        (g,) = torch.autograd.grad(L, v)
        return L.detach(), g.flatten()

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
    return xi.detach(), {"loss": float(L), "n_iter": it, "n_eval": n_eval, "last_step_mm": step_norm,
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
