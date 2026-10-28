"""Image Jacobians of the multi-body DRR with respect to the per-body poses (brief Section 5.4).

J_v = dR_v / dxi, with xi_k = (omega_k, t_k) the left perturbation of body k about its current
centroid (x1nbv.reg.pose): T_k(xi) = [R(omega), c + t - R c] T_k^0, c = T_k^0 c_ref. Column block k
only involves the body-k render. Layout: (V, K, 6, H, W), columns (omega_x, omega_y, omega_z, t_x,
t_y, t_z) in world axes, units 1/rad and 1/mm.

Three implementations, cross-checked in tests and in the M3 gate:
- `jacobian_fd`: batched central finite differences of the body render (any backend, Triton too).
- `jacobian_gradvol`: rendering is linear in the volume, so with g = f_k o T0^{-1} the body moved to
  its current pose, d/dt_a R = R[-d_a g] and d/domega_a R = R[-(e_a x (x - c)) . grad g]. In the
  body's reference frame (y = T0^{-1} x, grad g(x) = R0 grad f(y), x - c = R0 (y - c_ref)):
      d/dt     = R0 . render(-grad f)
      d/domega = R0 . render(-(y - c_ref) x grad f)
  with the six derivative volumes computed once per body (central differences) and rendered with the
  body's camera inv(T0) @ rt_inv. This differentiates a smoothed field (the trilinear interpolant of
  central differences), whereas FD differentiates the trilinear interpolant itself; they agree up to
  sub-voxel detail.
- `jacobian_autograd`: torch.func.jacrev of the render (torch backend; small detectors, tests only).

`camera_jacobian_fd` gives the 6 columns of an untracked-camera nuisance: a rigid motion of the whole
scene (background and every body) about a pivot, equivalently the inverse camera motion.
"""

from __future__ import annotations

import numpy as np
import torch

from ..geometry import invert_rigid
from ..reg.pose import fragment_poses, pivot_transform
from ..render.multibody import MultiBodyRenderer
from ..scene.fragments import Decomposition
from ..scene.volume import make_subject


def current_pivots(r: MultiBodyRenderer, base: torch.Tensor | None) -> torch.Tensor:
    """Body centroids at the base poses (K, 3), float64 on the renderer's device."""
    c = r.pivots
    if base is None:
        return c
    base = base.to(c.device, torch.float64)
    return (base[:, :3, :3] @ c[..., None])[..., 0] + base[:, :3, 3]


def body_poses(r: MultiBodyRenderer, xi: torch.Tensor, base: torch.Tensor | None = None) -> torch.Tensor:
    """World poses (..., K, 4, 4) for perturbations xi (..., K, 6) about the current centroids."""
    base64 = None if base is None else base.to(r.device, torch.float64)
    return fragment_poses(xi.to(r.device), current_pivots(r, base), base64)


def _fd_steps(h_rot: float, h_trans: float, device) -> torch.Tensor:
    return torch.tensor([h_rot] * 3 + [h_trans] * 3, dtype=torch.float64, device=device)


def jacobian_fd(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    base: torch.Tensor | None = None,
    bodies: list[int] | None = None,
    h_rot: float = 1e-3,
    h_trans: float = 0.1,
    max_batch: int = 192,
) -> torch.Tensor:
    """Central finite-difference Jacobian (V, K', 6, H, W) in the renderer's dtype.

    Args:
        rt_inv: (V, 4, 4) camera-to-world.
        base: (K, 4, 4) current body poses T_k^0 (None = identity).
        bodies: which bodies (default all); K' = len(bodies).
        h_rot, h_trans: steps in rad and mm.
        max_batch: renders per nanodrr call (V x 12 perturbed cameras are chunked).
    """
    rt_inv = rt_inv.to(r.device, torch.float64)
    bodies = list(range(r.n_bodies)) if bodies is None else list(bodies)
    V = rt_inv.shape[0]
    steps = _fd_steps(h_rot, h_trans, r.device)
    xi = torch.cat([torch.diag(steps), -torch.diag(steps)])  # (12, 6)
    c_now = current_pivots(r, base)
    out = torch.empty(V, len(bodies), 6, r.height, r.width, dtype=r.dtype, device=r.device)
    for n, k in enumerate(bodies):
        P = pivot_transform(xi[:, :3], xi[:, 3:], c_now[k])  # (12, 4, 4)
        if base is not None:
            P = P @ base[k].to(r.device, torch.float64)
        cams = (invert_rigid(P)[None] @ rt_inv[:, None]).reshape(V * 12, 4, 4)
        imgs = torch.cat(
            [r._render(r.fragments[k], cams[i : i + max_batch], r.n_frag[k]) for i in range(0, V * 12, max_batch)]
        ).reshape(V, 12, r.height, r.width)
        out[:, n] = ((imgs[:, :6].double() - imgs[:, 6:].double()) / (2 * steps[None, :, None, None])).to(r.dtype)
    return out


def _index_gradient(F: torch.Tensor, order: int) -> list[torch.Tensor]:
    """Derivatives along the three index axes: central differences of order 2 or 4 (zero outside)."""
    if order == 2:
        return list(torch.gradient(F))
    if order != 4:
        raise ValueError("order must be 2 or 4")
    P = torch.nn.functional.pad(F[None, None], (2, 2, 2, 2, 2, 2))[0, 0]
    I, J, K = F.shape
    out = []
    for ax in range(3):
        def sl(o):
            s = [slice(2, 2 + I), slice(2, 2 + J), slice(2, 2 + K)]
            s[ax] = slice(2 + o, 2 + o + F.shape[ax])
            return P[tuple(s)]

        out.append((sl(-2) - 8 * sl(-1) + 8 * sl(1) - sl(2)) / 12.0)
    return out


def derivative_volumes(
    decomposition: Decomposition, device: torch.device | str, dtype: torch.dtype = torch.float32, order: int = 4
) -> list[list]:
    """Per body, six nanodrr Subjects (reference frame): -(y - c_ref) x grad f (3), then -grad f (3).

    grad f is in world mm^-1: central differences (order 4 by default, or 2) in index space mapped by
    the inverse affine (f(x) = F(A^{-1}(x - o)) => grad_x f = A^{-T} grad_i F). The crops have a zero
    margin, so the differences at the crop faces see zeros. The 4th-order stencil attenuates
    voxel-scale detail less (closer to FD of the trilinear render: M3 development, DECISIONS.md).
    """
    device = torch.device(device)
    subjects = []
    for frag in decomposition.fragments:
        A = np.asarray(frag.excess.affine, dtype=np.float64)
        F = torch.from_numpy(np.ascontiguousarray(frag.excess.data)).to(device, torch.float32)
        gi = _index_gradient(F, order)  # d/di, d/dj, d/dk
        Ainv = np.linalg.inv(A[:3, :3])
        g = [sum(float(Ainv[b, a]) * gi[b] for b in range(3)) for a in range(3)]  # world gradient
        del gi
        idx = [torch.arange(s, device=device, dtype=torch.float32) for s in F.shape]
        idx = [idx[0][:, None, None], idx[1][None, :, None], idx[2][None, None, :]]
        c = frag.centroid
        rel = [sum(float(A[a, b]) * idx[b] for b in range(3)) + float(A[a, 3] - c[a]) for a in range(3)]
        cross = [rel[1] * g[2] - rel[2] * g[1], rel[2] * g[0] - rel[0] * g[2], rel[0] * g[1] - rel[1] * g[0]]
        vols = [-cross[a] for a in range(3)] + [-g[a] for a in range(3)]
        subjects.append([make_subject(v, A, dtype) for v in vols])
        del F, g, rel, cross, vols
    return subjects


def jacobian_gradvol(
    r: MultiBodyRenderer,
    dvols: list[list],
    rt_inv: torch.Tensor,
    base: torch.Tensor | None = None,
    bodies: list[int] | None = None,
) -> torch.Tensor:
    """Gradient-volume Jacobian (V, K', 6, H, W); `dvols` from `derivative_volumes`."""
    rt_inv = rt_inv.to(r.device, torch.float64)
    bodies = list(range(r.n_bodies)) if bodies is None else list(bodies)
    V = rt_inv.shape[0]
    out = torch.empty(V, len(bodies), 6, r.height, r.width, dtype=r.dtype, device=r.device)
    for n, k in enumerate(bodies):
        if base is None:
            cam, R0 = rt_inv, torch.eye(3, dtype=torch.float64, device=r.device)
        else:
            Tk = base[k].to(r.device, torch.float64)
            cam, R0 = invert_rigid(Tk) @ rt_inv, Tk[:3, :3]
        imgs = torch.stack([r._render(s, cam, r.n_frag[k])[:, 0] for s in dvols[k]], 1)  # (V, 6, H, W)
        R0 = R0.to(imgs.dtype)
        out[:, n, :3] = torch.einsum("ab,vbhw->vahw", R0, imgs[:, :3])
        out[:, n, 3:] = torch.einsum("ab,vbhw->vahw", R0, imgs[:, 3:])
    return out


def jacobian_autograd(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    base: torch.Tensor | None = None,
    xi0: torch.Tensor | None = None,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Reverse-mode Jacobian (V, K, 6, H, W) of the multi-body render at xi0 (default 0).

    torch.func.jacrev, one vector-Jacobian product per pixel: use a torch-backend renderer (the fused
    kernels have no vmap support) and a small detector.
    """
    rt_inv = rt_inv.to(r.device, torch.float64)
    K = r.n_bodies
    xi0 = torch.zeros(K, 6, dtype=torch.float64, device=r.device) if xi0 is None else xi0.to(r.device, torch.float64)

    def f(xi):
        poses = body_poses(r, xi, base)
        return torch.stack([r.render_fragment(k, rt_inv, poses[k])[:, 0] for k in range(K)]).sum(0)  # (V, H, W)

    J = torch.func.jacrev(f, chunk_size=chunk_size)(xi0)  # (V, H, W, K, 6)
    return J.permute(0, 3, 4, 1, 2).contiguous()


def camera_jacobian_fd(
    r: MultiBodyRenderer,
    rt_inv: torch.Tensor,
    base: torch.Tensor | None = None,
    pivot: torch.Tensor | np.ndarray | None = None,
    h_rot: float = 1e-3,
    h_trans: float = 0.1,
) -> torch.Tensor:
    """(V, 6, H, W): derivative of the total image for a rigid motion of the whole scene about `pivot`.

    The scene moved by T_c (background and bodies) seen by rt_inv equals the scene seen by the camera
    inv(T_c) @ rt_inv. Pivot default: the isocenter-like centre of the background volume.
    """
    rt_inv = rt_inv.to(r.device, torch.float64)
    V = rt_inv.shape[0]
    if pivot is None:
        pivot = r.background.isocenter
    pivot = torch.as_tensor(pivot, dtype=torch.float64, device=r.device)
    steps = _fd_steps(h_rot, h_trans, r.device)
    xi = torch.cat([torch.diag(steps), -torch.diag(steps)])
    Tc = pivot_transform(xi[:, :3], xi[:, 3:], pivot)  # (12, 4, 4)
    cams = (invert_rigid(Tc)[None] @ rt_inv[:, None]).reshape(V * 12, 4, 4)
    poses = None if base is None else base.to(r.device, torch.float64)
    imgs = r(cams, poses)[:, 0].reshape(V, 12, r.height, r.width).double()
    return ((imgs[:, :6] - imgs[:, 6:]) / (2 * steps[None, :, None, None])).to(r.dtype)
