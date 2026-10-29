"""M5: pose prior, residual noise models, MAP covariance, TRE bounds, observable search axes."""

import math

import numpy as np
import torch

from tests.phantoms import phantom, small_detector
from x1nbv.fisher.predict import (
    crb_covariance,
    estimate_tau,
    map_covariance,
    residual_fit,
    spectral_score_covariance,
    tre_bounds,
)
from x1nbv.fisher.tre import pose_tre
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.pose import pivot_transform
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import observed_axes, refine_newton
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.fragments import decompose, explicit_body_plan

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BACKEND = "triton" if DEV == "cuda" else "torch"
f64 = torch.float64


def test_prior_neg_log_of_a_known_perturbation():
    g = torch.Generator().manual_seed(0)
    M = torch.eye(4, dtype=f64).repeat(2, 1, 1)
    M[:, :3, 3] = torch.randn(2, 3, generator=g, dtype=f64) * 20
    cent = torch.randn(2, 3, generator=g, dtype=f64) * 30
    pr = PosePrior(M, cent, sigma_rot=math.radians(5), sigma_trans=10.0)
    assert float(pr.neg_log(M)) < 1e-20
    om = torch.tensor([[0.05, -0.02, 0.03], [0.0, 0.1, -0.04]], dtype=f64)
    t = torch.tensor([[3.0, -1.0, 2.0], [-4.0, 0.5, 1.0]], dtype=f64)
    T = pivot_transform(om, t, pr.pivots()) @ M
    expect = 0.5 * ((om * om).sum() / pr.sigma_rot**2 + (t * t).sum() / pr.sigma_trans**2)
    assert abs(float(pr.neg_log(T)) / float(expect) - 1) < 1e-10
    theta, tt = pr.delta(T)
    assert torch.allclose(theta, om.norm(dim=1), atol=1e-12) and torch.allclose(tt, t, atol=1e-10)


def test_residual_fit_removes_gain_and_offset():
    g = torch.Generator().manual_seed(5)
    x = torch.rand(2, 16, 16, generator=g, dtype=f64)
    n = 0.01 * torch.randn(2, 16, 16, generator=g, dtype=f64)
    y = 3.0 * (x + n) - 1.5
    r, a, b = residual_fit(x, y)
    # exact: with (gamma, beta) the least-squares fit of n on [1, x] and e its residual,
    # a = 3 (1 + beta), b = -1.5 + 3 gamma and r = e / (1 + beta)
    for v in range(2):
        X = torch.stack([torch.ones(256, dtype=f64), x[v].flatten()], 1)
        coef = torch.linalg.lstsq(X, n[v].flatten()[:, None]).solution[:, 0]
        e = n[v].flatten() - X @ coef
        assert abs(float(a[v]) - 3 * (1 + float(coef[1]))) < 1e-10
        assert torch.allclose(r[v].flatten(), e / (1 + coef[1]), atol=1e-12)


def test_spectral_score_covariance_white_and_blurred():
    g = torch.Generator().manual_seed(1)
    H = W = 64
    A = torch.randn(3, H, W, generator=g, dtype=f64)
    A = torch.nn.functional.avg_pool2d(A[None], 5, 1, 2)[0]  # smooth score images, like Jacobians
    # white: E[V_spec] = s2 A A^T
    reps = [spectral_score_covariance(A, 0.5 * torch.randn(H, W, generator=g, dtype=f64)) for _ in range(40)]
    V = torch.stack(reps).mean(0)
    Vw = 0.25 * A.flatten(1) @ A.flatten(1).T
    assert float((V - Vw).norm() / Vw.norm()) < 0.05
    # blurred white noise n = G w: Cov(a.n, b.n) = (G^T a).(G^T b) (G symmetric box blur here)
    def blur(z):
        return torch.nn.functional.avg_pool2d(z[None, None], 7, 1, 3, count_include_pad=True)[0, 0]
    reps = [spectral_score_covariance(A, blur(torch.randn(H, W, generator=g, dtype=f64))) for _ in range(40)]
    V = torch.stack(reps).mean(0)
    GA = torch.stack([blur(a) for a in A]).flatten(1)
    Vt = GA @ GA.T
    assert float((V - Vt).norm() / Vt.norm()) < 0.12  # edge effects of the finite window


def test_map_covariance_matches_simulation_of_a_linear_model():
    # data z = J xi + n, n ~ N(0, C) correlated; loss L = 0.5 |z - J xi|^2 (H = J^T J, score A = -J^T);
    # MAP minimizes L / tau + 0.5 (xi - mu)^T P (xi - mu) with xi_true ~ N(mu, P^-1)
    g = torch.Generator().manual_seed(2)
    p, N = 4, 60
    J = torch.randn(N, p, generator=g, dtype=f64)
    J[:, 3] *= 0.02  # a weakly observed direction, so the prior matters
    Lc = torch.randn(N, N, generator=g, dtype=f64) * 0.1 + torch.eye(N, dtype=f64)
    C = Lc @ Lc.T
    P = torch.diag(torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=f64))
    tau = 0.7
    H, V = J.T @ J, J.T @ C @ J
    S_pred = map_covariance(H, V, P, tau)
    n_draw = 40000
    xi_t = torch.linalg.solve(torch.linalg.cholesky(P).T, torch.randn(p, n_draw, generator=g, dtype=f64))  # ~ N(0, P^-1)
    z = J @ xi_t + Lc @ torch.randn(N, n_draw, generator=g, dtype=f64)
    G = H / tau + P
    xi_hat = torch.linalg.solve(G, J.T @ z / tau)  # mu = 0
    E = (xi_hat - xi_t) @ (xi_hat - xi_t).T / n_draw
    assert float((E - S_pred).norm() / S_pred.norm()) < 0.03
    # an efficient loss (V = tau H) gives the posterior covariance G^-1
    assert torch.allclose(map_covariance(H, tau * H, P, tau), torch.linalg.inv(G), rtol=1e-10, atol=1e-12)
    assert torch.allclose(crb_covariance(H, P), torch.linalg.inv(H + P), rtol=1e-10)
    # tau that makes L / tau the log-likelihood when V = c H
    assert abs(estimate_tau(H, 2.5 * H) - 2.5) < 1e-10


def test_tre_bounds_are_homogeneous_and_cover():
    g = torch.Generator().manual_seed(3)
    K = 2
    L = torch.randn(6 * K, 6 * K, generator=g, dtype=f64) * torch.tensor([2e-3] * 3 + [0.3] * 3, dtype=f64).repeat(K)[:, None]
    S = L @ L.T
    q = [torch.randn(200, 3, generator=g, dtype=f64) * 25 + 10 * k for k in range(K)]
    c = torch.stack([qk.mean(0) for qk in q])
    b1 = tre_bounds(S, q, c, n_mc=20000, generator=torch.Generator().manual_seed(9))
    b4 = tre_bounds(4 * S, q, c, n_mc=20000, generator=torch.Generator().manual_seed(9))
    assert np.allclose(np.array(b4["bound"]), 2 * np.array(b1["bound"]), rtol=1e-9)
    assert abs(b4["case_bound"] - 2 * b1["case_bound"]) < 1e-9
    # independent draws of the truth: coverage of the 95% bounds
    xi = torch.randn(20000, 6 * K, generator=g, dtype=f64) @ L.T
    I = torch.eye(4, dtype=f64)
    for k in range(K):
        w, t = xi[:, 6 * k : 6 * k + 3], xi[:, 6 * k + 3 : 6 * k + 6]
        d = torch.cross(w[:, None].expand(-1, 200, -1), (q[k] - c[k])[None].expand(20000, -1, -1), dim=-1) + t[:, None]
        m = d.norm(dim=-1).mean(-1)
        assert abs(float((m <= b1["bound"][k]).double().mean()) - 0.95) < 0.01
        ms = (d * d).sum(-1).mean(-1)  # mean squared TRE per draw (not mTRE^2)
        assert abs(float(ms.mean()) ** 0.5 / b1["rms_tre"][k] - 1) < 0.02


def _scene(views):
    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2]}, static_labels=[1, 3]))
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, vol.center(), 600.0) for o, a in views]))
    return vol, dec, small_detector(32, 128.0), rt


def test_observed_axes_one_view_leaves_depth_out():
    vol, dec, intr, rt = _scene([(0, 0)])
    r = MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2)
    I = torch.eye(4, dtype=f64, device=DEV)[None]
    (U, searched), = observed_axes(r, rt.to(DEV), I, GMNCC(standardize=True), 1e-2)
    assert U is not None and int(searched.sum()) == 2
    depth = U[:, ~searched][:, 0].cpu()
    beam = rt[0, :3, 2]  # camera z in world
    assert abs(float(depth @ beam)) > math.cos(math.radians(10))  # within 10 deg of the ray
    vol, dec, intr, rt3 = _scene([(0, 0), (40, 0), (0, -35)])
    r3 = MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2)
    assert observed_axes(r3, rt3.to(DEV), I, GMNCC(standardize=True), 1e-2) == [(None, None)]


def test_map_newton_without_data_returns_the_prior_mean_and_with_data_agrees():
    vol, dec, intr, rt = _scene([(0, 0), (40, 0), (0, -35)])
    rt = rt.to(DEV)
    r = MultiBodyRenderer(dec, intr, device=DEV, dtype=f64, backend="torch", supersample=2)
    I = torch.eye(4, dtype=f64, device=DEV)[None]
    with torch.no_grad():
        y = r(rt, I)
    M = I.clone()
    M[0, :3, 3] = torch.tensor([2.0, -1.0, 1.5], dtype=f64, device=DEV)
    pr = PosePrior(M, torch.from_numpy(dec.pivots()), math.radians(5), 10.0)
    metric = torch.eye(6, dtype=f64, device=DEV) * torch.tensor([1 / pr.sigma_rot**2] * 3 + [1 / pr.sigma_trans**2] * 3, dtype=f64, device=DEV)
    xi, info = refine_newton(r, rt, y, GMNCC(standardize=True), metric, base=I, data_scale=0.0, prior=pr, tol_step=1e-9)
    from x1nbv.fisher.jacobian import body_poses

    T = body_poses(r, xi, I)
    assert float(pr.mahalanobis(T).max()) < 1e-6
    # strong data (tiny tau): the MAP estimate is the data optimum (truth = identity) up to the
    # prior's pull, which is negligible here
    xi2, info2 = refine_newton(r, rt, y, GMNCC(standardize=True), metric * 1e4, base=I, data_scale=1e6, prior=pr, tol_step=1e-9)
    T2 = body_poses(r, xi2, I)
    q = torch.from_numpy(dec.fragments[0].mask.corners()).to(DEV)
    assert float(pose_tre(T2[0], I[0], q).max()) < 0.05
    with torch.no_grad():
        loss_at_truth = float((1 - GMNCC(standardize=True)(y, y)).sum())  # > 0: flat patches have NCC < 1
    assert abs(info2["data_loss"] - loss_at_truth) < 1e-6


def test_fixed_extras_renderer_matches_the_full_renderer():
    from x1nbv.render.multibody import FixedExtrasRenderer

    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1]))
    intr = small_detector(32, 128.0)
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, vol.center(), 600.0) for o, a in ((0, 0), (40, 0))])).to(DEV)
    full = MultiBodyRenderer(dec, intr, device=DEV, dtype=f64, backend="torch")
    fx = FixedExtrasRenderer(dec, intr, n_free=1, device=DEV, dtype=f64, backend="torch")
    assert fx.n_bodies == 1 and fx.pivots.shape == (1, 3)
    # body 1 fixed at a different pose in each view
    P = torch.eye(4, dtype=f64, device=DEV).repeat(2, 1, 1)
    P[0, :3, 3] = torch.tensor([2.0, 0.0, 0.0], dtype=f64)
    P[1, :3, 3] = torch.tensor([0.0, -3.0, 1.0], dtype=f64)
    fx.fixed_poses = P[None]
    T0 = torch.eye(4, dtype=f64, device=DEV)[None]
    with torch.no_grad():
        a = fx(rt, T0)
        b = torch.cat([full(rt[v : v + 1], torch.stack([T0[0], P[v]])) for v in range(2)])
    assert torch.allclose(a, b, rtol=1e-10, atol=1e-12)
    # the same through a camera -> pose lookup, with the views in another order (real-view planning)
    from experiments.m7_deepfluoro_planning import ViewTable

    table = ViewTable({7: rt[0].cpu(), 3: rt[1].cpu()}, {7: P[0][None].cpu(), 3: P[1][None].cpu()})
    fx.fixed_poses, fx.fixed_lookup = None, table.lookup
    with torch.no_grad():
        c = fx(table.cameras([7, 3]), T0)
        d = fx(table.cameras([3]), T0)
    assert torch.allclose(c, b, rtol=1e-10, atol=1e-12) and torch.allclose(d, b[1:], rtol=1e-10, atol=1e-12)
    assert abs(table.angle(7, 3) - 40.0) < 1e-6


def test_body_by_body_gradient_equals_joint_autograd():
    from x1nbv.fisher.jacobian import body_poses
    from x1nbv.reg.register import loss_and_gradient, multibody_image

    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1]))
    intr = small_detector(32, 128.0)
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, vol.center(), 600.0) for o, a in ((0, 0), (40, 0))])).to(DEV)
    r = MultiBodyRenderer(dec, intr, device=DEV, dtype=f64, backend="torch", supersample=2)
    base = torch.eye(4, dtype=f64, device=DEV).repeat(2, 1, 1)
    base[1, :3, 3] = torch.tensor([1.0, -2.0, 0.5], dtype=f64)
    with torch.no_grad():
        y = r(rt, base) + 0.01 * torch.randn(2, 1, 32, 32, dtype=f64, device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))
        bg = r.render_background(rt)
    loss = GMNCC(standardize=True)
    xi = torch.tensor([[0.01, -0.02, 0.005, 0.5, -0.3, 0.2], [-0.01, 0.01, 0.02, -0.4, 0.6, 0.1]], dtype=f64, device=DEV)
    v = xi.clone().requires_grad_(True)
    Lj = 2.5 * (1 - loss(multibody_image(r, rt, v, base, bg), y)).sum()
    (gj,) = torch.autograd.grad(Lj, v)
    L, g = loss_and_gradient(r, rt, xi, base, bg, loss, y, 2.5)
    assert abs(float(L - Lj)) < 1e-12
    assert torch.allclose(g, gj, rtol=1e-9, atol=1e-12)
    _, g1 = loss_and_gradient(r, rt, xi, base, bg, loss, y, 2.5, view_chunk=1)  # one view per backward
    assert torch.allclose(g1, gj, rtol=1e-9, atol=1e-12)


def test_relative_tre_bounds_cancel_a_common_motion():
    # two bodies with perfectly correlated errors (same rigid motion about a common point): the
    # error of body 1 relative to body 0 is zero, while each absolute error is not
    g = torch.Generator().manual_seed(7)
    q0 = torch.randn(100, 3, generator=g, dtype=f64) * 20
    q1 = torch.randn(100, 3, generator=g, dtype=f64) * 20 + torch.tensor([60.0, 0.0, 0.0], dtype=f64)
    c = torch.stack([q0.mean(0), q1.mean(0)])
    # a common motion (w, t about c0) is xi_0 = (w, t) and xi_1 = (w, t + w x (c1 - c0)) about c1
    B = torch.zeros(12, 6, dtype=f64)
    B[:6] = torch.eye(6, dtype=f64)
    B[6:9, :3] = torch.eye(3, dtype=f64)
    B[9:12, 3:] = torch.eye(3, dtype=f64)
    dc = c[1] - c[0]
    from x1nbv.reg.pose import hat

    B[9:12, :3] = -hat(dc)  # w x dc = -[dc]_x w
    S = B @ torch.diag(torch.tensor([1e-4] * 3 + [1.0] * 3, dtype=f64)) @ B.T
    ab = tre_bounds(S, [q0, q1], c, n_mc=2000, generator=torch.Generator().manual_seed(1))
    rel = tre_bounds(S, [q0, q1], c, n_mc=2000, generator=torch.Generator().manual_seed(1), relative_to=[None, 0])
    assert ab["bound"][1] > 1.0
    assert rel["bound"][1] < 1e-4 and abs(rel["bound"][0] - ab["bound"][0]) < 1e-12  # round-off of a rank-6 Sigma
