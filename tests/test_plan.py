"""M6 planner: candidates, predicted covariances, criteria, depth sanity on a toy scene."""

import math

import numpy as np
import torch
from scipy import stats

from tests.phantoms import phantom, small_detector
from x1nbv.fisher.jacobian import body_poses
from x1nbv.plan.candidates import FIXED_PROTOCOL, candidate_rt_inv, grid_angles, min_angle_to, view_angle_deg
from x1nbv.plan.info import PosteriorState, body_rms, candidate_hessians, criteria, posterior_state, predicted_covariances
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.scene.fragments import decompose, explicit_body_plan

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BACKEND = "triton" if DEV == "cuda" else "torch"
f64 = torch.float64


def test_grid_and_angles():
    g = grid_angles()
    assert len(g) == 361 and (0.0, 0.0) in g and (45.0, -45.0) in g
    assert abs(view_angle_deg((0, 0), (30, 0)) - 30) < 1e-9
    assert abs(view_angle_deg((0, 0), (0, -40)) - 40) < 1e-9
    assert abs(min_angle_to((0, 25), [(0, 0), (0, 20)]) - 5) < 1e-9
    assert [v for _, v in FIXED_PROTOCOL][:3] == [(0.0, 0.0), (0.0, 25.0), (0.0, -40.0)]


def _random_state(p=12, K=2, seed=0, efficient=True):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(p, p, generator=g, dtype=f64)
    H = A @ A.T / p
    P = torch.diag(torch.rand(p, generator=g, dtype=f64) * 0.1 + 0.01)
    tau = 0.3
    V = tau * H if efficient else 2.0 * tau * H
    q = [torch.randn(50, 3, generator=g, dtype=f64) * 20 for _ in range(K)]
    c = torch.stack([x.mean(0) for x in q])
    from x1nbv.fisher.tre import tre_metric

    M = torch.stack([tre_metric(q[k], c[k]) for k in range(K)])
    return PosteriorState(H / tau + P, H, V, P, tau, 1.0, 0.01, M, q, c)


def test_predicted_covariance_efficient_case_is_the_posterior():
    st = _random_state()
    assert torch.allclose(st.covariance(), torch.linalg.inv(st.G), rtol=1e-10, atol=1e-12)
    g = torch.Generator().manual_seed(1)
    B = torch.randn(3, 12, 12, generator=g, dtype=f64)
    Hv = B @ B.transpose(1, 2) / 12
    S = predicted_covariances(st, Hv)
    for n in range(3):
        assert torch.allclose(S[n], torch.linalg.inv(st.G + Hv[n] / st.tau), rtol=1e-9, atol=1e-12)
    # no new information -> the current posterior; more information never increases any body's RMS
    assert torch.allclose(predicted_covariances(st, torch.zeros(1, 12, 12, dtype=f64))[0], st.covariance(), atol=1e-12)
    assert bool((body_rms(S, st.M) <= body_rms(st.covariance()[None], st.M) + 1e-12).all())


def test_criteria_definitions():
    st = _random_state(efficient=False)
    g = torch.Generator().manual_seed(2)
    B = torch.randn(4, 12, 12, generator=g, dtype=f64)
    Hv = B @ B.transpose(1, 2) / 12
    S = predicted_covariances(st, Hv)
    c = criteria(S, st, Hv)
    e = body_rms(S, st.M)
    assert torch.allclose(c["minimax"], e.max(-1).values) and torch.allclose(c["aopt"], (e * e).sum(-1))
    assert torch.allclose(c["dopt"], torch.logdet(S))
    St = st.covariance()
    assert torch.allclose(c["eig_full"], -torch.stack([torch.trace(Hv[n] / st.tau @ St) for n in range(4)]))


def test_toy_scene_depth_sanity_and_second_view():
    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1]))
    intr = small_detector(32, 128.0)
    iso, sid = vol.center(), 600.0
    r = MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr, device=DEV, dtype=f64, backend="torch", supersample=2)
    K = 2
    I = torch.eye(4, dtype=f64, device=DEV).repeat(K, 1, 1)
    ap = torch.from_numpy(candidate_rt_inv([(0.0, 0.0)], iso, sid)).to(DEV)
    with torch.no_grad():
        x = r64(ap, I)[:, 0]
    y = x + 0.02 * x.std() * torch.randn(x.shape, generator=torch.Generator(device=DEV).manual_seed(0), dtype=f64, device=DEV)
    prior = PosePrior(I.clone(), torch.from_numpy(dec.pivots()), math.radians(5), 10.0)
    from x1nbv.scene.targets import surface_points

    q = [torch.from_numpy(surface_points(f.mask, 100, seed=0)).to(DEV) for f in dec.fragments]
    st = posterior_state(r, x, y, ap, I, GMNCC(standardize=True), prior, 1e-4, 1.0, q)
    S = st.covariance()
    src = ap[0, :3, 3]
    for k in range(K):  # after one view the weakest direction of each body is its ray
        _, U = torch.linalg.eigh(S[6 * k + 3 : 6 * k + 6, 6 * k + 3 : 6 * k + 6])
        ray = st.pivots[k] - src
        assert float((U[:, -1] @ ray).abs() / ray.norm()) > math.cos(math.radians(10))
    cands = [v for v in grid_angles(45, 15) if v != (0.0, 0.0)]
    rt = torch.from_numpy(candidate_rt_inv(cands, iso, sid)).to(DEV)
    Hv = candidate_hessians(r, rt, I, GMNCC(standardize=True), st.rel_var)
    crit = criteria(predicted_covariances(st, Hv), st, Hv)["minimax"].cpu().numpy()
    sep = np.array([view_angle_deg(v, (0, 0)) for v in cands])
    assert sep[int(np.argmin(crit))] >= 30.0  # the best second view is well away from AP
    assert stats.spearmanr(sep, crit).statistic < -0.6  # the further from AP, the better (mostly)
    # with depth resolved, the predicted worst-body error drops a lot
    assert float(crit.min()) < 0.2 * float(body_rms(S[None], st.M).max())


class _ToyMeasurement:
    """Renders the toy scene at the truth with small seeded noise per view (deterministic per view)."""

    def __init__(self, r, intr, iso, sid, T_gt, sizes):
        self.r, self.intr, self.iso, self.sid, self.T_gt, self.sizes = r, intr, iso, sid, T_gt, sizes

    def pyramid(self, view):
        rt = torch.from_numpy(candidate_rt_inv([view], self.iso, self.sid)).to(DEV)
        g = torch.Generator(device=DEV).manual_seed(int(1000 + 10 * view[0] + view[1]))
        out = {}
        with torch.no_grad():
            for s in self.sizes:
                self.r.set_intrinsics(self.intr.resized(s))
                x = self.r(rt, self.T_gt).double()
                out[s] = (x + 0.01 * x.std() * torch.randn(x.shape, generator=g, dtype=f64, device=DEV)).cpu()
        return out


def test_loop_path_cache_shares_and_reproduces_shots():
    import dataclasses

    import pytest

    from x1nbv.plan.loop import LoopConfig, PathCache, TrajectoryContext, run_trajectory
    from x1nbv.reg.pose import fragment_poses
    from x1nbv.reg.register import RegConfig
    from x1nbv.scene.targets import surface_points

    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1]))
    intr = small_detector(32, 128.0)
    iso, sid = vol.center(), 600.0
    r = MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr, device=DEV, dtype=f64, backend="torch", supersample=2)
    piv = torch.from_numpy(dec.pivots())
    xi_gt = torch.tensor([[0.03, -0.02, 0.01, 1.5, -1.0, 0.5], [-0.02, 0.03, 0.0, -1.0, 1.5, -1.0]], dtype=f64)
    T_gt = fragment_poses(xi_gt, piv).to(DEV)
    I = torch.eye(4, dtype=f64, device=DEV).repeat(2, 1, 1)
    q = [torch.from_numpy(surface_points(f.mask, 100, seed=0)).to(DEV) for f in dec.fragments]
    prior = PosePrior(I.clone(), piv.to(DEV), math.radians(5), 10.0)
    reg_cfg = RegConfig(scales=(16, 32), n_starts=2, search_cycles=1, search_half_mm=6.0, search_step_mm=2.0)
    meas = _ToyMeasurement(MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2), intr, iso, sid, T_gt, [16, 32])
    ctx = TrajectoryContext(r, r64, intr, iso, sid, I, T_gt, q, prior, GMNCC(standardize=True), reg_cfg, meas)
    cfg = LoopConfig(budget=2, alpha=1.0, n_mc=500, candidates=grid_angles(45, 15))
    cache = PathCache()
    rows = {p: run_trajectory(ctx, cfg, p, np.random.default_rng(0), cache=cache) for p in ("minimax", "fixed", "max_angle")}
    second = {tuple(rr[1]["views"][1]) for rr in rows.values()}
    assert cache.misses == 1 + len(second) and cache.hits == 2  # shot 1 computed once
    assert not rows["minimax"][0]["cached"] and rows["fixed"][0]["cached"] and rows["max_angle"][0]["cached"]
    shared = ("true_mtre", "case_bound", "bound", "maha", "start_losses", "start_dist", "fp_corr")
    for p in ("fixed", "max_angle"):
        assert all(rows[p][0][k] == rows["minimax"][0][k] for k in shared)
    # a fresh cache reproduces the shot (the bounds are seeded by the path, not the policy)
    again = run_trajectory(ctx, dataclasses.replace(cfg, budget=1), "random", np.random.default_rng(5), cache=PathCache())[0]
    assert again["case_bound"] == pytest.approx(rows["minimax"][0]["case_bound"], rel=1e-6)
    r0 = rows["minimax"][0]
    assert len(r0["start_losses"]) == 2 and len(r0["start_dist"]) == 2 and len(r0["start_dist"][0]) == 2
    assert min(r0["fp_corr"]) > 0.9, r0["fp_corr"]  # near the truth the footprints match
    assert rows["fixed"][1]["views"][1] == list(FIXED_PROTOCOL[1][1])


def test_oracle_start_registers_every_shot_from_the_truth_alone(monkeypatch):
    import x1nbv.plan.loop as loop
    from x1nbv.plan.loop import LoopConfig, PathCache, TrajectoryContext, run_trajectory
    from x1nbv.reg.pose import fragment_poses
    from x1nbv.reg.register import RegConfig
    from x1nbv.scene.targets import surface_points

    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1]))
    intr = small_detector(32, 128.0)
    iso, sid = vol.center(), 600.0
    r = MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr, device=DEV, dtype=f64, backend="torch", supersample=2)
    piv = torch.from_numpy(dec.pivots())
    xi_gt = torch.tensor([[0.03, -0.02, 0.01, 1.5, -1.0, 0.5], [-0.02, 0.03, 0.0, -1.0, 1.5, -1.0]], dtype=f64)
    T_gt = fragment_poses(xi_gt, piv).to(DEV)
    I = torch.eye(4, dtype=f64, device=DEV).repeat(2, 1, 1)
    q = [torch.from_numpy(surface_points(f.mask, 100, seed=0)).to(DEV) for f in dec.fragments]
    prior = PosePrior(I.clone(), piv.to(DEV), math.radians(5), 10.0)
    reg_cfg = RegConfig(scales=(16, 32), n_starts=2, search_cycles=1, search_half_mm=6.0, search_step_mm=2.0, body_hop=True)
    meas = _ToyMeasurement(MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2), intr, iso, sid, T_gt, [16, 32])
    ctx = TrajectoryContext(r, r64, intr, iso, sid, I, T_gt, q, prior, GMNCC(standardize=True), reg_cfg, meas)
    calls = []
    real = loop.register

    def spy(r_, intr_, rt_, pyr_, T0, loss_, cfg_, targets_, **kw):
        calls.append((T0.clone(), cfg_.n_starts, cfg_.body_hop, kw.get("extra_inits"), cfg_.scales))
        return real(r_, intr_, rt_, pyr_, T0, loss_, cfg_, targets_, **kw)

    monkeypatch.setattr(loop, "register", spy)
    cfg = LoopConfig(budget=2, alpha=1.0, n_mc=500, candidates=grid_angles(45, 15), restart_from_prior=True, oracle_start=True)
    rows = run_trajectory(ctx, cfg, "fixed", np.random.default_rng(0), cache=PathCache())
    assert len(calls) == 2  # one registration per shot, each from the truth alone
    for T0, n, hop, inits, sc in calls:
        assert torch.allclose(T0, T_gt) and n == 1 and not hop and inits is None and sc == (16, 32)
    assert ctx.reg_cfg.n_starts == 2 and ctx.reg_cfg.body_hop  # the context's configuration is untouched
    # one view leaves depth to the prior (MAP pulls it toward the prior mean); two views pin both bodies
    assert max(rows[1]["true_mtre"]) < 0.5, rows[1]["true_mtre"]
    assert len(rows[0]["start_losses"]) == 1
    import pytest

    with pytest.raises(ValueError):
        run_trajectory(ctx, LoopConfig(budget=1, candidates=grid_angles(45, 15), tracked=False, oracle_start=True), "fixed",
                       np.random.default_rng(0), cache=PathCache())
    # oracle basin: the finest stage alone (its own step sizes and trust radii), from the truth
    calls.clear()
    cfg = LoopConfig(budget=2, alpha=1.0, n_mc=500, candidates=grid_angles(45, 15), restart_from_prior=True, oracle_basin=True)
    rows = run_trajectory(ctx, cfg, "fixed", np.random.default_rng(0), cache=PathCache())
    assert len(calls) == 2
    for T0, n, hop, inits, sc in calls:
        assert torch.allclose(T0, T_gt) and n == 1 and not hop and inits is None and sc == (32,)
    lc = loop.local_fine_config(reg_cfg)
    assert lc.scales == (32,) and lc.search_cycles == 0 and lc.n_starts == 1 and not lc.body_hop
    assert math.isclose(lc.lr_trans, reg_cfg.lr_trans * 16 / 32) and math.isclose(lc.trust_trans_mm, reg_cfg.trust_trans_mm * 16 / 32)
    assert max(rows[1]["true_mtre"]) < 0.5, rows[1]["true_mtre"]
    with pytest.raises(ValueError):
        run_trajectory(ctx, LoopConfig(budget=1, candidates=grid_angles(45, 15), tracked=False, oracle_basin=True), "fixed",
                       np.random.default_rng(0), cache=PathCache())


def test_ambiguous_bodies_rule():
    from x1nbv.plan.loop import ambiguous_bodies

    tau, alpha = 1e-3, 4.0
    # final estimate: data 0.5, prior 3.0. Start 1 places body 0 10 mm away with data +0.004 and prior +1:
    # calibrated gap = 0.004 / (4e-3) + 1 = 2.0 < ln 20. The global search found body 1 at 6 mm with a gap of 50.
    diag = {"final_data": 0.5, "final_prior": 3.0, "polished_data_loss": [0.5, 0.504], "polished_prior": [3.0, 4.0],
            "polished_dist": [[0.0, 0.0], [10.0, 0.3]], "hop_alts": [[1, 0.55, 3.0, 6.0]]}
    amb, gap = ambiguous_bodies(diag, tau, alpha, 2.0, np.log(20))
    assert amb == [True, False] and abs(gap[0] - 2.0) < 1e-9 and abs(gap[1] - 12.5) < 1e-9
    diag["polished_data_loss"] = [0.5, 0.52]  # data much worse: gap 5 + 1 > ln 20
    assert ambiguous_bodies(diag, tau, alpha, 2.0, np.log(20))[0] == [False, False]
    # the selected start itself (distance 0 to the final estimate) never counts; a start the global search
    # moved away from (distance 9 mm) counts as an alternative
    diag["polished_dist"] = [[9.0, 0.0], [10.0, 0.3]]
    diag["polished_data_loss"] = [0.501, 0.52]
    assert ambiguous_bodies(diag, tau, alpha, 2.0, np.log(20))[0] == [True, False]
    assert ambiguous_bodies({}, tau, alpha, 2.0, 3.0) == ([], [])


def test_unregistered_body_keeps_the_prior():
    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1]))
    intr = small_detector(32, 128.0)
    r = MultiBodyRenderer(dec, intr, device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr, device=DEV, dtype=f64, backend="torch", supersample=2)
    I = torch.eye(4, dtype=f64, device=DEV).repeat(2, 1, 1)
    rt = torch.from_numpy(candidate_rt_inv([(0.0, 0.0), (30.0, 0.0)], vol.center(), 600.0)).to(DEV)
    with torch.no_grad():
        x = r64(rt, I)[:, 0]
    y = x + 0.02 * x.std() * torch.randn(x.shape, generator=torch.Generator(device=DEV).manual_seed(0), dtype=f64, device=DEV)
    prior = PosePrior(I.clone(), torch.from_numpy(dec.pivots()), math.radians(5), 10.0)
    from x1nbv.scene.targets import surface_points

    q = [torch.from_numpy(surface_points(f.mask, 100, seed=0)).to(DEV) for f in dec.fragments]
    st = posterior_state(r, x, y, rt, I, GMNCC(standardize=True), prior, 1e-4, 2.0, q, unregistered=[1])
    S = st.body_covariance()
    assert torch.allclose(S[6:, 6:], torch.linalg.inv(st.P[6:, 6:]), rtol=1e-8)  # body 1: the prior covariance
    assert float(S[:6, 6:].abs().max()) < 1e-12  # no coupling left
    st0 = posterior_state(r, x, y, rt, I, GMNCC(standardize=True), prior, 1e-4, 2.0, q)
    assert float(torch.trace(st0.body_covariance()[6:, 6:])) < 1e-2 * float(torch.trace(S[6:, 6:]))


def test_tempered_state_with_matching_alpha_is_the_tempered_posterior():
    """Estimator temperature tau = temper x tau_est, actual score covariance V = tau_est H, alpha = temper:
    the sandwich is the tempered posterior (H / tau + P)^-1, now and after any candidate view."""
    g = torch.Generator().manual_seed(3)
    p, kappa, tau_est = 12, 4.0, 0.3
    A = torch.randn(p, p, generator=g, dtype=f64)
    H = A @ A.T / p
    P = torch.diag(torch.rand(p, generator=g, dtype=f64) * 0.1 + 0.01)
    tau = kappa * tau_est
    q = [torch.randn(50, 3, generator=g, dtype=f64) * 20 for _ in range(2)]
    c = torch.stack([x.mean(0) for x in q])
    from x1nbv.fisher.tre import tre_metric

    M = torch.stack([tre_metric(q[k], c[k]) for k in range(2)])
    st = PosteriorState(H / tau + P, H, tau_est * H, P, tau, kappa, 0.01, M, q, c, None, kappa)
    assert torch.allclose(st.covariance(), torch.linalg.inv(H / tau + P), rtol=1e-10, atol=1e-12)
    B = torch.randn(3, p, p, generator=g, dtype=f64)
    Hv = B @ B.transpose(1, 2) / p
    S = predicted_covariances(st, Hv)
    for n in range(3):
        assert torch.allclose(S[n], torch.linalg.inv((H + Hv[n]) / tau + P), rtol=1e-9, atol=1e-12)


def test_gradient_policy_separation_relaxes_for_clustered_views():
    from x1nbv.plan.loop import separated_views

    acquired = [(0.0, 0.0), (10.0, 0.0)]
    views = [(0.0, 0.0), (5.0, 0.0), (12.0, 0.0), (35.0, 0.0), (8.0, 0.0)]
    ang = lambda v: min(view_angle_deg(v, a) for a in acquired)  # noqa: E731
    ok, thr = separated_views(views[1:], ang, 20.0)  # a view 20 deg away exists: unchanged rule
    assert thr == 20.0 and ok == [(35.0, 0.0)]
    ok, thr = separated_views([(5.0, 0.0), (12.0, 0.0), (8.0, 0.0)], ang, 20.0)  # none: 20 -> 10 -> 5 -> 2.5
    assert thr == 2.5 and set(ok) == {(5.0, 0.0)}
    ok, thr = separated_views([(10.2, 0.0)], ang, 20.0)  # 0.2 deg only: all remaining views
    assert thr == 0.0 and ok == [(10.2, 0.0)]
