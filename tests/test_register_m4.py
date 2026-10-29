"""M4 registration pieces on the synthetic phantom (inverse crime: the measurement is our own render)."""

import numpy as np
import torch

from tests.phantoms import phantom, small_detector
from x1nbv.fisher.fisher import flat, loss_hessian
from x1nbv.fisher.jacobian import body_poses, current_pivots, jacobian_fd
from x1nbv.fisher.tre import pose_tre, tre_metric
from x1nbv.geometry import apply
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.pose import fragment_poses
from x1nbv.reg.register import RegConfig, adam_stage, register, translation_search, weakest_directions
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.fragments import decompose, explicit_body_plan
from x1nbv.scene.synth import on_detector_fraction
from x1nbv.scene.targets import surface_points

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BACKEND = "triton" if DEV == "cuda" else "torch"


def _scene():
    vol, lab = phantom(True, blur=1.0)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2], "b3": [3]}, static_labels=[1]))
    intr = small_detector(64, 128.0)
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, vol.center(), 600.0) for o, a in ((0, 0), (35, 0), (0, -30))]))
    q = [torch.from_numpy(surface_points(f.mask, 100, seed=0)) for f in dec.fragments]
    return vol, dec, intr, rt, q


def test_pose_tre():
    q = torch.randn(30, 3, dtype=torch.float64) * 20
    I = torch.eye(4, dtype=torch.float64)
    assert float(pose_tre(I, I, q).max()) == 0.0
    T = I.clone()
    T[:3, 3] = torch.tensor([3.0, -4.0, 0.0])
    assert torch.allclose(pose_tre(T, I, q), torch.full((30,), 5.0, dtype=torch.float64))


def test_weakest_directions_are_generalized_eigenvectors():
    vol, dec, intr, rt, q = _scene()
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    base = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
    loss = GMNCC(standardize=True)
    D, lam = weakest_directions(r, rt.to(DEV), base, loss, [x.to(DEV) for x in q], 2)
    with torch.no_grad():
        x = r(rt.to(DEV), base)
    H = loss_hessian(flat(jacobian_fd(r, rt.to(DEV), base)), x[:, 0], loss).sum(0)
    c = current_pivots(r, base)
    M = torch.block_diag(*[tre_metric(q[k].to(DEV), c[k]) / 2 for k in range(2)])
    for i in range(2):
        v = D[i].flatten()
        assert abs(float(v @ M @ v) - 1) < 1e-8
        assert torch.allclose(H @ v, lam[i] * (M @ v), rtol=1e-5, atol=1e-8 * float(H.abs().max()))
    assert float(lam[0]) <= float(lam[1])


def test_translation_search_recovers_a_grid_offset():
    vol, dec, intr, rt, q = _scene()
    rt = rt.to(DEV)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
    with torch.no_grad():
        y = r(rt, I)
        bg = r.render_background(rt)
    T = I.clone()
    T[0, :3, 3] = torch.tensor([6.0, -4.0, 2.0], dtype=torch.float64)  # body 0 displaced by grid steps
    cfg = RegConfig(search_half_mm=8.0, search_step_mm=2.0, search_chunk=100)
    T2, info = translation_search(r, rt, y, GMNCC(standardize=True), T, 0, bg, cfg)
    assert info["n_candidates"] == 9**3
    assert torch.allclose(T2[0], I[0], atol=1e-12)
    assert torch.equal(T2[1], T[1])


def test_register_recovers_the_truth_from_a_perturbed_start():
    vol, dec, intr, rt, q = _scene()
    rt = rt.to(DEV)
    piv = torch.from_numpy(dec.pivots())
    xi_gt = torch.tensor([[0.05, -0.03, 0.02, 2.0, -1.5, 1.0], [-0.04, 0.06, 0.0, -1.0, 2.0, -2.5]], dtype=torch.float64)
    T_gt = fragment_poses(xi_gt, piv).to(DEV)
    xi0 = xi_gt + torch.tensor([[0.04, 0.03, -0.05, 3.0, 2.0, -2.0], [0.03, -0.04, 0.04, -2.0, -3.0, 2.0]], dtype=torch.float64)
    T0 = fragment_poses(xi0, piv).to(DEV)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr.resized(32), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
    pyr = {}
    with torch.no_grad():
        for s in (16, 32):
            r.set_intrinsics(intr.resized(s))
            pyr[s] = r(rt, T_gt).double()
    cfg = RegConfig(scales=(16, 32), n_starts=2, search_cycles=1, search_half_mm=6.0, search_step_mm=2.0)
    qd = [x.to(DEV) for x in q]
    T_hat, info = register(r, intr, rt, pyr, T0, GMNCC(standardize=True), cfg, qd, r_polish=r64)
    init = [float(pose_tre(T0[k], T_gt[k], qd[k]).mean()) for k in range(2)]
    fin = [float(pose_tre(T_hat[k], T_gt[k], qd[k]).mean()) for k in range(2)]
    assert min(init) > 2.0
    assert max(fin) < 0.05, (init, fin, info["starts"])
    assert info["polish"]["grad_inf"] < 1e-5
    assert r.height == 32  # left at the finest scale


def test_on_detector_fraction():
    vol, dec, intr, rt, q = _scene()
    f = on_detector_fraction(dec, intr.resized(32), rt, device=DEV)
    assert f.shape == (2, 3)
    assert np.all(f > 0.99)
    far = torch.from_numpy(np.stack([carm_rt_inv(0, 0, vol.center() + np.array([90.0, 0, 0]), 600.0)]))
    f2 = on_detector_fraction(dec, intr.resized(32), far, device=DEV)
    assert np.all(f2 < 0.05)


def test_adam_trust_region_bounds_each_body_step():
    vol, dec, intr, rt, q = _scene()
    rt = rt.to(DEV)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
    with torch.no_grad():
        y = r(rt, I)
        bg = r.render_background(rt)
    T0 = I.clone()
    T0[:, :3, 3] = torch.tensor([[6.0, -4.0, 3.0], [-5.0, 4.0, 2.0]], dtype=torch.float64)  # 7-8 mm off
    cfg = RegConfig(trust_trans_mm=1.0, trust_rot_deg=1.0, max_iter=60)
    T, info = adam_stage(r, rt, y, GMNCC(standardize=True), T0, cfg, bg, lr_scale=2.0)  # radius 2 mm, 2 deg
    c0 = current_pivots(r, T0)
    c1 = current_pivots(r, T)
    assert float((c1 - c0).norm(dim=1).max()) <= 2.0 + 1e-9
    ang = torch.arccos(((torch.diagonal(T[:, :3, :3] @ T0[:, :3, :3].transpose(1, 2), dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1))
    assert float(ang.max()) <= np.deg2rad(2.0) + 1e-9
    assert info["n_at_trust_bound"] >= 1  # the truth is outside the region, so the bound is active


import pytest


@pytest.mark.parametrize("coarse_prior,select", [(False, "map"), (True, "map"), (True, "map_polished")])
def test_map_start_selection_picks_the_lowest_map_objective(coarse_prior, select):
    import math

    from x1nbv.reg.prior import PosePrior

    vol, dec, intr, rt, q = _scene()
    rt = rt.to(DEV)
    piv = torch.from_numpy(dec.pivots())
    xi_gt = torch.tensor([[0.05, -0.03, 0.02, 2.0, -1.5, 1.0], [-0.04, 0.06, 0.0, -1.0, 2.0, -2.5]], dtype=torch.float64)
    T_gt = fragment_poses(xi_gt, piv).to(DEV)
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr.resized(32), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
    pyr = {}
    with torch.no_grad():
        for s in (16, 32):
            r.set_intrinsics(intr.resized(s))
            pyr[s] = r(rt, T_gt).double()
    prior = PosePrior(I.clone(), piv.to(DEV), math.radians(5), 10.0)
    cfg = RegConfig(scales=(16, 32), n_starts=2, search_cycles=1, search_half_mm=6.0, search_step_mm=2.0, select=select,
                    coarse_prior=coarse_prior)
    qd = [x.to(DEV) for x in q]
    T_hat, info = register(r, intr, rt, pyr, I, GMNCC(standardize=True), cfg, qd, r_polish=r64, prior=prior)
    objs = info["start_objectives"]
    assert len(objs) == 2 and info["select_tau"] > 0
    if select == "map":
        assert info["best_start"] == int(np.argmin(objs))
    else:
        pol = info["polished_start_objectives"]
        assert len(pol) == 2 and info["best_start"] == int(np.argmin(pol)) and info["polish"]["tau"] == info["select_tau"]
    assert max(float(pose_tre(T_hat[k], T_gt[k], qd[k]).mean()) for k in range(2)) < 0.1
    weights = [st.get("prior_weight", 0.0) for u in info["starts"] for st in u["stages"] if "search" not in st]
    assert (min(weights) > 0) if coarse_prior else (max(weights) == 0)


def test_extra_init_adds_starts_and_float32_candidate_polish():
    import math

    from x1nbv.reg.prior import PosePrior

    vol, dec, intr, rt, q = _scene()
    rt = rt.to(DEV)
    piv = torch.from_numpy(dec.pivots())
    xi_gt = torch.tensor([[0.05, -0.03, 0.02, 2.0, -1.5, 1.0], [-0.04, 0.06, 0.0, -1.0, 2.0, -2.5]], dtype=torch.float64)
    T_gt = fragment_poses(xi_gt, piv).to(DEV)
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
    T_warm = fragment_poses(xi_gt + 0.3 * torch.tensor([[0.02] * 3 + [3.0] * 3] * 2, dtype=torch.float64), piv).to(DEV)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr.resized(32), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
    pyr = {}
    with torch.no_grad():
        for s in (16, 32):
            r.set_intrinsics(intr.resized(s))
            pyr[s] = r(rt, T_gt).double()
    prior = PosePrior(I.clone(), piv.to(DEV), math.radians(5), 10.0)
    cfg = RegConfig(scales=(16, 32), n_starts=4, search_cycles=1, search_half_mm=6.0, search_step_mm=2.0, select="map_polished",
                    coarse_prior=True, body_hop=True, hop_scale=16, hop_iter=20, hop_min_sep_mm=4.0)
    qd = [x.to(DEV) for x in q]
    T_hat, info = register(r, intr, rt, pyr, T_warm, GMNCC(standardize=True), cfg, qd, r_polish=r64, prior=prior, extra_inits=[I])
    assert len(info["start_poses"]) == 4 and info["start_used_search"] == [False, True, False, True]
    assert info["start_eigenvalues"] == []  # no perturbed starts: the extra init filled them
    assert len(info["polished_start_objectives"]) == 4 and info["polish"]["candidate_seconds"] > 0
    alts = info["hop"]["alternatives"]
    assert len(alts) >= 2 and all(a["dO"] > 0 for a in alts)  # at the truth no alternative beats the estimate
    assert info["hop"]["accepted"] == []
    assert max(float(pose_tre(T_hat[k], T_gt[k], qd[k]).mean()) for k in range(2)) < 0.1
    _, info1 = register(r, intr, rt, pyr, I, GMNCC(standardize=True), cfg, qd, r_polish=r64, prior=prior, extra_inits=[I])
    assert len(info1["start_eigenvalues"]) == 1  # extra init equal to T0: perturbed starts instead


def test_body_hop_moves_a_body_out_of_a_wrong_basin():
    import math

    from x1nbv.reg.prior import PosePrior
    from x1nbv.reg.register import body_hop

    vol, dec, intr, rt, q = _scene()
    rt = rt.to(DEV)
    piv = torch.from_numpy(dec.pivots())
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    pyr = {}
    with torch.no_grad():
        for s in (16, 32):
            r.set_intrinsics(intr.resized(s))
            pyr[s] = r(rt, I).double()  # truth = identity
    T = I.clone()
    T[1, :3, 3] = torch.tensor([6.0, -6.0, 0.0], dtype=torch.float64)  # body 1 parked 8.5 mm off
    prior = PosePrior(I.clone(), piv.to(DEV), math.radians(5), 10.0)
    cfg = RegConfig(scales=(16, 32), search_half_mm=8.0, search_step_mm=2.0, hop_scale=16, hop_iter=40, hop_min_sep_mm=4.0)
    qd = [x.to(DEV) for x in q]
    T2, info = body_hop(r, intr, rt, pyr, T, GMNCC(standardize=True), cfg, prior, 1e-3, qd)
    assert [a["body"] for a in info["accepted"]] == [1]
    assert float(pose_tre(T2[1], I[1], qd[1]).mean()) < 1.0


def test_temper_scales_the_estimator_temperature():
    import math

    from x1nbv.reg.prior import PosePrior

    vol, dec, intr, rt, q = _scene()
    rt = rt.to(DEV)
    piv = torch.from_numpy(dec.pivots())
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
    r = MultiBodyRenderer(dec, intr.resized(32), device=DEV, backend=BACKEND, supersample=2)
    r64 = MultiBodyRenderer(dec, intr.resized(32), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
    pyr = {}
    with torch.no_grad():
        for s in (16, 32):
            r.set_intrinsics(intr.resized(s))
            x = r(rt, I).double()  # with noise: a zero residual has no temperature
            pyr[s] = x + 0.02 * x.std() * torch.randn(x.shape, generator=torch.Generator(device=DEV).manual_seed(s), dtype=x.dtype, device=DEV)
    prior = PosePrior(I.clone(), piv.to(DEV), math.radians(5), 10.0)
    qd = [x.to(DEV) for x in q]
    out = {}
    for kappa in (1.0, 4.0):
        cfg = RegConfig(scales=(16, 32), n_starts=2, search_cycles=1, search_half_mm=4.0, search_step_mm=2.0, select="map_polished",
                        coarse_prior=True, temper=kappa)
        _, info = register(r, intr, rt, pyr, I, GMNCC(standardize=True), cfg, qd, r_polish=r64, prior=prior)
        out[kappa] = info["polish"]
        assert info["polish"]["temper"] == kappa and abs(info["polish"]["tau"] - kappa * info["polish"]["tau_est"]) < 1e-12 * info["polish"]["tau"]
        assert all(st["prior_weight"] > 0 for u in info["starts"] for st in u["stages"] if "search" not in st)
