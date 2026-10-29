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
