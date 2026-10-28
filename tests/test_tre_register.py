"""TRE propagation, surface targets, and the local registration solvers."""

import numpy as np
import torch

from tests.phantoms import phantom, small_detector
from x1nbv.fisher.fisher import flat, gmncc_hessian
from x1nbv.fisher.jacobian import jacobian_fd
from x1nbv.fisher.tre import displacement, mean_square_tre, mean_square_tre_rel_se, point_jacobian, tre_metric
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.register import refine_lbfgs, refine_newton
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.fragments import decompose, explicit_body_plan
from x1nbv.scene.targets import surface_points
from x1nbv.scene.volume import Volume

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_point_jacobian_is_first_order_displacement():
    g = torch.Generator().manual_seed(0)
    q = 40 * torch.randn(20, 3, generator=g, dtype=torch.float64)
    c = torch.tensor([3.0, -2.0, 5.0], dtype=torch.float64)
    xi = 1e-6 * torch.randn(6, generator=g, dtype=torch.float64)
    lin = (point_jacobian(q, c) @ xi)  # (20, 3)
    assert torch.allclose(displacement(xi, q, c), lin, rtol=1e-4, atol=1e-12)


def test_mean_square_tre_matches_sampling():
    g = torch.Generator().manual_seed(1)
    q = 30 * torch.randn(50, 3, generator=g, dtype=torch.float64)
    c = torch.zeros(3, dtype=torch.float64)
    L = torch.randn(6, 6, generator=g, dtype=torch.float64) * torch.tensor([1e-3] * 3 + [0.1] * 3, dtype=torch.float64)[:, None]
    S = L @ L.T
    xi = torch.randn(20000, 6, generator=g, dtype=torch.float64) @ L.T
    emp = (displacement(xi, q, c) ** 2).sum(-1).mean()
    assert abs(float(emp / mean_square_tre(S, q, c)) - 1) < 0.03


def test_mean_square_tre_standard_error_matches_sampling():
    g = torch.Generator().manual_seed(2)
    q = 30 * torch.randn(50, 3, generator=g, dtype=torch.float64)
    c = torch.randn(3, generator=g, dtype=torch.float64)
    L = torch.randn(6, 6, generator=g, dtype=torch.float64) * torch.tensor([1e-3] * 3 + [0.1] * 3, dtype=torch.float64)[:, None]
    S = L @ L.T
    M = tre_metric(q, c)
    assert abs(float(torch.trace(M @ S) / mean_square_tre(S, q, c)) - 1) < 1e-12
    n, reps = 50, 4000
    xi = torch.randn(reps, n, 6, generator=g, dtype=torch.float64) @ L.T
    means = ((xi @ M) * xi).sum(-1).mean(1)  # (reps,) n-draw msTRE estimates
    rel = means.std() / means.mean()
    assert abs(float(rel / mean_square_tre_rel_se(S, q, c, n)) - 1) < 0.05


def test_surface_points_on_sphere():
    n = 40
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1)
    A = np.diag([0.8, 0.8, 0.8, 1.0])
    A[:3, 3] = [10.0, -5.0, 2.0]
    world = idx * 0.8 + A[:3, 3]
    center = A[:3, 3] + 0.8 * (n - 1) / 2
    mask = (np.linalg.norm(world - center, axis=-1) <= 12.0).astype(np.uint8)
    pts = surface_points(Volume(mask, A), 200)
    rad = np.linalg.norm(pts - center, axis=1)
    assert pts.shape == (200, 3)
    assert np.all(np.abs(rad - 12.0) < 0.8)  # within one voxel of the true surface
    # spread over the sphere, not clustered
    assert np.abs((pts - center).mean(0)).max() < 1.5


def test_newton_and_lbfgs_reach_the_same_minimum():
    vol, lab = phantom(True, blur=1.0)
    # only the ellipsoid moves: the sphere's spin is nearly unobservable (flat loss valley)
    dec = decompose(vol, lab, explicit_body_plan({"b2": [2]}, static_labels=[1, 3]))
    r = MultiBodyRenderer(dec, small_detector(32, 128.0), device=DEV, step_mm=0.4, dtype=torch.float64, backend="torch")
    rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, vol.center(), 600.0) for o, a in ((0, 0), (40, 10))]))
    loss = GMNCC(standardize=True)
    with torch.no_grad():
        x = r(rt)
    g = torch.Generator().manual_seed(4)
    y = x + 0.05 * x.std() * torch.randn(x.shape, generator=g, dtype=x.dtype).to(x.device)
    J = flat(jacobian_fd(r, rt))
    H = gmncc_hessian(J, x[:, 0], loss).sum(0)
    xi_n, info_n = refine_newton(r, rt, y, loss, H)
    xi_l, info_l = refine_lbfgs(r, rt, y, loss)
    assert info_n["n_iter"] < 60
    # Newton runs to a zero gradient; L-BFGS stops a little earlier in flat valleys (its loss is
    # never lower, and the two agree to a few % of the noise-induced offset)
    assert info_n["loss"] <= info_l["loss"] + 1e-12
    assert info_n["grad_inf"] < 1e-6
    assert float((xi_n - xi_l).norm() / xi_n.norm()) < 0.05
    # the noisy optimum moved away from the truth (the test is not trivially at zero)
    assert float(xi_n[:, 3:].abs().max()) > 1e-3
