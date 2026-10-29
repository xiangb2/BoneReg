"""Posterior state after a registration and predicted covariances for candidate views (brief 5.5-5.7).

After registering the acquired views at the estimate T_t (MAP, x1nbv.reg.register), the calibrated
posterior covariance is the M5 predictor (map_spectral) with the calibration alpha applied to the data
term only (the prior is known exactly; scaling it too under-covers one-view states, M5):
    Sigma_t = G^-1 (alpha V_t / tau^2 + P) G^-1,   G = H_t / tau + P,
with H_t the noise-aware loss Hessian and V_t the spectral score covariance summed over the acquired
views, P the prior Hessian, tau the estimator's temperature (x1nbv.fisher.predict).

A candidate view v (not yet acquired) adds its loss Hessian H_v, computed at T_t from rendered
derivatives (FD Jacobian, closed-form noise-aware Hessian with the acquired views' mean residual
level). Its score covariance is unknown before acquisition; it is modelled as V_v = tau H_v (the view
behaves like the efficient case at the current temperature), so
    Sigma(v) = G_v^-1 (alpha (V_t + tau H_v) / tau^2 + P) G_v^-1,   G_v = G + H_v / tau.
After the view is acquired and registered, the full predictor replaces this approximation.

Untracked C-arm: the state's parameters are the bodies (6K) followed by each acquired view's camera
correction (6 per view, x1nbv.reg.camera): the joint Jacobian has camera columns only in their own view
(`jacobian.camera_jacobian_fd` about the camera pivot) and the camera prior enters P. All criteria and
bounds use the bodies' marginal covariance (the cameras are nuisance). A candidate view brings its own
unknown camera: its Hessian over (bodies, camera) is reduced to the bodies by the Schur complement with
the camera prior, H_v,eff = H_bb - H_bc (H_cc + tau P_c)^-1 H_cb (exact in the efficient model).

Criteria (smaller is better unless stated), per candidate:
- minimax (ours): max_k e_k, e_k = sqrt(tr(M_k Sigma_kk)) the predicted RMS TRE over body k's
  surface targets (M_k = mean_q A_q^T A_q at the estimate);
- A-optimal: sum_k e_k^2;  D-optimal: log det Sigma;  E-optimal: largest eigenvalue of S Sigma S with
  rotations scaled to a 50 mm lever arm;
- expected information gain (larger is better): tr(F_v Sigma_t) with F_v = H_v / tau (full blocks),
  and its diagonal (FisherRF-style) version sum_i F_v,ii / F_t,ii with F_t = Sigma_t^-1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..fisher.fisher import flat, loss_hessian, noise_aware
from ..fisher.jacobian import camera_jacobian_fd, current_pivots, jacobian_fd
from ..fisher.predict import ResidualModel, data_terms, prior_hessian, residual_model
from ..fisher.tre import tre_metric
from ..geometry import apply
from ..render.multibody import MultiBodyRenderer

f64 = torch.float64


@dataclass
class PosteriorState:
    G: torch.Tensor  # (p, p) H_t / tau + P
    H: torch.Tensor  # (p, p) noise-aware loss Hessian of the acquired views
    V: torch.Tensor  # (p, p) spectral score covariance of the acquired views
    P: torch.Tensor  # (p, p) prior Hessian
    tau: float
    alpha: float
    rel_var: float  # mean residual variance / image variance over the acquired views
    M: torch.Tensor  # (K, 6, 6) TRE metrics at the estimate
    targets: list[torch.Tensor]  # per body (M_k, 3) at the estimate
    pivots: torch.Tensor  # (K, 3) at the estimate
    residual: ResidualModel | None = None
    temper: float = 1.0  # tau = temper x the residual tau (tempered estimator, x1nbv.reg.register)

    @property
    def K(self) -> int:
        return self.M.shape[0]

    @property
    def n_body(self) -> int:
        return 6 * self.K

    def covariance(self) -> torch.Tensor:
        """Joint covariance (bodies, then cameras if untracked)."""
        return sandwich_alpha(self.G, self.V / self.tau**2, self.P, self.alpha)

    def body_covariance(self) -> torch.Tensor:
        b = self.n_body
        return self.covariance()[:b, :b]


def sandwich_alpha(G: torch.Tensor, Vinfo: torch.Tensor, P: torch.Tensor, alpha: float) -> torch.Tensor:
    """G^-1 (alpha Vinfo + P) G^-1 for (..., p, p) (Vinfo = V / tau^2)."""
    Gi = torch.linalg.inv(0.5 * (G + G.transpose(-1, -2)))
    S = Gi @ (alpha * Vinfo + P) @ Gi
    return 0.5 * (S + S.transpose(-1, -2))


def posterior_state(
    r32: MultiBodyRenderer,
    x: torch.Tensor,
    y: torch.Tensor,
    rt_inv: torch.Tensor,
    T: torch.Tensor,
    loss: torch.nn.Module,
    prior,
    tau: float,
    alpha: float,
    targets_ref: list[torch.Tensor],
    cam_prior=None,
    unregistered: list[int] | None = None,
    temper: float = 1.0,
) -> PosteriorState:
    """x, y: (V, H, W) renders at the estimate and measurements at the working resolution; rt_inv the
    (estimated) cameras. With `cam_prior` (x1nbv.reg.camera.CameraPrior) the state includes each view's
    camera correction (untracked C-arm). Bodies in `unregistered` (flagged: implausible or ambiguous)
    keep no data information (their rows and columns of H and V are zeroed), so their covariance is the
    prior's and candidate views are judged by how much they would inform them from scratch."""
    Jb = flat(jacobian_fd(r32, rt_inv, T))
    P = prior_hessian(prior, r32, T)
    if cam_prior is not None:
        V, nb = Jb.shape[0], Jb.shape[1]
        Jc = camera_jacobian_fd(r32, rt_inv, base=T, pivot=cam_prior.pivot)  # (V, 6, H, W)
        J = torch.zeros(V, nb + 6 * V, *Jb.shape[2:], dtype=Jb.dtype, device=Jb.device)
        J[:, :nb] = Jb
        for v in range(V):
            J[v, nb + 6 * v : nb + 6 * v + 6] = Jc[v]
        P = torch.block_diag(P, cam_prior.precision(V, device=P.device))
    else:
        J = Jb
    res = residual_model(x, y)
    terms = data_terms(J, x, res, loss)
    H, Vs = terms.H, terms.V["spectral"]
    if unregistered:
        H, Vs = H.clone(), Vs.clone()
        for k in unregistered:
            sl = slice(6 * k, 6 * k + 6)
            H[sl, :] = 0.0
            H[:, sl] = 0.0
            Vs[sl, :] = 0.0
            Vs[:, sl] = 0.0
    q_now = [apply(T[k], targets_ref[k].to(T)) for k in range(T.shape[0])]
    c_now = current_pivots(r32, T)
    M = torch.stack([tre_metric(q_now[k], c_now[k]) for k in range(T.shape[0])])
    return PosteriorState(H / tau + P, H, Vs, P, tau, alpha, float(res.rel_var.mean()), M, q_now, c_now, res, temper)


def candidate_hessians(
    r32: MultiBodyRenderer, rt_cands: torch.Tensor, T: torch.Tensor, loss: torch.nn.Module, rel_var: float, chunk: int = 48,
    cam_prior=None, tau: float | None = None,
) -> torch.Tensor:
    """(N, 6K, 6K) noise-aware loss Hessians of the candidate views at the estimate T (closed form),
    for the bodies; with `cam_prior` (and `tau`) each candidate's own camera is eliminated (Schur
    complement with the camera prior in loss units, tau P_c)."""
    lv = noise_aware(loss, rel_var)
    out = []
    for i in range(0, rt_cands.shape[0], chunk):
        rt = rt_cands[i : i + chunk]
        with torch.no_grad():
            x = r32(rt, T)[:, 0]
        J = flat(jacobian_fd(r32, rt, T))
        if cam_prior is not None:
            Jc = camera_jacobian_fd(r32, rt, base=T, pivot=cam_prior.pivot)
            H = loss_hessian(torch.cat([J, Jc], 1), x, lv)  # (n, nb + 6, nb + 6)
            nb = J.shape[1]
            Pc = tau * cam_prior.precision(1, device=H.device)
            Hbb, Hbc, Hcc = H[:, :nb, :nb], H[:, :nb, nb:], H[:, nb:, nb:] + Pc
            H = Hbb - Hbc @ torch.linalg.solve(Hcc, Hbc.transpose(1, 2))
            out.append(0.5 * (H + H.transpose(1, 2)))
            del Jc
        else:
            out.append(loss_hessian(J, x, lv))
        del J, x
    return torch.cat(out)


def predicted_covariances(state: PosteriorState, Hv: torch.Tensor) -> torch.Tensor:
    """(N, p, p) posterior covariance if each candidate (Hv (N, p, p)) were added."""
    tau = state.tau
    p, nb = state.G.shape[0], Hv.shape[-1]
    if nb < p:  # bodies first, then the acquired views' cameras (untracked)
        Hp = torch.zeros(Hv.shape[0], p, p, dtype=Hv.dtype, device=Hv.device)
        Hp[:, :nb, :nb] = Hv
        Hv = Hp
    G = state.G[None] + Hv / tau
    Vinfo = (state.V[None] + (tau / state.temper) * Hv) / tau**2  # the new view's score covariance: residual tau x H_v
    return sandwich_alpha(G, Vinfo, state.P[None].expand_as(G), state.alpha)


def body_rms(Sigma: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """(..., K) predicted RMS TRE per body: sqrt(tr(M_k Sigma_kk))."""
    K = M.shape[0]
    blocks = torch.stack([Sigma[..., 6 * k : 6 * k + 6, 6 * k : 6 * k + 6] for k in range(K)], -3)  # (..., K, 6, 6)
    return torch.einsum("kij,...kji->...k", M, blocks).clamp(min=0).sqrt()


def criteria(Sigma: torch.Tensor, state: PosteriorState, Hv: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Criterion values per candidate (N,), smaller is better (EIG negated). Sigma may be joint (bodies,
    then cameras): every criterion uses the bodies' marginal block; Hv is per body block (N, 6K, 6K)."""
    nb = state.n_body
    Sigma = Sigma[..., :nb, :nb]
    e = body_rms(Sigma, state.M)
    p = Sigma.shape[-1]
    s = torch.tensor([50.0] * 3 + [1.0] * 3, dtype=f64, device=Sigma.device).repeat(p // 6)
    Ss = Sigma * s[:, None] * s[None, :]
    out = {
        "minimax": e.max(-1).values,
        "aopt": (e * e).sum(-1),
        "dopt": torch.linalg.slogdet(Sigma).logabsdet,
        "eopt": torch.linalg.eigvalsh(0.5 * (Ss + Ss.transpose(-1, -2)))[..., -1],
    }
    if Hv is not None:
        St = state.body_covariance()
        Fv = Hv[..., :nb, :nb] / state.tau
        Ft = torch.linalg.inv(St)
        out["eig_full"] = -torch.einsum("nij,ji->n", Fv, St)
        out["eig_diag"] = -(torch.diagonal(Fv, dim1=-2, dim2=-1) / torch.diagonal(Ft)).sum(-1)
    return out
