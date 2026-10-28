"""M3 gate, check (c): Monte Carlo covariance of the registration vs the predicted covariance.

For each case: noise-free multi-body DRRs x_v (3 views, synthetic C-arm) at the ground truth; n_rep
times add white Gaussian noise of std eta * std(x_v) per view and re-register all moving bodies from
the ground truth (local minimization of sum_v (1 - similarity), float64 torch backend, to a zero
gradient). The empirical second moment of xi_hat about the truth is compared with:
- `noise_aware`: sandwich H^{-1} V H^{-1} of the loss linearized around a noisy measurement
  (x1nbv.fisher.fisher.noise_aware; main prediction for gmNCC);
- `plain`: the same linearized at the noise-free image (y = x);
- `crb`: inverse profiled Gaussian Fisher information (unknown gain and offset per view), the bound
  for any unbiased estimator; the global-NCC registration is its maximum-likelihood estimator.
Jacobians: production path (Triton float32 FD at the brief's steps). Registration:
quasi-Newton (BFGS updates starting from the predicted Hessian) with a backtracking line search, run
until the step is below tol_rel of the predicted error scale; the minimum does not depend on the
metric (checked against L-BFGS on the first draw of the main noise level of every case and loss:
L-BFGS stops earlier in flat valleys, never at a lower loss).
Case selection: by default a case is used only if every moving body's centroid projects inside the
detector (10% margin) in all views. With --freeze-invisible, bodies failing that are held static
(part of the background, known) and the case is used if >= --min-moving bodies remain.
Comparisons: tr(S_pred^{-1} S_emp) / p, per body the ratio of mean squared TRE over 300 surface points
(exact displacement for the empirical side), per-parameter variance ratios, bias. Each msTRE ratio
carries two standard errors: `se` from the spread of the per-draw values (std / sqrt(n)) and
`se_model`, the spread if the prediction were exact (x1nbv.fisher.tre.mean_square_tre_rel_se).
Noise draws use --seed; surface targets use --target-seed (default: --seed), so a confirmation run
can redraw the noise on the same targets.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from x1nbv.fisher.fisher import (
    flat,
    loss_hessian,
    noise_aware,
    profiled_information,
    sandwich,
    score_matrix_autograd,
)
from x1nbv.fisher.jacobian import jacobian_fd
from x1nbv.fisher.tre import displacement, mean_square_tre, mean_square_tre_rel_se
from x1nbv.geometry import Intrinsics, project
from x1nbv.reg.losses import GMNCC, NCC
from x1nbv.reg.register import refine_lbfgs, refine_newton
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.cases import bone_centroid, pengwin_case
from x1nbv.scene.fragments import decompose, pengwin_body_plan, restrict_plan
from x1nbv.scene.targets import surface_points

DEV = torch.device("cuda")
PENGWIN_INTR = Intrinsics(sdd=1020.0, delx=0.194, dely=0.194, x0=0.0, y0=0.0, height=1436, width=1436)
LOSSES = {"gmncc": lambda: GMNCC(standardize=True), "ncc": lambda: NCC(standardize=True)}


def predictions(J, x, loss, sig2):
    """Predicted covariances (p, p) for white noise of variance sig2 (V,) in DRR units."""
    xs = x.double()
    rel_var = sig2 / xs.var(dim=(-2, -1), correction=0)
    out = {}
    for kind in ("noise_aware", "plain"):
        # one relative noise level for all views (same eta), so one noise-aware loss suffices
        lx = noise_aware(loss, float(rel_var.mean())) if kind == "noise_aware" else loss
        H = loss_hessian(J, xs, lx).sum(0)
        A = score_matrix_autograd(J, xs, lx)
        V = (sig2[:, None, None] * (A @ A.transpose(1, 2))).sum(0)
        out[kind] = sandwich(H, V)
        if kind == "noise_aware":
            out["metric"] = H
    out["crb"] = torch.linalg.inv(profiled_information(J, xs, sig2).sum(0))
    return out


def body_visible(c: np.ndarray, rt: torch.Tensor, intr: Intrinsics, margin: float) -> bool:
    uv, _ = project(torch.from_numpy(c)[None], rt, intr)
    lo, hi = margin * intr.width, (1 - margin) * intr.width
    return bool(((uv >= lo) & (uv <= hi)).all())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m3_monte_carlo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-seed", type=int, default=None, help="surface-target sampling seed (default: --seed)")
    ap.add_argument("--candidates", type=int, nargs="*", default=[2, 4, 8, 18, 26, 30, 48, 59, 78, 82])
    ap.add_argument("--n-cases", type=int, default=3)
    ap.add_argument("--views", default="0,0;30,0;0,30")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--n-rep", type=int, default=200, help="draws at the main noise level (first of --etas)")
    ap.add_argument("--n-rep-sweep", type=int, default=100, help="draws at the other noise levels")
    ap.add_argument("--tol-rel", type=float, default=1e-3)
    ap.add_argument("--etas", type=float, nargs="*", default=[0.05, 0.02, 0.1, 0.2])
    ap.add_argument("--losses", nargs="*", default=["gmncc", "ncc"])
    ap.add_argument("--ncc-etas", type=float, nargs="*", default=[0.05])
    ap.add_argument("--n-lbfgs-check", type=int, default=1)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--h-rot", type=float, default=1e-3)
    ap.add_argument("--h-trans", type=float, default=0.1)
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--fov-margin", type=float, default=0.1)
    ap.add_argument("--sid", type=float, default=None)
    ap.add_argument("--freeze-invisible", action="store_true", help="hold bodies outside the margin static")
    ap.add_argument("--min-moving", type=int, default=2)
    args = ap.parse_args()
    if args.sid is None:
        geo = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))
        args.sid = geo["per_subject_median_of_source_to_pelvis_centroid"]
    if args.target_seed is None:
        args.target_seed = args.seed
    out = start_run(args.out, vars(args), seed=args.seed)
    angles = [tuple(float(v) for v in a.split(",")) for a in args.views.split(";")]
    intr = PENGWIN_INTR.resized(args.res)
    rows, reps, info = [], [], {}
    n_done = 0
    for cid in args.candidates:
        if n_done >= args.n_cases:
            break
        vol, lab = pengwin_case(cid)
        plan = pengwin_body_plan(lab, vol.voxel_volume, anchor="sacrum+hip")
        dec = decompose(vol, lab, plan)
        iso = bone_centroid(vol, lab)
        rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, iso, args.sid) for o, a in angles]))
        vis = [all(body_visible(f.centroid, rt[v], intr, args.fov_margin) for v in range(len(angles))) for f in dec.fragments]
        name = f"pengwin{cid:03d}"
        frozen = []
        if args.freeze_invisible and not all(vis) and sum(vis) >= args.min_moving:
            frozen = [f.name for f, v in zip(dec.fragments, vis) if not v]
            dec = decompose(vol, lab, restrict_plan(plan, [k + 1 for k, v in enumerate(vis) if v]))
            vis = [True] * dec.n_moving
        del vol, lab
        if not all(vis):
            info[name] = {"skipped": "a body centroid projects outside the detector (margin) in some view", "visible": vis}
            print(f"{name}: skipped {vis}", flush=True)
            continue
        n_done += 1
        t_case = time.perf_counter()
        rt = rt.to(DEV)
        r32 = MultiBodyRenderer(dec, intr, device=DEV, backend="triton", supersample=args.supersample)
        r64 = MultiBodyRenderer(dec, intr, device=DEV, dtype=torch.float64, backend="torch", supersample=args.supersample)
        with torch.no_grad():
            x = r64(rt)  # (V, 1, H, W) noise-free images at the ground truth
        J = flat(jacobian_fd(r32, rt, h_rot=args.h_rot, h_trans=args.h_trans))
        K, p = dec.n_moving, 6 * dec.n_moving
        q = [torch.from_numpy(surface_points(f.mask, args.n_targets, seed=args.target_seed)).to(DEV) for f in dec.fragments]
        c = r64.pivots
        sd = x[:, 0].std(dim=(-2, -1), correction=0)
        info[name] = {"bodies": [f.name for f in dec.fragments], "volumes_cm3": [round(f.volume_mm3 / 1e3, 2) for f in dec.fragments],
                      "frozen_bodies": frozen, "image_std": sd.tolist()}
        for lname in args.losses:
            loss = LOSSES[lname]()
            for eta in (args.etas if lname == "gmncc" else args.ncc_etas):
                sig2 = (eta * sd) ** 2
                P = predictions(J, x[:, 0], loss, sig2)
                gen = torch.Generator(device=DEV).manual_seed(args.seed + int(1e4 * eta) + 7 * cid)
                xis, infos = [], []
                main_level = eta == args.etas[0]
                n_rep = args.n_rep if main_level else args.n_rep_sweep
                # stop when the step is below tol_rel of the predicted error scale (rotations x 50 mm):
                # converged points then agree with tight convergence to ~1e-3 relative (M3 development)
                sc = torch.tensor([50.0] * 3 + [1.0] * 3, dtype=torch.float64, device=DEV).repeat(K)
                tol = args.tol_rel * float((torch.diagonal(P["noise_aware"]) * sc**2).mean().sqrt())
                t0 = time.perf_counter()
                for i in range(n_rep):
                    y = x + eta * sd[:, None, None, None] * torch.randn(x.shape, generator=gen, device=DEV, dtype=x.dtype)
                    xi, it = refine_newton(r64, rt, y, loss, P["metric"], tol_step=tol)
                    if main_level and i < args.n_lbfgs_check:
                        xl, il = refine_lbfgs(r64, rt, y, loss)
                        it["newton_vs_lbfgs_rel"] = float((xi - xl).norm() / xi.norm())
                        it["newton_minus_lbfgs_loss"] = it["loss"] - il["loss"]
                        it["lbfgs_n_eval"] = il["n_eval"]
                    xis.append(xi.flatten())
                    infos.append(it)
                    reps.append({"case": name, "loss": lname, "eta": eta, "rep": i, **{f"xi{j}": float(v) for j, v in enumerate(xi.flatten())},
                                 **{("loss_value" if k == "loss" else k): v for k, v in it.items()}})
                t_reg = (time.perf_counter() - t0) / n_rep
                X = torch.stack(xis)  # (n, p)
                E = X.T @ X / len(X)  # second moment about the truth
                Ec = torch.cov(X.T, correction=1)
                bias_z = (X.mean(0) / X.std(0, correction=1)).abs().max()
                for kind in ("noise_aware", "plain", "crb"):
                    S = P[kind]
                    row = {"case": name, "loss": lname, "eta": eta, "prediction": kind, "p": p, "n_rep": n_rep, "tol_step_mm": tol,
                           "trace_ratio": float(torch.trace(torch.linalg.solve(S, E))) / p,
                           "trace_ratio_centered": float(torch.trace(torch.linalg.solve(S, Ec))) / p,
                           "var_ratio_median": float((torch.diagonal(E) / torch.diagonal(S)).median()),
                           "var_ratio_min": float((torch.diagonal(E) / torch.diagonal(S)).min()),
                           "var_ratio_max": float((torch.diagonal(E) / torch.diagonal(S)).max()),
                           "max_abs_bias_over_std": float(bias_z), "s_per_reg": t_reg,
                           "newton_iters_median": float(np.median([i["n_iter"] for i in infos])),
                           "newton_iters_max": int(max(i["n_iter"] for i in infos)),
                           "newton_vs_lbfgs_rel_max": max(i.get("newton_vs_lbfgs_rel", 0.0) for i in infos),
                           "newton_minus_lbfgs_loss_max": max(i.get("newton_minus_lbfgs_loss", -np.inf) for i in infos),
                           "newton_grad_inf_max": max(i["grad_inf"] for i in infos)}
                    for k in range(K):
                        b = slice(6 * k, 6 * k + 6)
                        d2 = (displacement(X[:, b], q[k], c[k]) ** 2).sum(-1).mean(-1)  # (n,) per-draw msTRE
                        emp = float(d2.mean())
                        pred = float(mean_square_tre(S[b, b], q[k], c[k]))
                        row[f"pred_rms_tre_{k}"] = pred**0.5
                        row[f"emp_rms_tre_{k}"] = emp**0.5
                        row[f"mstre_ratio_{k}"] = emp / pred
                        row[f"mstre_ratio_se_{k}"] = float(d2.std(correction=1)) / len(d2) ** 0.5 / pred
                        row[f"mstre_ratio_se_model_{k}"] = float(mean_square_tre_rel_se(S[b, b], q[k], c[k], len(d2)))
                    rows.append(row)
                print(f"{name} {lname} eta={eta}: {t_reg:.2f} s/reg, " + ", ".join(
                    f"{r['prediction']} tr {r['trace_ratio']:.3f}" for r in rows[-3:]), flush=True)
        info[name]["s_case"] = time.perf_counter() - t_case
        save(out, rows, reps, info)
        del r32, r64
        torch.cuda.empty_cache()

    df = save(out, rows, reps, info)
    summary = summarize(df, args)
    finish_run(out, summary)
    print(json.dumps(summary, indent=2))


def save(out, rows: list, reps: list, info: dict) -> pd.DataFrame:
    """Write results so far (after every case)."""
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "per_level.csv", index=False)
    pd.DataFrame(reps).to_csv(Path(out) / "replicates.csv", index=False)
    (Path(out) / "cases.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    return df


def summarize(df: pd.DataFrame, args) -> dict:
    out: dict = {"levels": {}}
    for (lname, eta, kind), g in df.groupby(["loss", "eta", "prediction"]):
        cols = [c for c in g.columns if c.startswith("mstre_ratio_") and c[len("mstre_ratio_"):].isdigit()]
        ratios = pd.concat([g[c] for c in cols]).dropna()
        se_model = pd.concat([g[f"mstre_ratio_se_model_{c[len('mstre_ratio_'):]}"] for c in cols]).dropna()
        z = (ratios - 1) / se_model
        out["levels"][f"{lname}_eta{eta:g}_{kind}"] = {
            "trace_ratio": g.trace_ratio.round(4).tolist(),
            "mstre_ratio_min": float(ratios.min()), "mstre_ratio_median": float(ratios.median()), "mstre_ratio_max": float(ratios.max()),
            "n_bodies": int(ratios.size),
            "mstre_ratio_se_model_median": float(se_model.median()),
            "mstre_ratio_z_min": float(z.min()), "mstre_ratio_z_max": float(z.max()),
        }
    main_eta = args.etas[0]
    key = f"gmncc_eta{main_eta:g}_noise_aware"
    crb_key = f"ncc_eta{args.ncc_etas[0]:g}_crb"
    lv = out["levels"]

    def within(k):
        if k not in lv:
            return None  # not run
        tr = lv[k]["trace_ratio"]
        return min(tr) >= 0.8 and max(tr) <= 1.2 and lv[k]["mstre_ratio_min"] >= 0.8 and lv[k]["mstre_ratio_max"] <= 1.2

    out["pass"] = {"c_gmncc_noise_aware": within(key), "c_ncc_crb": within(crb_key)}
    out["criterion"] = "trace ratio tr(S_pred^-1 S_emp)/p and every body's mean-squared-TRE ratio within [0.8, 1.2]"
    return out


if __name__ == "__main__":
    main()
