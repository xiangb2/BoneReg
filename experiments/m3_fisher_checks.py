"""M3 gate, checks (a), (b), (d), (e): Jacobians, loss Hessian, runtime, single-view depth (brief Section 7).

(a) Jacobians. a1: batched central FD at the brief's steps (1e-3 rad, 0.1 mm), float64 torch backend,
    vs reverse-mode jacrev on a small detector (relative Frobenius difference < 5%); also the
    production FD (Triton float32) and FD at tiny steps. a2: gradient-volume vs FD (Triton float32),
    cosine similarity per Jacobian column; columns whose norm is < 5% of the strongest column of the
    same body and view are near-null (depth in a frontal view, spin of a round piece) and reported
    separately.
(b) Hessian of the loss at the noise-free optimum: closed-form Gauss-Newton J^T (d2L/dx2) J (J by FD,
    float64) vs a finite-difference Hessian (central differences of the autograd gradient) of
    sum_v (1 - similarity), for 1 - NCC (global) and 1 - gmNCC. Compared with rotations scaled by
    50 mm (relative Frobenius < 5%) and by generalized eigenvalues; also closed form vs autograd.
(d) runtime per candidate view (batch of 16 views) of every piece needed to score a view.
(e) one frontal view: per body, the information on its translation (Schur complement over all other
    parameters, tracked camera, profiled Gaussian model): weakest direction vs the ray from the
    source through the body centroid, eigenvalue ratio; then with a second view 30 deg away.
Cases: PENGWIN (anchor = sacrum + least-injured hip) with the synthetic C-arm, and DeepFluoro
Protocol A (femurs moving) at real ground-truth cameras.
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
    gmncc_hessian,
    loss_hessian,
    loss_hessian_autograd,
    profiled_information,
    schur_complement,
    score_matrix_autograd,
)
from x1nbv.fisher.jacobian import (
    current_pivots,
    derivative_volumes,
    jacobian_autograd,
    jacobian_fd,
    jacobian_gradvol,
)
from x1nbv.geometry import Intrinsics
from x1nbv.io import deepfluoro_xvr as dfx
from x1nbv.reg.losses import GMNCC, NCC
from x1nbv.reg.register import multibody_image
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.cases import bone_centroid, deepfluoro_case, pengwin_case
from x1nbv.scene.fragments import decompose, explicit_body_plan, pengwin_body_plan

DEV = torch.device("cuda")
PENGWIN_INTR = Intrinsics(sdd=1020.0, delx=0.194, dely=0.194, x0=0.0, y0=0.0, height=1436, width=1436)
ROT_SCALE = 50.0  # mm: rotations compared as omega * 50 mm


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def sync_time(fn, reps: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def scaled(H: torch.Tensor) -> torch.Tensor:
    p = H.shape[-1]
    d = torch.tensor([1.0 / ROT_SCALE] * 3 + [1.0] * 3, dtype=H.dtype, device=H.device).repeat(p // 6)
    return H * d[:, None] * d[None, :]


def gen_eig_range(A: torch.Tensor, B: torch.Tensor, rcond: float = 1e-9) -> tuple[float, float]:
    """Range of the generalized eigenvalues of (A, B) on the range of B (B symmetric PSD; a body
    outside every view has a zero block). Matrices compared with rotations scaled by 50 mm."""
    A, B = scaled(A), scaled(B)
    lam, V = torch.linalg.eigh(0.5 * (B + B.T))
    keep = lam > rcond * lam.max()
    W = V[:, keep] / lam[keep].sqrt()
    M = W.T @ A @ W
    ev = torch.linalg.eigvalsh(0.5 * (M + M.T))
    return float(ev.min()), float(ev.max())


def fd_hessian(r, rt, targets, loss, h_rot: float, h_trans: float) -> torch.Tensor:
    """Central differences of the autograd gradient of sum_v (1 - sim) at xi = 0 (p x p)."""
    K = r.n_bodies
    with torch.no_grad():
        bg = r.render_background(rt)

    def grad(xi):
        xi = xi.clone().requires_grad_(True)
        L = (1.0 - loss(multibody_image(r, rt, xi, None, bg), targets)).sum()
        return torch.autograd.grad(L, xi)[0].flatten()

    p = 6 * K
    H = torch.zeros(p, p, dtype=torch.float64, device=DEV)
    for j in range(p):
        e = torch.zeros(p, dtype=torch.float64, device=DEV)
        e[j] = h_rot if j % 6 < 3 else h_trans
        H[:, j] = (grad(e.reshape(K, 6)) - grad(-e.reshape(K, 6))) / (2 * e[j])
    return 0.5 * (H + H.T)


def check_case(name, dec, rt_all, intr, args, rows, info):
    """rt_all: (V, 4, 4); view 0 frontal, view 1 about 30 deg away (for a, b, e); all views for d."""
    K = dec.n_moving
    info[name] = {"n_moving": K, "bodies": [f.name for f in dec.fragments], "volumes_cm3": [round(f.volume_mm3 / 1e3, 2) for f in dec.fragments]}
    rt2 = rt_all[:2].to(DEV)

    def add(check, **kw):
        rows.append({"case": name, "check": check, **kw})

    # ---------------- (a1) FD vs jacrev on a small detector ----------------
    r64 = MultiBodyRenderer(dec, intr.resized(args.jacrev_res), device=DEV, dtype=torch.float64, backend="torch", supersample=args.supersample)
    Ja = jacobian_autograd(r64, rt2, chunk_size=args.jacrev_chunk)
    variants = {
        "fd_f64_brief": jacobian_fd(r64, rt2, h_rot=args.h_rot, h_trans=args.h_trans),
        "fd_f64_tiny": jacobian_fd(r64, rt2, h_rot=1e-6, h_trans=1e-5),
    }
    r32s = MultiBodyRenderer(dec, intr.resized(args.jacrev_res), device=DEV, backend="triton", supersample=args.supersample)
    variants["fd_triton_f32_brief"] = jacobian_fd(r32s, rt2, h_rot=args.h_rot, h_trans=args.h_trans).double()
    for vname, Jv in variants.items():
        per_body = [rel(Jv[:, k], Ja[:, k]) for k in range(K)]
        add("a1_fd_vs_jacrev", variant=vname, res=args.jacrev_res, rel=rel(Jv, Ja), max_body_rel=max(per_body))
    del r64, r32s, Ja, variants
    torch.cuda.empty_cache()

    # ---------------- (a2) gradient volumes vs FD ----------------
    dvols = derivative_volumes(dec, DEV)
    for res in args.res:
        r32 = MultiBodyRenderer(dec, intr.resized(res), device=DEV, backend="triton", supersample=args.supersample)
        Jf = jacobian_fd(r32, rt2, h_rot=args.h_rot, h_trans=args.h_trans).double()
        Jg = jacobian_gradvol(r32, dvols, rt2).double()
        cos = torch.nn.functional.cosine_similarity(Jg.flatten(3), Jf.flatten(3), dim=-1)  # (V, K, 6)
        norms = Jf.flatten(3).norm(dim=-1)
        # column strength in common units: rotation columns per rad -> per 50 mm of lever arm
        unit = torch.tensor([1.0 / ROT_SCALE] * 3 + [1.0] * 3, dtype=norms.dtype, device=norms.device)
        relnorm = norms * unit / (norms * unit).amax(-1, keepdim=True).clamp_min(1e-30)
        ratio = Jg.flatten(3).norm(dim=-1) / norms.clamp_min(1e-30)
        for v in range(cos.shape[0]):
            for k in range(K):
                for j in range(6):
                    add("a2_gradvol_vs_fd", res=res, view=v, body=k, col=j, cos=float(cos[v, k, j]),
                        rel_norm=float(relnorm[v, k, j]), norm_ratio=float(ratio[v, k, j]))
        del r32, Jf, Jg
    del dvols
    torch.cuda.empty_cache()

    # ---------------- (b) Hessian at the optimum ----------------
    r64 = MultiBodyRenderer(dec, intr.resized(args.hess_res), device=DEV, dtype=torch.float64, backend="torch", supersample=args.supersample)
    with torch.no_grad():
        x = r64(rt2)
    J = flat(jacobian_fd(r64, rt2, h_rot=args.h_rot, h_trans=args.h_trans))
    for lname, loss in (("ncc", NCC(standardize=True)), ("gmncc", GMNCC(standardize=True))):
        Hc = loss_hessian(J, x[:, 0], loss).sum(0)
        Ha = loss_hessian_autograd(J, x[:, 0], loss).sum(0)
        for hr, ht in args.hess_steps:
            Hf = fd_hessian(r64, rt2, x, loss, hr, ht)
            lo, hi = gen_eig_range(Hf, Hc)
            add("b_hessian", loss=lname, res=args.hess_res, h_rot=hr, h_trans=ht,
                rel_closed_vs_fd=rel(scaled(Hc), scaled(Hf)), rel_closed_vs_autograd=rel(scaled(Hc), scaled(Ha)),
                gen_eig_min=lo, gen_eig_max=hi)
    del r64
    torch.cuda.empty_cache()

    # ---------------- (d) runtime per candidate view ----------------
    gm = GMNCC(standardize=True)
    dvols = derivative_volumes(dec, DEV)
    nv = rt_all.shape[0]
    for res in args.res:
        r32 = MultiBodyRenderer(dec, intr.resized(res), device=DEV, backend="triton", supersample=args.supersample)
        rtv = rt_all.to(DEV)
        t_render = sync_time(lambda: r32(rtv))
        t_fd = sync_time(lambda: jacobian_fd(r32, rtv, h_rot=args.h_rot, h_trans=args.h_trans))
        t_gv = sync_time(lambda: jacobian_gradvol(r32, dvols, rtv))
        with torch.no_grad():
            xv = r32(rtv)[:, 0]
        Jv = flat(jacobian_fd(r32, rtv, h_rot=args.h_rot, h_trans=args.h_trans))
        t_h = sync_time(lambda: gmncc_hessian(Jv, xv, gm))
        t_prof = sync_time(lambda: profiled_information(Jv, xv))
        t_score = sync_time(lambda: score_matrix_autograd(Jv[:2], xv[:2], gm), reps=1) / 2
        add("d_runtime", res=res, n_views=nv, K=K, ms_render=1e3 * t_render / nv, ms_jac_fd=1e3 * t_fd / nv,
            ms_jac_gradvol=1e3 * t_gv / nv, ms_gmncc_hessian=1e3 * t_h / nv, ms_profiled=1e3 * t_prof / nv,
            ms_score_autograd=1e3 * t_score)
        del r32, Jv
    t0 = time.perf_counter()
    derivative_volumes(dec, DEV)
    torch.cuda.synchronize()
    info[name]["s_derivative_volumes"] = time.perf_counter() - t0
    del dvols
    torch.cuda.empty_cache()

    # ---------------- (e) single frontal view: depth ----------------
    r32 = MultiBodyRenderer(dec, intr.resized(args.depth_res), device=DEV, backend="triton", supersample=args.supersample)
    with torch.no_grad():
        x = r32(rt2)[:, 0]
    J = flat(jacobian_fd(r32, rt2, h_rot=args.h_rot, h_trans=args.h_trans))
    Fp = profiled_information(J, x)  # (2, p, p), sigma = 1
    Fg = gmncc_hessian(J, x, gm)
    c_now = current_pivots(r32, None)
    src = rt2[0, :3, 3]
    beam = rt2[0, :3, 2]
    # in-plane translation signal per body and view, relative to the strongest body of that view
    sig = J.reshape(2, K, 6, -1).norm(dim=-1)[:, :, 3:].amax(-1)  # (2, K)
    vis = sig / sig.amax(-1, keepdim=True)
    for model, Fm in (("profiled", Fp), ("gmncc", Fg)):
        # tiny ridge (1e-9 of each diagonal entry): keeps the Schur complements defined when a body
        # is outside the frontal view; far below the depth eigenvalues (~1e-3 of the in-plane ones)
        d = torch.diagonal(Fm, dim1=-2, dim2=-1)
        Fm = Fm + torch.diag_embed(1e-9 * d + 1e-14 * d.amax(-1, keepdim=True))
        for k in range(K):
            keep = list(range(6 * k + 3, 6 * k + 6))
            lam1, vec1 = torch.linalg.eigh(schur_complement(Fm[0], keep))
            lam2 = torch.linalg.eigvalsh(schur_complement(Fm.sum(0), keep))
            ray = (c_now[k] - src) / (c_now[k] - src).norm()
            add("e_depth", model=model, body=k, res=args.depth_res,
                ratio_1view=float(lam1[0] / lam1[-1]), ratio_2views=float(lam2[0] / lam2[-1]),
                angle_ray_deg=float(np.rad2deg(np.arccos(min(1.0, abs(float(vec1[:, 0] @ ray)))))),
                angle_beam_deg=float(np.rad2deg(np.arccos(min(1.0, abs(float(vec1[:, 0] @ beam)))))),
                lam_min_gain=float(lam2[0] / lam1[0]), visibility=float(vis[0, k]), visibility_2=float(vis[1, k]))
    del r32
    torch.cuda.empty_cache()


def deepfluoro_views(sid: int, dec, args, rng):
    """Frontal view (beam closest to the world anterior axis), a second view about 30 deg away that
    shows every femur, and random others for timing. Returns (rt (V, 4, 4), intrinsics, info)."""
    subj = dfx.load_subject(sid)
    good = [v for v in subj.view_ids if v not in dfx.QUESTIONABLE.get(sid, set())]
    metas = {v: torch.load(subj.root / "xrays" / f"{v:03d}.pt", weights_only=True) for v in good}
    rts = {v: dfx.xvr_pose_to_rt_inv(m["pose"], subj.center) for v, m in metas.items()}
    # frontal view: beam closest to the world anterior axis; second view: closest to 30 deg from it
    beams = {v: rt[:3, 2] / rt[:3, 2].norm() for v, rt in rts.items()}
    v0 = max(good, key=lambda v: abs(float(beams[v][1])))
    ang = {v: float(np.rad2deg(np.arccos(min(1.0, abs(float(beams[v] @ beams[v0])))))) for v in good}
    # second view: closest to 30 deg from the frontal one among views that show every femur
    # (each body's projected signal >= 10% of its maximum over the specimen's views)
    r_lo = MultiBodyRenderer(dec, dfx.xvr_intrinsics_to_ours(metas[v0]["intrinsics"]).resized(64), device=DEV, backend="triton")
    with torch.no_grad():
        allrt = torch.stack([rts[v] for v in good]).to(DEV)
        sums = torch.stack([r_lo.render_fragment(k, allrt).sum((1, 2, 3)) for k in range(dec.n_moving)], 1)  # (n, K)
    min_vis = {v: float((sums[i] / sums.amax(0)).min()) for i, v in enumerate(good)}
    del r_lo
    band = [v for v in good if v != v0 and abs(ang[v] - args.second_view_deg) <= 10.0]
    in_band = bool(band)
    if not in_band:  # e.g. subject 03: every view within 10 deg of the frontal one; take the widest
        band = [max((v for v in good if v != v0), key=lambda v: ang[v])]
    cand = [v for v in band if min_vis[v] >= 0.1]
    fallback = not cand
    if fallback:  # no view in the angle band shows every femur: the one that shows the weaker femur best
        cand = [max(band, key=lambda v: min_vis[v])]
    v1 = min(cand, key=lambda v: abs(ang[v] - args.second_view_deg))
    rest = [v for v in good if v not in (v0, v1)]
    pick = [v0, v1] + [rest[i] for i in rng.choice(len(rest), min(len(rest), args.timing_views - 2), replace=False)]
    rt = torch.stack([rts[v] for v in pick])
    intr = dfx.xvr_intrinsics_to_ours(metas[v0]["intrinsics"])
    sel = {"views": [int(v) for v in pick[:2]], "second_view_angle_deg": ang[v1],
           "second_view_min_body_visibility": min_vis[v1], "second_view_fallback": fallback,
           "second_view_in_band": in_band,
           "frontal_beam_anterior_cos": abs(float(beams[v0][1]))}
    return rt, intr, sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m3_fisher_checks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pengwin", type=int, nargs="*", default=[2, 4, 8, 18, 26, 30, 48, 59, 78, 82])
    ap.add_argument("--deepfluoro", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--sid", type=float, default=None, help="default: results/m2_carm_geometry")
    ap.add_argument("--supersample", type=int, default=2, help="rays per pixel side (pixel area average)")
    ap.add_argument("--h-rot", type=float, default=1e-3)
    ap.add_argument("--h-trans", type=float, default=0.1)
    ap.add_argument("--jacrev-res", type=int, default=48)
    ap.add_argument("--jacrev-chunk", type=int, default=16)
    ap.add_argument("--res", type=int, nargs="*", default=[128, 256])
    ap.add_argument("--hess-res", type=int, default=64)
    ap.add_argument("--hess-steps", default="1e-3,0.1;3e-3,0.3")
    ap.add_argument("--depth-res", type=int, default=128)
    ap.add_argument("--second-view-deg", type=float, default=30.0)
    ap.add_argument("--timing-views", type=int, default=16)
    args = ap.parse_args()
    args.hess_steps = [tuple(float(v) for v in s.split(",")) for s in args.hess_steps.split(";")]
    if args.sid is None:
        geo = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))
        args.sid = geo["per_subject_median_of_source_to_pelvis_centroid"]
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    info: dict = {}

    for cid in args.pengwin:
        t = time.perf_counter()
        vol, lab = pengwin_case(cid)
        plan = pengwin_body_plan(lab, vol.voxel_volume, anchor="sacrum+hip")
        dec = decompose(vol, lab, plan)
        iso = bone_centroid(vol, lab)
        # view 0 AP, view 1 LAO 30, then random candidates from the 5-degree grid for timing
        grid = [(o, a) for o in range(-45, 50, 5) for a in range(-45, 50, 5)]
        extra = [grid[i] for i in rng.choice(len(grid), args.timing_views - 2, replace=False)]
        angles = [(0.0, 0.0), (args.second_view_deg, 0.0)] + [(float(o), float(a)) for o, a in extra]
        rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, iso, args.sid) for o, a in angles]))
        del vol, lab
        check_case(f"pengwin{cid:03d}", dec, rt, PENGWIN_INTR, args, rows, info)
        save(out, rows, info)
        print(f"pengwin {cid:03d}: {time.perf_counter() - t:.1f} s", flush=True)

    plan_a = explicit_body_plan({"femur_L": [5], "femur_R": [6]}, static_labels=list(dfx.PELVIS_LABELS))
    for sid in args.deepfluoro:
        t = time.perf_counter()
        vol, lab = deepfluoro_case(sid)
        dec = decompose(vol, lab, plan_a)
        del vol, lab
        rt, intr, sel = deepfluoro_views(sid, dec, args, rng)
        name = f"deepfluoro{sid:02d}"
        check_case(name, dec, rt, intr, args, rows, info)
        info[name].update(sel)
        save(out, rows, info)
        print(f"deepfluoro {sid:02d}: {time.perf_counter() - t:.1f} s", flush=True)

    df = save(out, rows, info)
    summary = summarize(df, args, info)
    finish_run(out, summary)
    print(json.dumps(summary, indent=2))


def save(out, rows: list, info: dict) -> pd.DataFrame:
    """Write the per-check table and case info so far (after every case)."""
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "per_check.csv", index=False)
    (Path(out) / "cases.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    return df


def q(s: pd.Series) -> dict:
    if s.size == 0:
        return {"n": 0}
    return {"n": int(s.size), "min": float(s.min()), "median": float(s.median()), "p90": float(s.quantile(0.9)), "max": float(s.max())}


def summarize(df: pd.DataFrame, args, info: dict) -> dict:
    out: dict = {}
    a1 = df[df.check == "a1_fd_vs_jacrev"]
    out["a1"] = {v: q(g.rel) for v, g in a1.groupby("variant")}
    out["a1_max_body"] = {v: q(g.max_body_rel) for v, g in a1.groupby("variant")}
    a2 = df[df.check == "a2_gradvol_vs_fd"]
    out["a2"] = {}
    for res, g in a2.groupby("res"):
        strong = g[g.rel_norm >= 0.05]
        out["a2"][int(res)] = {
            "cos_all": q(g.cos),
            "cos_nonnull": q(strong.cos),
            "frac_all_above_0.9": float((g.cos > 0.9).mean()),
            "frac_nonnull_above_0.9": float((strong.cos > 0.9).mean()),
            "norm_ratio_nonnull": q(strong.norm_ratio),
            "n_null_columns": int((g.rel_norm < 0.05).sum()),
        }
    b = df[df.check == "b_hessian"]
    out["b"] = {f"{l}_h{hr:g}_{ht:g}": {"rel_closed_vs_fd": q(g.rel_closed_vs_fd), "rel_closed_vs_autograd": q(g.rel_closed_vs_autograd),
                                       "gen_eig_min": q(g.gen_eig_min), "gen_eig_max": q(g.gen_eig_max)}
                for (l, hr, ht), g in b.groupby(["loss", "h_rot", "h_trans"])}
    d = df[df.check == "d_runtime"]
    out["d"] = {int(res): {c: q(g[c]) for c in g.columns if c.startswith("ms_")} for res, g in d.groupby("res")}
    e = df[(df.check == "e_depth")]
    out["e"] = {}
    for model, g in e.groupby("model"):
        # one-view tests: bodies visible in the frontal view; two-view gain: bodies visible in both
        # views, in cases that have a second view 20-40 deg from the frontal one
        vis1 = g[g.visibility >= 0.1]
        no_band = [c for c, v in info.items() if v.get("second_view_in_band", True) is False]
        vis2 = g[(g.visibility >= 0.1) & (g.visibility_2 >= 0.1) & ~g.case.isin(no_band)]
        out["e"][model] = {"n_bodies": int(len(g)), "n_visible_frontal": int(len(vis1)), "n_visible_both": int(len(vis2)),
                           "cases_without_second_view": no_band,
                           "ratio_1view": q(vis1.ratio_1view), "angle_ray_deg": q(vis1.angle_ray_deg),
                           "angle_beam_deg": q(vis1.angle_beam_deg),
                           "ratio_2views": q(vis2.ratio_2views), "lam_min_gain": q(vis2.lam_min_gain)}
    brief = f"fd_f64_brief"
    a2_main = out["a2"].get(int(args.res[0]), {})
    b_main = out["b"]
    hs = f"h{args.hess_steps[0][0]:g}_{args.hess_steps[0][1]:g}"
    out["pass"] = {
        "a_fd_vs_jacrev": out["a1"].get(brief, {}).get("max", 1.0) < 0.05,
        "a_gradvol_cos_nonnull": a2_main.get("cos_nonnull", {}).get("min", 0.0) > 0.9,
        "b_ncc": b_main.get(f"ncc_{hs}", {}).get("rel_closed_vs_fd", {}).get("max", 1.0) < 0.05,
        "b_gmncc": b_main.get(f"gmncc_{hs}", {}).get("rel_closed_vs_fd", {}).get("max", 1.0) < 0.05,
        "e_depth": all(
            v["ratio_1view"].get("max", 1.0) < 1e-2 and v["angle_ray_deg"].get("max", 90.0) < 10.0 and v["lam_min_gain"].get("min", 0.0) >= 10.0
            for v in out["e"].values()
        ),
    }
    return out


if __name__ == "__main__":
    main()
