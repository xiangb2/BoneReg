"""M2 gate: multi-body renderer on real CTs (brief Section 7, M2).

(a) identity: background + bodies vs the full single-volume render (relative L2 < 1e-3).
(b) motion: bodies moved by random displacements (4.3 prior) vs a CT physically resampled with the
    bodies moved (trilinear, on the CT grid padded by --pad-mm), rendered as one volume
    (NRMSE = RMSE / range < 1%). One extra draw per case uses whole-voxel translations only
    (resampling exact), isolating the renderer's own error; and one body is compared against
    references resampled on the CT grid and on a 2x finer grid (b_refine1/2) to show the remaining
    prior-draw residual is the reference's trilinear blur.
(c) pose gradient of the loss 1 - gmNCC (summed over 2 views) vs central finite differences,
    with the Triton backend (float32) and the torch backend (float64).
Cases: a seeded sample of PENGWIN CTs (anchor = sacrum + least-injured hip) and DeepFluoro
specimens with Protocol A bodies (femurs moving, pelvis static) at real GT cameras.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from x1nbv.geometry import Intrinsics
from x1nbv.io import deepfluoro_xvr as dfx
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.pose import fragment_poses
from x1nbv.render.multibody import MultiBodyRenderer, render_volume
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.cases import bone_centroid, deepfluoro_case, pengwin_case
from x1nbv.scene.fracture_sim import sample_displacements
from x1nbv.scene.fragments import decompose, explicit_body_plan, pengwin_body_plan, resample_moved, sample_moved
from x1nbv.scene.volume import Volume

DEV = torch.device("cuda")
PENGWIN_INTR = Intrinsics(sdd=1020.0, delx=0.194, dely=0.194, x0=0.0, y0=0.0, height=1436, width=1436)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).mean().sqrt() / (b.max() - b.min()))


def timed(fn, reps: int = 10) -> float:
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def refined_moved(frag: Volume, T: np.ndarray, grid_affine: np.ndarray, s: int, max_voxels: int = 150_000_000):
    """Moved crop resampled on the CT-aligned grid refined s times (coarse nodes kept); None if too big."""
    inv = np.linalg.inv(grid_affine)
    corners = frag.corners() @ T[:3, :3].T + T[:3, 3]
    idx = corners @ inv[:3, :3].T + inv[:3, 3]
    lo = np.floor(idx.min(0)).astype(int) - 1
    hi = np.ceil(idx.max(0)).astype(int) + 2
    shape = (hi - lo) * s
    if np.prod(shape) > max_voxels:
        return None
    A = grid_affine.copy()
    A[:3, :3] = grid_affine[:3, :3] / s
    A[:3, 3] = grid_affine[:3, :3] @ lo + grid_affine[:3, 3]
    return Volume(sample_moved(frag, T, A, np.zeros(3, dtype=int), shape, order=1), A)


def grad_check(r: MultiBodyRenderer, rt: torch.Tensor, T_true: torch.Tensor, xi0: torch.Tensor, h: tuple[float, float]):
    """Autograd vs central FD of sum_views (1 - gmNCC) w.r.t. xi (K, 6) at xi0, poses relative to T_true."""
    sim = GMNCC()
    dt = torch.float64
    with torch.no_grad():
        target = r(rt, T_true)

    def poses(xi):
        # perturbation about each body's current centroid: T = P(c') E P(c')^-1 T_true, c' = T_true c
        c_now = (T_true[:, :3, :3] @ r.pivots[..., None])[..., 0] + T_true[:, :3, 3]
        return fragment_poses(xi, c_now, T_true)

    xi = xi0.clone().to(DEV, dt).requires_grad_(True)
    loss = (1.0 - sim(r(rt, poses(xi)), target)).sum()
    loss.backward()
    g_ad = xi.grad.detach().cpu()

    with torch.no_grad():
        P0 = poses(xi0.to(DEV, dt))
        total, _, frags = r(rt, P0, parts=True)
        fd = torch.zeros_like(xi0, dtype=dt)
        for k in range(r.n_bodies):
            for j in range(6):
                step = h[0] if j < 3 else h[1]
                vals = []
                for s in (1.0, -1.0):
                    e = xi0.clone().to(DEV, dt)
                    e[k, j] += s * step
                    new_k = r.render_fragment(k, rt, poses(e)[k])
                    img = total - frags[:, k : k + 1] + new_k
                    vals.append(float((1.0 - sim(img, target)).sum()))
                fd[k, j] = (vals[0] - vals[1]) / (2 * step)
    err = float((g_ad - fd).norm() / fd.norm())
    cos = float(torch.nn.functional.cosine_similarity(g_ad.flatten(), fd.flatten(), dim=0))
    per_body_cos = [
        float(torch.nn.functional.cosine_similarity(g_ad[k], fd[k], dim=0)) for k in range(r.n_bodies)
    ]
    return {"rel_err": err, "cos": cos, "min_body_cos": min(per_body_cos), "loss": float(loss)}


def check_case(name, vol, labels, plan, rt, intr, rng, args, do_grad: bool, rows: list, info: dict):
    t0 = time.perf_counter()
    dec = decompose(vol, labels, plan)
    t_dec = time.perf_counter() - t0
    step = args.step_factor * float(vol.spacing.min())
    intr_r = intr.resized(args.res)
    r = MultiBodyRenderer(dec, intr_r, device=DEV, step_mm=step)
    info[name] = {
        "n_moving": dec.n_moving,
        "bodies": [f.name for f in dec.fragments],
        "body_volumes_cm3": [round(f.volume_mm3 / 1000, 2) for f in dec.fragments],
        "ring_voxels": [f.n_ring_voxels for f in dec.fragments],
        "touches_edge": [f.touches_edge for f in dec.fragments],
        "soft": dec.stats["soft"],
        "plan_info": {k: v for k, v in plan.info.items()},
        "decompose_s": t_dec,
        "n_samples_bg": r.n_bg,
        "n_samples_frag": r.n_frag,
        "spacing": vol.spacing.tolist(),
        "shape": list(vol.shape),
    }
    rt = rt.to(DEV)

    def add(check, view, **kw):
        rows.append({"case": name, "check": check, "view": view, **kw})

    # (a) identity, at the working resolution and full resolution (view 0), and with a 4x finer step
    with torch.no_grad():
        full_subj = vol.to_subject(DEV)

        def render_full(intr_x, cams, step_x):
            return render_volume(vol, intr_x, cams, step_mm=step_x, device=DEV, subject=full_subj)

        full = render_full(intr_r, rt, step)
        mb0 = r(rt)
        for v in range(rt.shape[0]):
            add("a_identity", v, rel_l2=rel(mb0[v], full[v]), res=args.res, step_mm=step)
        fine = render_full(intr_r, rt[:1], step / 4)
        r_fine = MultiBodyRenderer(dec, intr_r, device=DEV, step_mm=step / 4)
        add("a_identity_fine_step", 0, rel_l2=rel(r_fine(rt[:1]), fine), res=args.res, step_mm=step / 4)
        del r_fine
        full_hr = render_full(intr, rt[:1], step)
        r.set_intrinsics(intr)
        add("a_identity_fullres", 0, rel_l2=rel(r(rt[:1]), full_hr), res=intr.height, step_mm=step)
        r.set_intrinsics(intr_r)
        info[name]["t_render_mb_ms"] = 1000 * timed(lambda: r(rt[:1]))
        info[name]["t_render_full_ms"] = 1000 * timed(lambda: render_full(intr_r, rt[:1], step))
        del full_hr, full_subj

        # (b) motion vs physically moved CT
        excess = [f.excess for f in dec.fragments]
        draws = []
        for d in range(args.draws):
            draws.append(("prior", sample_displacements(rng, dec.n_moving, tuple(args.rot_deg), tuple(args.trans_mm))))
        xi_int = sample_displacements(rng, dec.n_moving, (0.0, 0.0), tuple(args.trans_mm))
        Ainv = np.linalg.inv(vol.affine[:3, :3])
        xi_int[:, 3:] = (vol.affine[:3, :3] @ np.rint(Ainv @ xi_int[:, 3:].T)).T  # whole-voxel shifts
        draws.append(("whole_voxel", xi_int))
        T_first = None
        for d, (kind, xi) in enumerate(draws):
            T = fragment_poses(torch.from_numpy(xi), torch.from_numpy(dec.pivots()))
            if T_first is None:
                T_first = T
            moved = resample_moved(dec.background, excess, list(T.numpy()), order=1, pad_mm=args.pad_mm)
            ref = render_volume(moved, intr_r, rt, step_mm=step, device=DEV)
            mb = r(rt, T.to(DEV))
            for v in range(rt.shape[0]):
                add(
                    f"b_motion_{kind}",
                    v,
                    draw=d,
                    nrmse=nrmse(mb[v], ref[v]),
                    rel_l2=rel(mb[v], ref[v]),
                    rel_motion=float((mb[v] - ref[v]).norm() / (ref[v] - full[v]).norm()),
                    max_rot_deg=float(np.rad2deg(np.linalg.norm(xi[:, :3], axis=1)).max()),
                    max_trans_mm=float(np.linalg.norm(xi[:, 3:], axis=1).max()),
                )
            del moved

        # (b') where the prior-draw residual comes from: one body alone vs its moved copy resampled on
        # the CT grid (refine 1) and on a 2x finer CT-aligned grid (refine 2). Renderer error would not
        # shrink with the reference grid; trilinear resampling blur of the reference shrinks ~4x.
        # body: the one best seen in every view (some small bodies project outside the detector)
        vis = [float(r.render_fragment(j, rt).abs().sum((1, 2, 3)).min()) for j in range(dec.n_moving)]
        k = int(np.argmax(vis))
        T0 = fragment_poses(torch.from_numpy(draws[0][1]), torch.from_numpy(dec.pivots()))[k]
        mb_k = r.render_fragment(k, rt, T0.to(DEV))
        mb_k0 = r.render_fragment(k, rt)
        for s in (1, 2):
            fv = refined_moved(dec.fragments[k].excess, T0.numpy(), vol.affine, s)
            if fv is None:
                break
            ref_k = render_volume(fv, intr_r, rt, step_mm=step / s, device=DEV)
            for v in range(rt.shape[0]):
                add(
                    f"b_refine{s}",
                    v,
                    body=dec.fragments[k].name,
                    rel_l2=rel(mb_k[v], ref_k[v]),
                    rel_motion=float((mb_k[v] - ref_k[v]).norm() / (ref_k[v] - mb_k0[v]).norm()),
                )
            del fv
    torch.cuda.empty_cache()

    # (c) gradient check
    if do_grad and dec.n_moving > 0:
        g = np.random.default_rng(args.seed + 1)
        xi0 = np.concatenate(
            [np.deg2rad(args.grad_rot_sigma_deg) * g.normal(size=(dec.n_moving, 3)), args.grad_trans_sigma_mm * g.normal(size=(dec.n_moving, 3))],
            1,
        )
        xi0 = torch.from_numpy(xi0)
        T_true = T_first.to(DEV)
        rt2 = rt[: args.grad_views]
        r32 = MultiBodyRenderer(dec, intr.resized(args.grad_res), device=DEV, step_mm=step, backend="triton")
        res32 = grad_check(r32, rt2, T_true, xi0, (args.fd_rot, args.fd_trans))
        add("c_grad_triton_f32", -1, res=args.grad_res, **res32)
        del r32
        torch.cuda.empty_cache()
        r64 = MultiBodyRenderer(dec, intr.resized(args.grad_res64), device=DEV, step_mm=step, dtype=torch.float64, backend="torch")
        res64 = grad_check(r64, rt2, T_true, xi0, (args.fd64, args.fd64))
        add("c_grad_torch_f64", -1, res=args.grad_res64, **res64)
        del r64
        torch.cuda.empty_cache()
    del r
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m2_multibody")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pengwin", type=int, default=10)
    ap.add_argument("--deepfluoro", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--step-factor", type=float, default=1.0)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--pad-mm", type=float, default=40.0, help="pad the reference grid so moved bones are not cut")
    ap.add_argument("--rot-deg", type=float, nargs=2, default=[0.0, 10.0])
    ap.add_argument("--trans-mm", type=float, nargs=2, default=[0.0, 15.0])
    ap.add_argument("--views", default="0,0;30,0;-30,0;0,30;0,-30", help="orbital,angular deg (PENGWIN)")
    ap.add_argument("--sid", type=float, default=None, help="default: results/m2_carm_geometry")
    ap.add_argument("--grad-cases", type=int, default=3)
    ap.add_argument("--grad-views", type=int, default=2)
    ap.add_argument("--grad-res", type=int, default=128)
    ap.add_argument("--grad-res64", type=int, default=64)
    ap.add_argument("--grad-rot-sigma-deg", type=float, default=1.0)
    ap.add_argument("--grad-trans-sigma-mm", type=float, default=2.0)
    ap.add_argument("--fd-rot", type=float, default=1e-3)
    ap.add_argument("--fd-trans", type=float, default=0.1)
    ap.add_argument("--fd64", type=float, default=1e-5)
    args = ap.parse_args()
    if args.sid is None:
        geo = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))
        args.sid = geo["per_subject_median_of_source_to_pelvis_centroid"]
    rng_cases = np.random.default_rng(args.seed)
    cases = sorted(int(c) for c in rng_cases.choice(np.arange(1, 101), args.n_pengwin, replace=False))
    config = {**vars(args), "pengwin_cases": cases}
    out = start_run(args.out, config, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    info: dict = {}
    angles = [tuple(float(x) for x in a.split(",")) for a in args.views.split(";")]

    for i, cid in enumerate(cases):
        t = time.perf_counter()
        vol, lab = pengwin_case(cid)
        plan = pengwin_body_plan(lab, vol.voxel_volume, anchor="sacrum+hip")
        iso = bone_centroid(vol, lab)
        rt = torch.from_numpy(np.stack([carm_rt_inv(o, a, iso, args.sid) for o, a in angles]))
        check_case(f"pengwin{cid:03d}", vol, lab, plan, rt, PENGWIN_INTR, rng, args, i < args.grad_cases, rows, info)
        print(f"pengwin {cid:03d}: {time.perf_counter() - t:.1f} s, {info[f'pengwin{cid:03d}']['n_moving']} bodies", flush=True)
        del vol, lab

    plan_a = explicit_body_plan({"femur_L": [5], "femur_R": [6]}, static_labels=list(dfx.PELVIS_LABELS))
    for sid in args.deepfluoro:
        t = time.perf_counter()
        vol, lab = deepfluoro_case(sid)
        subj = dfx.load_subject(sid)
        good = [v for v in subj.view_ids if v not in dfx.QUESTIONABLE.get(sid, set())]
        pick = [good[j] for j in np.linspace(0, len(good) - 1, len(angles)).round().astype(int)]
        metas = [torch.load(subj.root / "xrays" / f"{v:03d}.pt", weights_only=True) for v in pick]
        rt = torch.stack([dfx.xvr_pose_to_rt_inv(m["pose"], subj.center) for m in metas])
        intr = dfx.xvr_intrinsics_to_ours(metas[0]["intrinsics"])
        check_case(f"deepfluoro{sid:02d}", vol, lab, plan_a, rt, intr, rng, args, False, rows, info)
        info[f"deepfluoro{sid:02d}"]["views"] = pick
        print(f"deepfluoro {sid:02d}: {time.perf_counter() - t:.1f} s", flush=True)
        del vol, lab

    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "per_check.csv", index=False)
    (Path(out) / "cases.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")

    def stat(check, col):
        if col not in df.columns or not (df.check == check).any():
            return {"n": 0, "median": None, "max": None, "min": None}
        s = df.loc[df.check == check, col]
        return {"n": int(s.size), "median": float(s.median()), "max": float(s.max()), "min": float(s.min())}

    def below(entry, thr):
        return entry["n"] > 0 and entry["max"] < thr

    summary = {
        "a_identity_rel_l2": stat("a_identity", "rel_l2"),
        "a_identity_fine_step_rel_l2": stat("a_identity_fine_step", "rel_l2"),
        "a_identity_fullres_rel_l2": stat("a_identity_fullres", "rel_l2"),
        "b_prior_nrmse": stat("b_motion_prior", "nrmse"),
        "b_prior_rel_motion": stat("b_motion_prior", "rel_motion"),
        "b_whole_voxel_nrmse": stat("b_motion_whole_voxel", "nrmse"),
        "b_whole_voxel_rel_motion": stat("b_motion_whole_voxel", "rel_motion"),
        "b_refine1_rel_motion": stat("b_refine1", "rel_motion"),
        "b_refine2_rel_motion": stat("b_refine2", "rel_motion"),
        "c_triton_rel_err": stat("c_grad_triton_f32", "rel_err"),
        "c_triton_min_body_cos": stat("c_grad_triton_f32", "min_body_cos"),
        "c_torch64_rel_err": stat("c_grad_torch_f64", "rel_err"),
        "c_torch64_min_body_cos": stat("c_grad_torch_f64", "min_body_cos"),
        "n_moving_bodies": {k: v["n_moving"] for k, v in info.items()},
        "t_render_mb_ms_median": float(np.median([v["t_render_mb_ms"] for v in info.values()])),
        "t_render_full_ms_median": float(np.median([v["t_render_full_ms"] for v in info.values()])),
    }
    summary["pass"] = {
        "a": below(summary["a_identity_rel_l2"], 1e-3),
        "b": below(summary["b_prior_nrmse"], 1e-2),
        "c": below(summary["c_torch64_rel_err"], 1e-3) and below(summary["c_triton_rel_err"], 5e-2),
    }
    finish_run(out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
