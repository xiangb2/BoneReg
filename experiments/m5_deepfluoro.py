"""M5 on real images: predicted vs true error on DeepFluoro, Protocol B ("virtual fragments").

DeepFluoro has no fractures. Protocol B (brief 8.3) registers the left and right hemipelvis
(labels 1, 2) as separate rigid bodies against the sacrum and vertebrae (labels 3, 4, 7: the static
anchor) on the real X-rays, with the ground-truth pelvis camera of each view (tracked C-arm). The
true relative displacement is zero, so any estimate away from the identity is registration error
on real images (real physics, soft tissue, noise; our DRR model does not match them exactly).
The femurs move between shots (their per-view poses differ by a median 2-16 deg; see DECISIONS),
so they are not registered: each femur is rendered at its per-view ground-truth pose
(HDF5 cam-to-femur, x1nbv.io.deepfluoro_h5.body_displacement) as part of the known background
(x1nbv.render.multibody.FixedExtrasRenderer).
Views: the most frontal non-questionable view v0 plus partner views 15-45 deg from it; view sets
{v0, a} and {v0, a, b} (angle(a, b) >= 10 deg), sampled with a fixed seed per subject.
Start: each hemipelvis perturbed by a draw from the prior (5 deg / 10 mm per axis) about the truth;
the prior mean is the start (the truth is then a draw from the prior around it). Registration and
predictions exactly as experiments/m5_calibration.py (MAP polish; predictors at the estimate).
Errors: mTRE over 300 surface points of each hemipelvis, and TRE of the hemipelvis landmarks
(ASIS, GSN, IOF, MOF, IPS, SPS of that side; the femoral heads are on the femurs, excluded).
With --alpha-from (the synthetic M5 analysis summary), coverage of the calibrated bounds is reported.

--free-sacrum (diagnostic for ground-truth camera error): the sacrum + vertebrae become a third free
body (no static anchor; femurs still fixed per view). An error in a ground-truth camera moves all
three bodies together, so it cancels to first order in the pose of each hemipelvis RELATIVE to the
sacrum, whose truth is still the identity. Reported: absolute errors of all three bodies, and the
relative errors of the hemipelves with relative predicted bounds (`tre_bounds(relative_to=...)`).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.m5_calibration import PREDICTORS, predict_all
from x1nbv.fisher.jacobian import body_poses
from x1nbv.fisher.tre import pose_tre
from x1nbv.io import deepfluoro_h5 as dfh
from x1nbv.io import deepfluoro_xvr as dfx
from x1nbv.plan.loop import start_diagnostics
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig, register
from x1nbv.render.measure_sim import area_downsample
from x1nbv.render.multibody import FixedExtrasRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.cases import deepfluoro_case
from x1nbv.scene.fragments import decompose, explicit_body_plan
from x1nbv.scene.targets import surface_points

DEV = torch.device("cuda")
BODIES = {"hemipelvis_L": [1], "hemipelvis_R": [2], "femur_L": [5], "femur_R": [6]}  # first 2 free, femurs fixed
ANCHOR = [3, 4, 7]
BODIES_FREE_SACRUM = {"sacrum_vertebrae": [3, 4, 7], "hemipelvis_L": [1], "hemipelvis_R": [2], "femur_L": [5], "femur_R": [6]}
LM_L = ["ASIS-l", "GSN-l", "IOF-l", "MOF-l", "IPS-l", "SPS-l"]
LM_R = ["ASIS-r", "GSN-r", "IOF-r", "MOF-r", "IPS-r", "SPS-r"]


def angle_deg(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def view_sets(sid: int, rts: dict, args, rng: np.random.Generator) -> tuple[list[list[int]], dict]:
    beams = {v: rt[:3, 2] / rt[:3, 2].norm() for v, rt in rts.items()}
    v0 = max(rts, key=lambda v: abs(float(beams[v][1])))  # beam closest to the world A-P axis
    ang = {v: angle_deg(beams[v], beams[v0]) for v in rts}
    partners = [v for v in rts if v != v0 and args.min_sep <= ang[v] <= args.max_sep]
    info = {"v0": v0, "n_partners": len(partners), "partner_angles": {int(v): round(ang[v], 1) for v in partners}}
    if not partners:  # every view close to v0 (e.g. subject 03): take the widest ones
        partners = sorted((v for v in rts if v != v0), key=lambda v: -ang[v])[: max(2, args.n_pairs)]
        info["fallback_widest"] = {int(v): round(ang[v], 1) for v in partners}
    pairs = [[v0, int(a)] for a in rng.permutation(partners)[: args.n_pairs]]
    cand = [(a, b) for i, a in enumerate(partners) for b in partners[i + 1 :] if angle_deg(beams[a], beams[b]) >= 10.0]
    triples = [[v0, int(cand[i][0]), int(cand[i][1])] for i in rng.permutation(len(cand))[: args.n_triples]]
    return pairs + triples, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m5_deepfluoro")
    ap.add_argument("--subjects", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--n-pairs", type=int, default=6)
    ap.add_argument("--n-triples", type=int, default=4)
    ap.add_argument("--min-sep", type=float, default=15.0)
    ap.add_argument("--max-sep", type=float, default=45.0)
    ap.add_argument("--sigma-rot-deg", type=float, default=5.0)
    ap.add_argument("--sigma-trans-mm", type=float, default=10.0)
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--n-mc", type=int, default=4000)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--max-sets", type=int, default=None, help="cap per subject (smoke tests)")
    ap.add_argument("--free-sacrum", action="store_true", help="register the sacrum too; report errors relative to it")
    ap.add_argument("--alpha-from", default=None, help="results/m5_analysis/summary.json: report calibrated coverage")
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--search-starts", default="alternate", choices=["alternate", "all", "none"])
    ap.add_argument("--select", choices=["data", "map", "map_polished"], default="data")
    ap.add_argument("--coarse-prior", action="store_true", help="MAP in every registration stage")
    ap.add_argument("--body-hop", action="store_true", help="per-body global MAP search after the starts")
    ap.add_argument("--temper", type=float, default=1.0, help="estimator temperature factor (calibrated Gibbs posterior)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.85,
                    help="cap the caching allocator: on WSL2 a full GPU spills into system RAM and slows 10x")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    reg_cfg = RegConfig(n_starts=args.n_starts, search_starts=args.search_starts, select=args.select, coarse_prior=args.coarse_prior,
                        body_hop=args.body_hop, temper=args.temper)
    out = start_run(args.out, vars(args) | {"reg_config": reg_cfg.to_dict()}, seed=args.seed)
    loss = GMNCC(standardize=True)
    sizes = list(reg_cfg.scales)
    h5 = dfh.open_h5()
    rows, regs, info_all = [], [], {}
    for sid in args.subjects:
        subj = dfx.load_subject(sid)
        M = dfh.lps_to_world(h5, subj)
        vol, lab = deepfluoro_case(sid)
        bodies, anchor = (BODIES_FREE_SACRUM, []) if args.free_sacrum else (BODIES, ANCHOR)
        n_free = len(bodies) - 2  # the two femurs are always fixed
        hemi = [n_free - 2, n_free - 1]  # indices of the hemipelves among the free bodies
        rel = [None] * n_free
        if args.free_sacrum:
            rel[hemi[0]] = rel[hemi[1]] = 0
        dec = decompose(vol, lab, explicit_body_plan(bodies, static_labels=anchor))
        good = [v for v in subj.view_ids if v not in dfx.QUESTIONABLE.get(sid, set())]
        metas = {v: torch.load(subj.root / "xrays" / f"{v:03d}.pt", weights_only=True) for v in good}
        rts = {v: dfx.xvr_pose_to_rt_inv(m["pose"], subj.center) for v, m in metas.items()}
        intr = dfx.xvr_intrinsics_to_ours(metas[good[0]]["intrinsics"])
        if any(dfx.xvr_intrinsics_to_ours(m["intrinsics"]) != intr for m in metas.values()):
            raise ValueError(f"subject {sid}: intrinsics differ between views")
        sets, sinfo = view_sets(sid, rts, args, np.random.default_rng([args.seed, sid]))
        if args.max_sets:
            sets = sets[: args.max_sets]
        info_all[f"subject{sid:02d}"] = {**sinfo, "sets": sets, "volumes_cm3": [round(f.volume_mm3 / 1e3, 1) for f in dec.fragments[:n_free]]}
        print(f"subject{sid:02d}: v0 {sinfo['v0']}, {len(sets)} view sets, partners {sinfo['n_partners']}", flush=True)
        r32 = FixedExtrasRenderer(dec, intr.resized(sizes[-1]), n_free=n_free, device=DEV, backend="triton", supersample=args.supersample)
        r64 = FixedExtrasRenderer(dec, intr.resized(sizes[-1]), n_free=n_free, device=DEV, dtype=torch.float64, backend="torch",
                                  supersample=args.supersample)
        q_ref = [torch.from_numpy(surface_points(f.mask, args.n_targets, seed=args.seed)).to(DEV) for f in dec.fragments[:n_free]]
        lms = {hemi[0]: subj.fiducials[[dfx.FIDUCIAL_NAMES.index(n) for n in LM_L]].to(DEV),
               hemi[1]: subj.fiducials[[dfx.FIDUCIAL_NAMES.index(n) for n in LM_R]].to(DEV)}
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(n_free, 1, 1)
        images: dict[int, torch.Tensor] = {}
        for i_set, vs in enumerate(sets):
            for v in vs:
                if v not in images:
                    images[v] = subj.view(v, mode="xvr", load_masks=False).image[0, 0].to(DEV, torch.float64)
            rt = torch.stack([rts[v] for v in vs]).to(DEV)
            pyr = {s: torch.stack([area_downsample(images[v], s) for v in vs])[:, None] for s in sizes}
            fem = torch.stack([torch.stack([dfh.body_displacement(dfh.load_h5_view(h5, sid, v), M, side) for v in vs])
                               for side in ("left", "right")]).to(DEV)  # (2, V, 4, 4)
            r32.fixed_poses, r64.fixed_poses = fem, fem
            rng = np.random.default_rng([args.seed, sid, i_set])
            z = rng.standard_normal((n_free, 6)) * np.array([math.radians(args.sigma_rot_deg)] * 3 + [args.sigma_trans_mm] * 3)
            with torch.no_grad():
                T0 = body_poses(r32, torch.from_numpy(z).to(DEV), I)
            prior = PosePrior(T0.clone(), r32.pivots.clone(), math.radians(args.sigma_rot_deg), args.sigma_trans_mm)
            r32.set_intrinsics(intr.resized(sizes[-1]))
            t0 = time.perf_counter()
            T_hat, info = register(r32, intr, rt, pyr, T0, loss, reg_cfg, q_ref, r_polish=r64, prior=prior)
            sdiag = start_diagnostics(info, prior, q_ref, T_hat)  # wrong-basin diagnostics (M7)
            t_reg = time.perf_counter() - t0
            gen = torch.Generator().manual_seed(int(rng.integers(2**31)))
            bounds, noise = predict_all(r32, r64, rt, pyr[sizes[-1]], T_hat, loss, prior, info["polish"]["tau"], q_ref, args.n_mc, gen,
                                        relative_to=rel if args.free_sacrum else None)
            torch.cuda.empty_cache()
            true = [float(pose_tre(T_hat[k], I[k], q_ref[k]).mean()) for k in range(n_free)]
            init = [float(pose_tre(T0[k], I[k], q_ref[k]).mean()) for k in range(n_free)]
            if args.free_sacrum:  # pose of each body relative to the sacrum (truth: identity)
                Trel = torch.linalg.inv(T_hat[0])[None] @ T_hat
                true_rel = [float(pose_tre(Trel[k], I[k], q_ref[k]).mean()) for k in range(n_free)]
            else:
                Trel, true_rel = T_hat, true
            lm = {k: pose_tre(Trel[k], I[k], lms[k]) for k in hemi}
            src = (lambda p: bounds[p + "@rel"]) if args.free_sacrum else (lambda p: bounds[p])
            regs.append({"subject": sid, "set": i_set, "views": json.dumps(vs), "n_views": len(vs),
                         "true_case_max_mtre": max(true_rel[k] for k in hemi),
                         **{f"{p}_case_bound": max(src(p)["bound"][k] for k in hemi) for p in PREDICTORS},
                         "tau": info["polish"]["tau"], "rel_var": json.dumps(noise["rel_var"]), "kappa": json.dumps(noise["kappa"]),
                         "tau_est": info["polish"].get("tau_est", info["polish"]["tau"]), "temper": info["polish"].get("temper", 1.0),
                         "best_start": info["best_start"], "maha": json.dumps(prior.mahalanobis(T_hat).tolist()),
                         **{k: json.dumps(v) for k, v in sdiag.items() if k != "best_start"},
                         "reg_seconds": t_reg})
            for k in range(n_free):
                row = {"subject": sid, "case": f"subject{sid:02d}", "set": i_set, "views": json.dumps(vs), "n_views": len(vs),
                       "body": k, "body_name": dec.fragments[k].name, "volume_cm3": dec.fragments[k].volume_mm3 / 1e3,
                       "init_mtre": init[k], "true_abs_mtre": true[k],
                       **{f"{p}_abs_bound": bounds[p]["bound"][k] for p in PREDICTORS},
                       **{f"{p}_rms": bounds[p]["rms_tre"][k] for p in PREDICTORS}}
                if k in hemi:  # evaluated: hemipelvis error (relative to the sacrum with --free-sacrum)
                    row.update({"true_mtre": true_rel[k], "landmark_tre_max": float(lm[k].max()),
                                "landmark_tre_mean": float(lm[k].mean()), **{f"{p}_bound": src(p)["bound"][k] for p in PREDICTORS}})
                rows.append(row)
            print(f"  set {i_set} views {vs}: init {[round(x, 1) for x in init]} -> abs {[round(x, 3) for x in true]} rel {[round(true_rel[k], 3) for k in hemi]} mm, "
                  f"map_spectral bound {[round(b, 3) for b in bounds['map_spectral']['bound']]} ({t_reg:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(out / "per_body.csv", index=False)
            pd.DataFrame(regs).to_csv(out / "per_registration.csv", index=False)
        (out / "subjects.json").write_text(json.dumps(info_all, indent=2, default=float), encoding="utf-8")
        del r32, r64, images, vol, lab, dec
        torch.cuda.empty_cache()
    df, rg = pd.DataFrame(rows), pd.DataFrame(regs)
    df_all = df
    df = df[df.true_mtre.notna()] if len(df) else df  # evaluated rows: the hemipelves
    summary: dict = {"n_registrations": len(rg), "n_body_rows": len(df)}
    if len(df):
        summary["true_mtre"] = {"median": float(df.true_mtre.median()), "p90": float(df.true_mtre.quantile(0.9)), "max": float(df.true_mtre.max())}
        summary["landmark_tre_max"] = {"median": float(df.landmark_tre_max.median()), "max": float(df.landmark_tre_max.max())}
        summary["raw_coverage_alpha1"] = {p: float((df.true_mtre <= df[f"{p}_bound"]).mean()) for p in PREDICTORS}
        summary["alpha_real_data"] = {p: float(np.quantile(df.true_mtre / df[f"{p}_bound"], 0.95)) ** 2 for p in PREDICTORS}
        if args.alpha_from:
            syn = json.loads(Path(args.alpha_from).read_text(encoding="utf-8"))
            cal = {}
            for cond in ("deepdrr", "light_noisy"):
                if cond not in syn:
                    continue
                cal[cond] = {}
                for p in PREDICTORS:
                    a = syn[cond][p]["alpha_all"]
                    cal[cond][p] = {"alpha_synthetic": a, "body_coverage": float((df.true_mtre <= np.sqrt(a) * df[f"{p}_bound"]).mean()),
                                    "case_coverage": float((rg.true_case_max_mtre <= np.sqrt(a) * rg[f"{p}_case_bound"]).mean()),
                                    "median_bound_mm": float((np.sqrt(a) * df[f"{p}_bound"]).median())}
            summary["coverage_with_synthetic_alpha"] = cal
            summary["synthetic_chosen_predictor"] = syn.get("chosen_predictor")
    df_all.to_csv(out / "per_body.csv", index=False)
    rg.to_csv(out / "per_registration.csv", index=False)
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
