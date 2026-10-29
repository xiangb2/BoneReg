"""M7 on real images: sequential view planning over the real views of each DeepFluoro specimen.

Protocol B (as experiments/m5_deepfluoro.py): the left and right hemipelvis are the moving bodies
("virtual fragments"), sacrum + vertebrae are the static anchor, each femur is rendered at its per-view
ground-truth pose as part of the known background (they move between shots). The truth is zero
displacement; the start (= prior mean) is a draw from the prior (5 deg / 10 mm per axis) about the
truth, --n-draws draws per specimen (each a "case"). Cameras: the ground-truth camera of each real view
(tracked C-arm). Candidates = the specimen's non-questionable real views; first shot = the most frontal
view; each policy picks the next real view; registration, posterior and certification as the synthetic
study (x1nbv.plan.loop) with the real images as measurements.

Calibration: leave-one-specimen-out alpha from the M5 Protocol B results (map_spectral, body level):
alpha_s = (0.95-quantile of true/bound over the other five specimens)^2, so no specimen's own errors
enter its certification. Resumable per case like experiments/m7_study.py. Specimen 03 is excluded by
default: its views span at most 10 deg (max pairwise beam angle; the others 45-62 deg), so there is no
view choice to plan (`cache/pilot/df_views.py`).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.m5_deepfluoro import ANCHOR, BODIES
from experiments.m7_study import POLICY_IDS, endpoint, jsonable, resume_or_start
from x1nbv.fisher.jacobian import body_poses
from x1nbv.io import deepfluoro_h5 as dfh
from x1nbv.io import deepfluoro_xvr as dfx
from x1nbv.plan.loop import LoopConfig, PathCache, TrajectoryContext, run_trajectory
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig
from x1nbv.render.measure_sim import area_downsample
from x1nbv.render.multibody import FixedExtrasRenderer
from x1nbv.runlog import finish_run
from x1nbv.scene.cases import deepfluoro_case
from x1nbv.scene.fragments import decompose, explicit_body_plan
from x1nbv.scene.targets import surface_points

DEV = torch.device("cuda")
POLICIES = ["minimax", "aopt", "dopt", "max_angle", "gradient", "random", "polypose"]
POLYPOSE_PAIRS = {1: [10, 9], 2: [29, 31], 3: [17, 22], 4: [0, 33], 5: [2, 47], 6: [9, 7]}  # brief 5.8 (8): PolyPose's two-view pairs


class RealMeasurement:
    """Real DeepFluoro images (xvr preprocessing, rows flipped to a proper camera), area-downsampled."""

    def __init__(self, subj, sizes: list[int]) -> None:
        self.subj, self.sizes = subj, sizes
        self.cache: dict[int, dict[int, torch.Tensor]] = {}

    def pyramid(self, view) -> dict[int, torch.Tensor]:
        v = int(view)
        if v not in self.cache:
            img = self.subj.view(v, mode="xvr", load_masks=False).image[0, 0].to(DEV, torch.float64)
            self.cache[v] = {s: area_downsample(img, s)[None, None].cpu() for s in self.sizes}
            del img
        return self.cache[v]


class ViewTable:
    """Real views of a specimen: cameras, beams, and the fixed femur poses of each view."""

    def __init__(self, rts: dict[int, torch.Tensor], femurs: dict[int, torch.Tensor]) -> None:
        self.ids = sorted(rts)
        self.rt = torch.stack([rts[v] for v in self.ids]).to(DEV, torch.float64)  # (N, 4, 4)
        self.fem = torch.stack([femurs[v] for v in self.ids], 1).to(DEV, torch.float64)  # (2, N, 4, 4)
        b = self.rt[:, :3, 2]
        self.beam = b / b.norm(dim=1, keepdim=True)
        self.index = {v: i for i, v in enumerate(self.ids)}

    def cameras(self, views: list) -> torch.Tensor:
        return self.rt[[self.index[int(v)] for v in views]]

    def angle(self, v, w) -> float:
        c = float(self.beam[self.index[int(v)]] @ self.beam[self.index[int(w)]])
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

    def lookup(self, rt_inv: torch.Tensor) -> torch.Tensor:
        """Fixed femur poses (2, V, 4, 4) of the views whose cameras are rt_inv (exact match required)."""
        d = (rt_inv.to(self.rt)[:, None] - self.rt[None]).flatten(2).abs().amax(-1)  # (V, N)
        dmin, j = d.min(1)
        if float(dmin.max()) > 1e-6:
            raise ValueError("camera not in the specimen's view table")
        return self.fem[:, j]


def loso_alpha(per_body: pd.DataFrame, subject: int, predictor: str = "map_spectral") -> float:
    d = per_body[per_body.true_mtre.notna() & (per_body.subject != subject)]
    return float(np.quantile(d.true_mtre / d[f"{predictor}_bound"], 0.95)) ** 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m7_deepfluoro_planning")
    ap.add_argument("--subjects", type=int, nargs="*", default=[1, 2, 4, 5, 6],
                    help="subject 03 excluded: all its views lie within 10 deg of each other (no choice to plan)")
    ap.add_argument("--n-draws", type=int, default=4)
    ap.add_argument("--policies", nargs="*", default=POLICIES)
    ap.add_argument("--random-seeds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    ap.add_argument("--maha-threshold", type=float, default=4.10)
    ap.add_argument("--alpha-source", default="results/m5_deepfluoro/per_body.csv")
    ap.add_argument("--n-starts", type=int, default=2)
    ap.add_argument("--select", choices=["data", "map", "map_polished"], default="data", help="registration start selection")
    ap.add_argument("--coarse-prior", action="store_true", help="MAP in every registration stage")
    ap.add_argument("--body-hop", action="store_true", help="per-body global MAP search after the starts")
    ap.add_argument("--temper", type=float, default=1.0, help="estimator temperature factor (calibrated Gibbs posterior)")
    ap.add_argument("--sigma-rot-deg", type=float, default=5.0)
    ap.add_argument("--sigma-trans-mm", type=float, default=10.0)
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--n-mc", type=int, default=2000)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.85)
    ap.add_argument("--flag-unregistered", action="store_true",
                    help="flagged bodies (implausible / ambiguous) keep only the prior in the planner state (default: they only block certification)")
    ap.add_argument("--search-starts", default="alternate", choices=["alternate", "all", "none"])
    ap.add_argument("--restart-from-prior", action="store_true", help="also start each registration from the prior mean")
    ap.add_argument("--ambiguity-nats", type=float, default=float(np.log(20.0)))
    ap.add_argument("--calib-summary", default=None, help="m7_calibration_analysis summary: its chosen ambiguity threshold overrides --ambiguity-nats")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.calib_summary:
        args.ambiguity_nats = float(json.loads(Path(args.calib_summary).read_text(encoding="utf-8"))["chosen"]["ambiguity_nats"])
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    reg_cfg = RegConfig(n_starts=args.n_starts, search_starts=args.search_starts, select=args.select, coarse_prior=args.coarse_prior, body_hop=args.body_hop, temper=args.temper)
    sizes = list(reg_cfg.scales)
    m5 = pd.read_csv(args.alpha_source)
    alphas = {s: loso_alpha(m5, s) for s in args.subjects}
    out = resume_or_start(Path(args.out), vars(args) | {"reg_config": reg_cfg.to_dict(), "loso_alpha": alphas}, args.seed, args.resume)
    case_dir = out / "cases"
    case_dir.mkdir(exist_ok=True)
    loss = GMNCC(standardize=True)
    h5 = dfh.open_h5()
    for sid in args.subjects:
        todo = [d for d in range(args.n_draws) if not (case_dir / f"subject{sid:02d}_d{d}_traj.csv").exists()]
        if not todo:
            print(f"subject{sid:02d}: done, skipped", flush=True)
            continue
        subj = dfx.load_subject(sid)
        M = dfh.lps_to_world(h5, subj)
        vol, lab = deepfluoro_case(sid)
        dec = decompose(vol, lab, explicit_body_plan(BODIES, static_labels=ANCHOR))
        del vol, lab
        n_free = 2
        good = [v for v in subj.view_ids if v not in dfx.QUESTIONABLE.get(sid, set())]
        metas = {v: torch.load(subj.root / "xrays" / f"{v:03d}.pt", weights_only=True) for v in good}
        rts = {v: dfx.xvr_pose_to_rt_inv(m["pose"], subj.center) for v, m in metas.items()}
        intr = dfx.xvr_intrinsics_to_ours(metas[good[0]]["intrinsics"])
        if any(dfx.xvr_intrinsics_to_ours(m["intrinsics"]) != intr for m in metas.values()):
            raise ValueError(f"subject {sid}: intrinsics differ between views")
        fem = {v: torch.stack([dfh.body_displacement(dfh.load_h5_view(h5, sid, v), M, side) for side in ("left", "right")]) for v in good}
        table = ViewTable(rts, fem)
        beams = {v: table.beam[table.index[v]] for v in good}
        v0 = max(good, key=lambda v: abs(float(beams[v][1])))  # beam closest to the world A-P axis (as M5)
        r32 = FixedExtrasRenderer(dec, intr.resized(sizes[-1]), n_free=n_free, device=DEV, backend="triton", supersample=args.supersample)
        r64 = FixedExtrasRenderer(dec, intr.resized(sizes[-1]), n_free=n_free, device=DEV, dtype=torch.float64, backend="torch",
                                  supersample=args.supersample)
        r32.fixed_lookup = r64.fixed_lookup = table.lookup
        q_ref = [torch.from_numpy(surface_points(f.mask, args.n_targets, seed=args.seed)).to(DEV) for f in dec.fragments[:n_free]]
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(n_free, 1, 1)
        meas = RealMeasurement(subj, sizes)
        cfg = LoopConfig(budget=args.budget, threshold_mm=args.threshold_mm, maha_threshold=args.maha_threshold, alpha=alphas[sid],
                         n_mc=args.n_mc, flag_unregistered=args.flag_unregistered, ambiguity_nats=args.ambiguity_nats, restart_from_prior=args.restart_from_prior, first_view=v0, candidates=list(table.ids), mc_seed=args.seed)
        print(f"subject{sid:02d}: {len(good)} views, v0 {v0}, LOSO alpha {alphas[sid]:.3f}", flush=True)
        for d in todo:
            name = f"subject{sid:02d}_d{d}"
            t_case = time.perf_counter()
            rng = np.random.default_rng([args.seed, sid, d, 7])
            z = rng.standard_normal((n_free, 6)) * np.array([math.radians(args.sigma_rot_deg)] * 3 + [args.sigma_trans_mm] * 3)
            with torch.no_grad():
                T0 = body_poses(r32, torch.from_numpy(z).to(DEV), I)
            prior = PosePrior(T0.clone(), r32.pivots.clone(), math.radians(args.sigma_rot_deg), args.sigma_trans_mm)
            ctx = TrajectoryContext(r32, r64, intr, None, None, T0, I, q_ref, prior, loss, reg_cfg, meas,
                                    view_rt=table.cameras, view_angle=table.angle)
            cache = PathCache()
            rows, traj = [], []
            for pol in args.policies:
                for s in (range(args.random_seeds) if pol == "random" else [0]):
                    t0 = time.perf_counter()
                    if pol == "polypose":  # the published pair, from the same start and prior (a 2-view reference)
                        pair = [v for v in POLYPOSE_PAIRS[sid] if v in table.index]
                        if len(pair) < 2:
                            continue
                        ctx.sequence = pair
                        rr = run_trajectory(ctx, dataclasses.replace(cfg, first_view=pair[0], budget=2), "sequence",
                                            np.random.default_rng(0), cache=cache)
                        ctx.sequence = None
                    else:
                        rr = run_trajectory(ctx, cfg, pol, np.random.default_rng([args.seed, sid, d, s, POLICY_IDS[pol]]), cache=cache)
                    for r in rr:
                        rows.append({"case": name, "subject": sid, "draw": d, "policy": pol, "seed": s, "K": n_free,
                                     **{k: jsonable(v) for k, v in r.items()}})
                    t = {"case": name, "subject": sid, "draw": d, "policy": pol, "seed": s, "K": n_free, "seconds": time.perf_counter() - t0,
                         "shots_to_certified": endpoint(rr, "certified", args.budget),
                         "shots_to_true_below": endpoint([{**r, "ok": r["true_max"] <= args.threshold_mm} for r in rr], "ok", args.budget),
                         "n_false_certified": sum(r["certified"] and r["true_max"] > args.threshold_mm for r in rr),
                         "final_true_max": rr[-1]["true_max"], "final_certified": rr[-1]["certified"], "views": json.dumps(rr[-1]["views"])}
                    traj.append(t)
                    print(f"  {name} {pol} seed {s}: cert at {t['shots_to_certified']}, true max per shot "
                          f"{[round(r['true_max'], 2) for r in rr]}, bound {[round(r['case_bound'], 2) for r in rr]} ({t['seconds']:.0f} s)", flush=True)
            info = {"v0": v0, "n_views": len(good), "alpha": alphas[sid], "z": z.tolist(), "cache_hits": cache.hits,
                    "cache_misses": cache.misses, "seconds": time.perf_counter() - t_case}
            (case_dir / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            pd.DataFrame(rows).to_csv(case_dir / f"{name}_shots.csv", index=False)
            pd.DataFrame(traj).to_csv(case_dir / f"{name}_traj.csv.tmp", index=False)
            os.replace(case_dir / f"{name}_traj.csv.tmp", case_dir / f"{name}_traj.csv")
            print(f"{name}: {cache.misses} registrations, {cache.hits} reused, {info['seconds'] / 60:.1f} min", flush=True)
            del ctx, cache
            torch.cuda.empty_cache()
        del r32, r64, meas, dec, table
        torch.cuda.empty_cache()
    shots = pd.concat([pd.read_csv(p) for p in sorted(case_dir.glob("*_shots.csv"))], ignore_index=True)
    traj = pd.concat([pd.read_csv(p) for p in sorted(case_dir.glob("*_traj.csv"))], ignore_index=True)
    shots.to_csv(out / "per_shot.csv", index=False)
    traj.to_csv(out / "trajectories.csv", index=False)
    B = args.budget
    per_case = traj.groupby(["case", "policy"]).agg(cert=("shots_to_certified", "mean"), true=("shots_to_true_below", "mean"),
                                                    false=("n_false_certified", "sum")).reset_index()
    summary = {"n_cases": int(traj.case.nunique()), "loso_alpha": alphas,
               "per_policy": {p: {"mean_shots_to_certified": float(g.cert.mean()), "mean_shots_to_true_below": float(g.true.mean()),
                                  "certified_within_budget": float((g.cert <= B).mean()), "false_certified_shots": int(g["false"].sum())}
                              for p, g in per_case.groupby("policy")}}
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
