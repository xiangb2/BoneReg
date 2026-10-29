"""M6: the sequential planner on synthetic PENGWIN cases (brief M6 gate).

Brief M6 pass: on a toy scene and 5 synthetic cases, minimax-TRE needs no more shots than random and
the fixed protocol; the depth-unobservability sanity behaviour is reproduced. (The toy scene is the
test phantom in tests/test_plan.py::test_toy_scene_depth_sanity_and_second_view.)

Per case (first `--n-cases` of the split, default dev): the M4/M5 scene (same bodies and ground truth),
the light simulator as measurement (x1nbv.plan.measure.LightMeasurement; deterministic per view so
policies are compared on identical images), candidates = the 361-view grid about the scene's isocenter,
first shot AP, budget 6 shots, MAP registration warm-started from the previous estimate (2 starts:
without and with the translation search; the brief's weakest-direction starts added <= 3 points in
M4), calibrated posterior (map_spectral, alpha on the data term; alpha from the M5 light-simulator
calibration), certification = calibrated worst-body 95% bound <= 2 mm and every body within 4.10
prior sigmas. Policies: minimax (ours), fixed protocol, random (10 seeds), max_angle.
Endpoints per trajectory: shots to certification and shots until the true worst-body mTRE <= 2 mm
(censored at budget + 1); false certifications.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.m4_registration import load_hu_mu, moved_volume
from x1nbv.plan.candidates import grid_angles
from x1nbv.plan.loop import LoopConfig, TrajectoryContext, run_trajectory
from x1nbv.plan.measure import LightMeasurement
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = torch.device("cuda")
POLICY_IDS = {"minimax": 0, "fixed": 1, "random": 2, "max_angle": 3, "aopt": 4, "dopt": 5, "eopt": 6, "eig_full": 7, "eig_diag": 8, "gradient": 9}  # stable rng streams


def endpoint(rows: list[dict], key: str, budget: int) -> int:
    for r in rows:
        if r[key]:
            return int(r["shot"])
    return budget + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m6_planner")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n-cases", type=int, default=5)
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--policies", nargs="*", default=["minimax", "fixed", "random", "max_angle"])
    ap.add_argument("--random-seeds", type=int, default=10)
    ap.add_argument("--budget", type=int, default=6)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    ap.add_argument("--maha-threshold", type=float, default=4.10)
    ap.add_argument("--alpha-from", default="results/m5_analysis/summary.json")
    ap.add_argument("--alpha-condition", default="light_noisy")
    ap.add_argument("--n-starts", type=int, default=2)
    ap.add_argument("--sigma-rot-deg", type=float, default=5.0)
    ap.add_argument("--sigma-trans-mm", type=float, default=10.0)
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--sid", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.85)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    if args.sid is None:
        args.sid = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))["per_subject_median_of_source_to_pelvis_centroid"]
    alpha = json.loads(Path(args.alpha_from).read_text(encoding="utf-8"))[args.alpha_condition]["map_spectral"]["alpha_all"]
    split = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))
    candidates = args.cases if args.cases else split[args.split][: args.n_cases]
    reg_cfg = RegConfig(n_starts=args.n_starts)
    light = LightSimConfig(n0=1e4, spr=0.5, scatter_sigma_mm=50.0, detector_blur_px=0.5, electronic_sigma=2.0, noise=True,
                           gain=(0.5, 2.0), offset=(-1.0, 1.0), gamma=(0.9, 1.1))  # as M4/M5 light_noisy
    cfg = LoopConfig(budget=args.budget, threshold_mm=args.threshold_mm, maha_threshold=args.maha_threshold, alpha=alpha,
                     candidates=grid_angles())
    out = start_run(args.out, vars(args) | {"alpha": alpha, "reg_config": reg_cfg.to_dict(), "light": light.to_dict(),
                                            "cases": candidates}, seed=args.seed)
    loss = GMNCC(standardize=True)
    rows, traj = [], []
    for cid in candidates:
        name = f"pengwin{cid:03d}"
        rng_scene = np.random.default_rng([args.seed, cid])  # same draws as M4/M5
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, args.sid, rng_scene, n_targets=args.n_targets, target_seed=args.seed,
                                    volume_labels=(mu, lab))
        del hu, mu, lab
        K = scene.n_bodies
        moved = moved_volume(scene.dec, scene.T_gt, 0.0)
        meas = LightMeasurement(moved, PENGWIN_INTR, scene.isocenter, args.sid, light, list(reg_cfg.scales), seed=args.seed * 1000 + cid, device=DEV)
        del moved
        r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, backend="triton", supersample=2)
        r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
        prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(args.sigma_rot_deg), args.sigma_trans_mm)
        ctx = TrajectoryContext(r32, r64, PENGWIN_INTR, scene.isocenter, args.sid, I, torch.from_numpy(scene.T_gt).to(DEV),
                                [torch.from_numpy(t).to(DEV) for t in scene.targets], prior, loss, reg_cfg, meas)
        print(f"{name}: K={K} {scene.names}", flush=True)
        for pol in args.policies:
            seeds = range(args.random_seeds) if pol == "random" else [0]
            for s in seeds:
                t0 = time.perf_counter()
                rr = run_trajectory(ctx, cfg, pol, np.random.default_rng([args.seed, cid, s, POLICY_IDS[pol]]))
                for r in rr:
                    rows.append({"case": name, "policy": pol, "seed": s, "K": K,
                                 **{k: (json.dumps(v) if isinstance(v, (list, tuple)) else v) for k, v in r.items()}})
                t = {"case": name, "policy": pol, "seed": s, "K": K, "seconds": time.perf_counter() - t0,
                     "shots_to_certified": endpoint(rr, "certified", args.budget),
                     "shots_to_true_below": endpoint([{**r, "ok": r["true_max"] <= args.threshold_mm} for r in rr], "ok", args.budget),
                     "n_false_certified": sum(r["certified"] and r["true_max"] > args.threshold_mm for r in rr),
                     "second_view": rr[0].get("next_view"), "views": rr[-1]["views"]}
                traj.append(t)
                print(f"  {pol} seed {s}: certified at {t['shots_to_certified']}, true<{args.threshold_mm} at {t['shots_to_true_below']}, "
                      f"views {t['views'][:3]}... ({t['seconds']:.0f} s)", flush=True)
                pd.DataFrame(rows).to_csv(out / "per_shot.csv", index=False)
                pd.DataFrame(traj).to_csv(out / "trajectories.csv", index=False)
        del r32, r64, meas, ctx
        torch.cuda.empty_cache()
    finish_run(out, summarize(pd.DataFrame(rows), pd.DataFrame(traj), args))


def summarize(shots: pd.DataFrame, traj: pd.DataFrame, args) -> dict:
    out: dict = {"n_cases": int(traj.case.nunique()), "n_trajectories": len(traj)}
    per_case = traj.groupby(["case", "policy"]).agg(cert=("shots_to_certified", "mean"), true=("shots_to_true_below", "mean")).reset_index()
    out["mean_shots"] = {p: {"to_certified": float(g.cert.mean()), "to_true_below": float(g.true.mean())} for p, g in per_case.groupby("policy")}
    out["per_case"] = per_case.round(3).to_dict("records")
    out["false_certifications"] = {p: int(g.n_false_certified.sum()) for p, g in traj.groupby("policy")}
    m = out["mean_shots"].get("minimax")
    if m:
        out["gate_no_more_shots_than"] = {p: {"certified": m["to_certified"] <= v["to_certified"] + 1e-9,
                                              "true_below": m["to_true_below"] <= v["to_true_below"] + 1e-9}
                                          for p, v in out["mean_shots"].items() if p in ("random", "fixed")}
    s1 = shots[(shots.shot == 1) & (shots.policy == "minimax")]
    if len(s1):
        ang = np.concatenate([json.loads(a) for a in s1.weak_dir_angle_to_first_ray_deg])
        s2 = shots[(shots.shot == 2) & (shots.policy == "minimax")]
        drop = (s1.set_index("case").pred_rms_max / s2.set_index("case").pred_rms_max).to_dict()
        from x1nbv.plan.candidates import view_angle_deg

        sep = [view_angle_deg(tuple(json.loads(v)), (0.0, 0.0)) for v in s1.next_view]
        out["depth_sanity"] = {"weak_dir_angle_to_ray_deg_max": float(ang.max()), "weak_dir_angle_to_ray_deg_median": float(np.median(ang)),
                               "pred_worst_rms_drop_shot1_to_2": drop, "second_view_angle_from_AP_deg": sep,
                               "pass": bool(ang.max() <= 10.0 and min(sep) >= 20.0 and min(drop.values()) >= 5.0)}
    return out


if __name__ == "__main__":
    main()
