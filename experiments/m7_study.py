"""M7: sequential view planning under realistic per-view uncertainty (PENGWIN synthetic cases).

Per case (split, default test): the M4/M5 scene (same bodies and ground truth draws), the measurement
= light simulator (x1nbv.plan.measure.LightMeasurement) plus, for --noise-amplitude A > 0, realistic
structured noise (x1nbv.render.realistic_noise; real DeepFluoro residual correlation, variance
A * c(0) * var(y)); deterministic per view, so every policy sees the same image of a view. Candidates =
the 361-view grid about the isocenter; first shot AP; budget --budget shots; MAP registration warm-started
from the previous estimate; calibrated posterior (map_spectral; alpha from a calibration summary);
certification = calibrated worst-body 95% bound <= threshold and every body within --maha-threshold prior
sigmas. All policies run on the same case with a shared path cache (x1nbv.plan.loop.PathCache).

C-arm settings (--setting): "tracked" (executed pose known; with --exec-sigma-* > 0 the executed pose
differs from the planned one by a per-view repositioning error, known to the registration) or
"untracked" (the registration estimates each view's camera correction under the camera prior
--cam-sigma-*; the execution error, if any, is unknown).

Ablation --oracle-start (tracked only): every shot's registration starts at the ground truth alone
(x1nbv.plan.loop, `LoopConfig.oracle_start`); separates the planners' information gain from
registration failures. Not a deployable method.
Ablation --oracle-basin (tracked only): every shot runs the registration's finest stage alone from the
ground truth (`LoopConfig.oracle_basin`, `local_fine_config`): the truth's basin at every shot, which the
oracle start did not guarantee (its coarse stages left it). Not a deployable method.

Sensitivity --seg-error-mm S (study S5, DECISIONS 2026-11-01): the registration model (renderers, hence every
fit, Jacobian and bound) is built from a segmentation whose moving-body boundaries are displaced by a smooth
random field (x1nbv.scene.seg_error; SD S mm, correlation length --seg-corr-mm), while the measured images are
rendered from the true segmentation: a model error that is the same in every view. Ground truth, targets,
prior and the measurement are unchanged.

Resumable: each finished case writes cases/<case>_shots.csv, cases/<case>_traj.csv and cases/<case>.json;
with --resume, finished cases are skipped. Resuming requires the same commit and configuration (the
run's meta.json records every resume).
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
from x1nbv.plan.loop import LoopConfig, PathCache, TrajectoryContext, run_trajectory
from x1nbv.plan.measure import LightMeasurement, execution_error
from x1nbv.reg.camera import CameraPrior, camera_motion
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.render.realistic_noise import NoisyMeasurement, RealisticNoise
from x1nbv.runlog import finish_run, run_metadata, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.fragments import decompose
from x1nbv.scene.seg_error import perturb_segmentation
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = torch.device("cuda")
POLICY_IDS = {"minimax": 0, "fixed": 1, "random": 2, "max_angle": 3, "aopt": 4, "dopt": 5, "eopt": 6, "eig_full": 7, "eig_diag": 8, "gradient": 9}
DEFAULT_POLICIES = ["minimax", "aopt", "dopt", "eopt", "eig_full", "fixed", "max_angle", "gradient", "random"]
RESUME_IGNORE = ("resume", "n_cases", "cases", "case_list")  # a resume may extend the case list (same protocol)


def endpoint(rows: list[dict], key: str, budget: int) -> int:
    for r in rows:
        if r[key]:
            return int(r["shot"])
    return budget + 1


def resume_or_start(out: Path, config: dict, seed: int, resume: bool) -> Path:
    if resume and (out / "config.yaml").exists():
        old = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))
        a = {k: v for k, v in old.items() if k not in RESUME_IGNORE}
        b = {k: v for k, v in json.loads(json.dumps(config)).items() if k not in RESUME_IGNORE}
        if a != b:
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            raise SystemExit(f"--resume: configuration differs from the existing run in {diff}")
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        now = run_metadata(seed)
        import subprocess

        code = ["x1nbv", "experiments/m7_study.py", "experiments/m7_deepfluoro_planning.py", "experiments/m4_registration.py",
                "experiments/m5_deepfluoro.py"]
        changed = subprocess.run(["git", "diff", "--quiet", meta["commit"], "HEAD", "--", *code], cwd=Path(__file__).resolve().parents[1]).returncode
        if changed != 0 or now["code_dirty"]:
            raise SystemExit(f"--resume: the run's code changed since {meta['commit'][:7]} (or uncommitted code changes)")
        meta.setdefault("resumes", []).append({"timestamp": now["timestamp"], "n_cases": config.get("n_cases"), "cases": config.get("cases")})
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out
    return start_run(out, config, seed=seed)


def jsonable(v):
    return json.dumps(v) if isinstance(v, (list, tuple, dict)) else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m7_main")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-cases", type=int, default=60)
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--policies", nargs="*", default=DEFAULT_POLICIES)
    ap.add_argument("--random-seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=6)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    ap.add_argument("--maha-threshold", type=float, default=4.10)
    ap.add_argument("--noise-amplitude", type=float, default=1.0, help="realistic noise amplitude A (0: light simulator only)")
    ap.add_argument("--residuals", default="results/m7_real_residuals/summary.json")
    ap.add_argument("--alpha", type=float, default=None, help="calibration factor (else read from --alpha-from)")
    ap.add_argument("--alpha-from", default=None, help="m5_analysis summary.json")
    ap.add_argument("--alpha-condition", default="light_real")
    ap.add_argument("--alpha-key", default=None, help="dotted key in --alpha-from (e.g. alpha_accepted_all_cases); overrides --alpha-condition")
    ap.add_argument("--setting", choices=["tracked", "untracked"], default="tracked")
    ap.add_argument("--exec-sigma-rot-deg", type=float, default=0.0, help="per-view repositioning error (per axis)")
    ap.add_argument("--exec-sigma-trans-mm", type=float, default=0.0)
    ap.add_argument("--cam-sigma-rot-deg", type=float, default=1.5, help="untracked: camera prior (per axis)")
    ap.add_argument("--cam-sigma-trans-mm", type=float, default=10.0)
    ap.add_argument("--untracked-rounds", type=int, default=2)
    ap.add_argument("--n-starts", type=int, default=2)
    ap.add_argument("--select", choices=["data", "map", "map_polished"], default="data", help="registration start selection")
    ap.add_argument("--coarse-prior", action="store_true", help="MAP in every registration stage")
    ap.add_argument("--body-hop", action="store_true", help="per-body global MAP search after the starts")
    ap.add_argument("--temper", type=float, default=1.0, help="estimator temperature factor (calibrated Gibbs posterior)")
    ap.add_argument("--sigma-rot-deg", type=float, default=5.0)
    ap.add_argument("--sigma-trans-mm", type=float, default=10.0)
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--n-mc", type=int, default=2000)
    ap.add_argument("--sid", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.85)
    ap.add_argument("--flag-unregistered", action="store_true",
                    help="flagged bodies (implausible / ambiguous) keep only the prior in the planner state (default: they only block certification)")
    ap.add_argument("--search-starts", default="alternate", choices=["alternate", "all", "none"])
    ap.add_argument("--restart-from-prior", action="store_true", help="also start each registration from the prior mean")
    ap.add_argument("--ambiguity-nats", type=float, default=float(np.log(20.0)))
    ap.add_argument("--calib-summary", default=None, help="m7_calibration_analysis summary: its chosen ambiguity threshold overrides --ambiguity-nats")
    ap.add_argument("--oracle-start", action="store_true", help="ablation: register every shot from the ground truth alone")
    ap.add_argument("--oracle-basin", action="store_true", help="ablation: the finest registration stage alone, from the ground truth")
    ap.add_argument("--seg-error-mm", type=float, default=0.0, help="S5: model-side boundary error SD (mm); 0 = none")
    ap.add_argument("--seg-corr-mm", type=float, default=10.0, help="S5: correlation length of the boundary error (mm)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.calib_summary:
        args.ambiguity_nats = float(json.loads(Path(args.calib_summary).read_text(encoding="utf-8"))["chosen"]["ambiguity_nats"])
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    if args.sid is None:
        args.sid = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))["per_subject_median_of_source_to_pelvis_centroid"]
    if args.alpha is None:
        if args.alpha_from is None:
            raise SystemExit("give --alpha or --alpha-from")
        src = json.loads(Path(args.alpha_from).read_text(encoding="utf-8"))
        if args.alpha_key:
            for part in args.alpha_key.split("."):
                src = src[part]
            args.alpha = float(src)
        else:
            args.alpha = src[args.alpha_condition]["map_spectral"]["alpha_all"]
    split = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))
    cases = args.cases if args.cases else split[args.split][: args.n_cases]
    reg_cfg = RegConfig(n_starts=args.n_starts, search_starts=args.search_starts, select=args.select, coarse_prior=args.coarse_prior, body_hop=args.body_hop, temper=args.temper)
    light = LightSimConfig(n0=1e4, spr=0.5, scatter_sigma_mm=50.0, detector_blur_px=0.5, electronic_sigma=2.0, noise=True,
                           gain=(0.5, 2.0), offset=(-1.0, 1.0), gamma=(0.9, 1.1))  # as M4/M5 light_noisy
    noise = RealisticNoise.from_summary(args.residuals, args.noise_amplitude) if args.noise_amplitude > 0 else None
    cfg = LoopConfig(budget=args.budget, threshold_mm=args.threshold_mm, maha_threshold=args.maha_threshold, alpha=args.alpha,
                     n_mc=args.n_mc, flag_unregistered=args.flag_unregistered, ambiguity_nats=args.ambiguity_nats, restart_from_prior=args.restart_from_prior, candidates=grid_angles(), tracked=args.setting == "tracked",
                     untracked_rounds=args.untracked_rounds, mc_seed=args.seed, oracle_start=args.oracle_start,
                     oracle_basin=args.oracle_basin)
    config = vars(args) | {"reg_config": reg_cfg.to_dict(), "light": light.to_dict(), "case_list": cases,
                           "noise_calibration": noise.calibration if noise is not None else None}
    out = resume_or_start(Path(args.out), config, args.seed, args.resume)
    case_dir = out / "cases"
    case_dir.mkdir(exist_ok=True)
    loss = GMNCC(standardize=True)
    for cid in cases:
        name = f"pengwin{cid:03d}"
        if (case_dir / f"{name}_traj.csv").exists():
            print(f"{name}: done, skipped", flush=True)
            continue
        t_case = time.perf_counter()
        rng_scene = np.random.default_rng([args.seed, cid])  # same draws as M4/M5
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, args.sid, rng_scene, n_targets=args.n_targets, target_seed=args.seed,
                                    volume_labels=(mu, lab))
        seg_stats = None
        if scene is not None and args.seg_error_mm > 0:  # the registration model from a perturbed segmentation
            lab_m, seg_stats = perturb_segmentation(lab, scene.plan, mu.spacing, args.seg_error_mm, args.seg_corr_mm,
                                                    np.random.default_rng([args.seed, cid, 7]))
            dec_model = decompose(mu, lab_m, scene.plan, soft_value=scene.dec.soft_value)
            del lab_m
        else:
            dec_model = scene.dec if scene is not None else None
        del hu, mu, lab
        if scene is None:
            (case_dir / f"{name}.json").write_text(json.dumps({"skipped": "no moving body visible in enough views"}), encoding="utf-8")
            pd.DataFrame([]).to_csv(case_dir / f"{name}_traj.csv", index=False)
            continue
        K = scene.n_bodies
        iso_t = torch.from_numpy(scene.isocenter).to(DEV, torch.float64)
        execution = None
        if args.exec_sigma_rot_deg > 0 or args.exec_sigma_trans_mm > 0:
            sr, st = math.radians(args.exec_sigma_rot_deg), args.exec_sigma_trans_mm

            def execution(view, cid=cid, sr=sr, st=st, iso_t=iso_t):
                c = torch.from_numpy(execution_error(args.seed * 1000 + cid, view, sr, st)).to(DEV)[None]
                return camera_motion(c, iso_t)[0]
        moved = moved_volume(scene.dec, scene.T_gt, 0.0)
        meas = LightMeasurement(moved, PENGWIN_INTR, scene.isocenter, args.sid, light, list(reg_cfg.scales), seed=args.seed * 1000 + cid,
                                device=DEV, execution=execution)
        del moved
        if noise is not None:
            meas = NoisyMeasurement(meas, noise, seed=args.seed * 1000 + cid)
        r32 = MultiBodyRenderer(dec_model, PENGWIN_INTR.resized(128), device=DEV, backend="triton", supersample=2)
        r64 = MultiBodyRenderer(dec_model, PENGWIN_INTR.resized(128), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
        del dec_model
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
        prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(args.sigma_rot_deg), args.sigma_trans_mm)
        cam_prior = CameraPrior(math.radians(args.cam_sigma_rot_deg), args.cam_sigma_trans_mm, iso_t) if args.setting == "untracked" else None
        ctx = TrajectoryContext(r32, r64, PENGWIN_INTR, scene.isocenter, args.sid, I, torch.from_numpy(scene.T_gt).to(DEV),
                                [torch.from_numpy(t).to(DEV) for t in scene.targets], prior, loss, reg_cfg, meas,
                                cam_prior=cam_prior, execution=execution)
        print(f"{name}: K={K} {scene.names} {[round(v, 1) for v in scene.volumes_cm3]} cm3", flush=True)
        cache = PathCache()
        rows, traj = [], []
        for pol in args.policies:
            for s in (range(args.random_seeds) if pol == "random" else [0]):
                t0 = time.perf_counter()
                rr = run_trajectory(ctx, cfg, pol, np.random.default_rng([args.seed, cid, s, POLICY_IDS[pol]]), cache=cache)
                for r in rr:
                    rows.append({"case": name, "policy": pol, "seed": s, "K": K, **{k: jsonable(v) for k, v in r.items()}})
                t = {"case": name, "policy": pol, "seed": s, "K": K, "seconds": time.perf_counter() - t0,
                     "shots_to_certified": endpoint(rr, "certified", args.budget),
                     "shots_to_true_below": endpoint([{**r, "ok": r["true_max"] <= args.threshold_mm} for r in rr], "ok", args.budget),
                     "n_false_certified": sum(r["certified"] and r["true_max"] > args.threshold_mm for r in rr),
                     "final_true_max": rr[-1]["true_max"], "final_certified": rr[-1]["certified"],
                     "views": json.dumps(rr[-1]["views"])}
                traj.append(t)
                print(f"  {pol} seed {s}: cert at {t['shots_to_certified']}, true<{args.threshold_mm} at {t['shots_to_true_below']}, "
                      f"false {t['n_false_certified']}, final true max {t['final_true_max']:.2f} ({t['seconds']:.0f} s)", flush=True)
        info = {"bodies": scene.names, "volumes_cm3": scene.volumes_cm3, "frozen": scene.frozen, "xi_gt": scene.xi_gt.tolist(),
                "isocenter": scene.isocenter.tolist(), "cache_hits": cache.hits, "cache_misses": cache.misses, "seg_error": seg_stats,
                "seconds": time.perf_counter() - t_case}
        # write the trajectories last: their presence marks the case as finished
        (case_dir / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        pd.DataFrame(rows).to_csv(case_dir / f"{name}_shots.csv", index=False)
        pd.DataFrame(traj).to_csv(case_dir / f"{name}_traj.csv.tmp", index=False)
        os.replace(case_dir / f"{name}_traj.csv.tmp", case_dir / f"{name}_traj.csv")
        print(f"{name}: {cache.misses} registrations, {cache.hits} reused, {info['seconds'] / 60:.1f} min", flush=True)
        del r32, r64, meas, ctx, cache
        torch.cuda.empty_cache()
    shots = pd.concat([pd.read_csv(p) for p in sorted(case_dir.glob("*_shots.csv")) if p.stat().st_size > 1], ignore_index=True)
    traj = pd.concat([pd.read_csv(p) for p in sorted(case_dir.glob("*_traj.csv")) if p.stat().st_size > 1], ignore_index=True)
    shots.to_csv(out / "per_shot.csv", index=False)
    traj.to_csv(out / "trajectories.csv", index=False)
    finish_run(out, summarize(traj, args))


def summarize(traj: pd.DataFrame, args) -> dict:
    """Headline numbers per policy (random: averaged over seeds within a case first)."""
    B = args.budget
    per_case = traj.groupby(["case", "policy"]).agg(cert=("shots_to_certified", "mean"), true=("shots_to_true_below", "mean"),
                                                    cert_rate=("shots_to_certified", lambda x: float((x <= B).mean())),
                                                    false=("n_false_certified", "sum")).reset_index()
    out: dict = {"n_cases": int(traj.case.nunique()), "n_trajectories": len(traj)}
    out["per_policy"] = {p: {"mean_shots_to_certified": float(g.cert.mean()), "mean_shots_to_true_below": float(g.true.mean()),
                             "certified_within_budget": float(g.cert_rate.mean()), "false_certified_shots": int(g["false"].sum())}
                         for p, g in per_case.groupby("policy")}
    return out


if __name__ == "__main__":
    main()
