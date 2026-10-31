"""Certificate ablations on the logged S1 registrations (exploratory, post hoc; DECISIONS 2026-10-31).

At every unique S1 registration (case, acquired views) the calibrated posterior is recomputed at the logged
estimate with the planner run's own inputs: the same scene and measurements (rebuilt and seeded exactly as
experiments/m7_study.py), renderers, prior, tempered temperature (the logged tau) and Monte-Carlo seed. The
per-fragment 95% bounds are formed three ways:
  full       as in the planner (validation: must reproduce the logged bounds up to the 6-decimal pose log),
  alpha1     no calibration (alpha = 1),
  blockdiag  the coupling between fragments dropped: cross-fragment blocks of H and V set to zero (each
             fragment as if the others were known), alpha as calibrated.
Estimates, flags and stability shifts are the logged ones, so only the bound changes. The planner's views are
unchanged (chosen with the full model): this ablates the certificate, not the planning.

Analysis (common five-shot horizon, threshold 2 mm, as experiments/m7_robustness.py): per variant, coverage of
the unflagged fragment bounds (all, non-gross) and median bound; per policy, local and stable certification
(mean shots, false stops) and shots to a correct certification under the stable rule.

Writes results/m7_certificate_ablation/{cases/*.csv, per_registration.csv, summary.json}.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.m4_registration import load_hu_mu, moved_volume
from experiments.m7_analysis import load, trajectories
from experiments.m7_robustness import per_case, stop_stats, with_correct
from x1nbv.fisher.predict import tre_bounds
from x1nbv.plan.candidates import candidate_rt_inv
from x1nbv.plan.info import posterior_state, sandwich_alpha
from x1nbv.plan.loop import _path_seed, path_key
from x1nbv.plan.measure import LightMeasurement
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.render.realistic_noise import NoisyMeasurement, RealisticNoise
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = "cuda"
f64 = torch.float64
VARIANTS = ("full", "alpha1", "blockdiag")


def case_rows(cid: int, regs: pd.DataFrame, cfg: dict) -> list[dict]:
    seed, rc = int(cfg["seed"]), cfg["reg_config"]
    hu, mu, lab = load_hu_mu(cid)
    scene = build_pengwin_scene(cid, CLINICAL_VIEWS, cfg["sid"], np.random.default_rng([seed, cid]), n_targets=cfg["n_targets"],
                                target_seed=seed, volume_labels=(mu, lab))
    del hu, mu, lab
    lt = cfg["light"]
    light = LightSimConfig(n0=lt["n0"], spr=lt["spr"], scatter_sigma_mm=lt["scatter_sigma_mm"], detector_blur_px=lt["detector_blur_px"],
                           electronic_sigma=lt["electronic_sigma"], noise=lt["noise"], gain=tuple(lt["gain"]), offset=tuple(lt["offset"]),
                           gamma=tuple(lt["gamma"]))
    moved = moved_volume(scene.dec, scene.T_gt, 0.0)
    meas = LightMeasurement(moved, PENGWIN_INTR, scene.isocenter, cfg["sid"], light, list(rc["scales"]), seed=seed * 1000 + cid, device=DEV)
    del moved
    meas = NoisyMeasurement(meas, RealisticNoise.from_summary(cfg["residuals"], cfg["noise_amplitude"]), seed=seed * 1000 + cid)
    r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, backend="triton", supersample=2)
    r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, dtype=f64, backend="torch", supersample=2)
    K = scene.n_bodies
    I = torch.eye(4, dtype=f64, device=DEV).repeat(K, 1, 1)
    prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), np.radians(cfg["sigma_rot_deg"]), cfg["sigma_trans_mm"])
    targets = [torch.from_numpy(t).to(DEV) for t in scene.targets]
    loss = GMNCC(standardize=True)
    temper, alpha, size = float(rc["temper"]), float(cfg["alpha"]), int(rc["scales"][-1])
    r32.set_intrinsics(PENGWIN_INTR.resized(size))
    mask = torch.block_diag(*[torch.ones(6, 6, dtype=f64, device=DEV)] * K)
    rows = []
    for _, r in regs.iterrows():
        key = path_key([tuple(v) for v in r.views])
        rt = torch.from_numpy(candidate_rt_inv(list(key), scene.isocenter, cfg["sid"])).to(DEV)
        y = torch.cat([meas.pyramid(v)[size] for v in key]).to(DEV)[:, 0]
        T = torch.tensor(json.loads(r.poses) if isinstance(r.poses, str) else r.poses, dtype=f64, device=DEV)
        with torch.no_grad():
            x = r64(rt, T)[:, 0]
        st = posterior_state(r32, x, y, rt, T, loss, prior, float(r.tau), alpha, targets, temper=temper)
        Hb, Vb = st.H * mask, st.V * mask
        sig = {"full": st.body_covariance(), "alpha1": replace(st, alpha=1.0).body_covariance(),
               "blockdiag": sandwich_alpha(Hb / st.tau + st.P, Vb / st.tau**2, st.P, alpha)}
        out = {"case": r.case, "path": r.path, "shot": int(r.shot), "K": K, "logged_case_bound": float(r.case_bound),
               "logged_bound": json.dumps(list(r.bound))}
        for v in VARIANTS:
            b = tre_bounds(sig[v], st.targets, st.pivots, n_mc=int(cfg["n_mc"]), generator=torch.Generator().manual_seed(_path_seed(seed, key)))
            out[f"{v}_bound"] = json.dumps([float(z) for z in b["bound"]])
            out[f"{v}_case_bound"] = float(b["case_bound"])
        rows.append(out)
    del r32, r64, meas
    torch.cuda.empty_cache()
    return rows


def analyse(d: pd.DataFrame, P: pd.DataFrame, horizon: int, t: float) -> dict:
    res: dict = {}
    lb = np.concatenate([json.loads(s) for s in P.logged_bound])
    fb = np.concatenate([json.loads(s) for s in P.full_bound])
    rel = np.abs(fb - lb) / np.maximum(lb, 1e-9)
    res["validation"] = {"n_registrations": int(len(P)), "bound_rel_diff_median": float(np.median(rel)), "bound_rel_diff_p99": float(np.quantile(rel, 0.99)),
                         "case_bound_rel_diff_median": float(np.median(np.abs(P.full_case_bound - P.logged_case_bound) / P.logged_case_bound))}
    key = P.set_index(["case", "path"])
    u = d.drop_duplicates(["case", "path"])
    for v in VARIANTS:
        dv = d.copy()
        idx = list(zip(dv.case, dv.path))
        dv["bound"] = [json.loads(key.loc[i, f"{v}_bound"]) for i in idx]
        dv["case_bound"] = [float(key.loc[i, f"{v}_case_bound"]) for i in idx]
        uv = dv.drop_duplicates(["case", "path"])
        rows = [(tm, b, k in (set(fl) if isinstance(fl, list) else set())) for tm_l, b_l, fl in zip(uv.true_mtre, uv.bound, uv.flagged)
                for k, (tm, b) in enumerate(zip(tm_l, b_l))]
        B = pd.DataFrame(rows, columns=["true", "bound", "flagged"])
        ub = B[~B.flagged]
        rv = {"coverage_unflagged": float((ub.true <= ub.bound).mean()),
              "coverage_unflagged_nongross": float((ub.true <= ub.bound)[ub.true <= 5].mean()),
              "median_bound": float(ub.bound.median())}
        dh = dv[dv.shot <= horizon]
        for rule in ("local", "stable"):
            tr = with_correct(trajectories(dh, t, horizon, rule), t, horizon)
            pc = per_case(tr)
            rv[rule] = {"mean_cert": {p: float(g.shots_to_cert.mean()) for p, g in pc.groupby("policy")},
                        "mean_correct": {p: float(g.shots_to_correct.mean()) for p, g in pc.groupby("policy")},
                        "stop": {p: {k: s[k] for k in ("n_certified", "n_false_at_stop", "n_traj")} for p, s in stop_stats(tr, t).items()}}
        res[v] = rv
    res["n_unique_registrations"] = int(len(u))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/m7_s1")
    ap.add_argument("--out", default="results/m7_certificate_ablation")
    ap.add_argument("--cases", type=int, nargs="*", help="smoke test on these case ids")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.85)
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    if cfg.get("setting") != "tracked" or cfg.get("flag_unregistered"):
        raise SystemExit("implemented for the tracked setting without flag_unregistered (S1)")
    out = Path(args.out)
    resume = (out / "meta.json").exists() and not args.cases
    out = start_run(out, vars(args), seed=int(cfg["seed"])) if not resume else out
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    d = load(run)
    d["poses"] = pd.read_csv(run / "per_shot.csv", usecols=["poses"]).poses.values
    u = d.drop_duplicates(["case", "path"])
    cdir = out / "cases"
    cdir.mkdir(exist_ok=True)
    cases = sorted(u.case.unique()) if not args.cases else [f"pengwin{c:03d}" for c in args.cases]
    for name in cases:
        f = cdir / f"{name}.csv"
        if f.exists():
            continue
        rows = case_rows(int(name[7:10]), u[u.case == name], cfg)
        pd.DataFrame(rows).to_csv(f, index=False)
        P = pd.DataFrame(rows)
        rel = np.abs(P.full_case_bound - P.logged_case_bound) / P.logged_case_bound
        print(f"{name}: {len(P)} registrations, case-bound rel. diff median {rel.median():.4f} max {rel.max():.4f}", flush=True)
    if args.cases:
        return
    P = pd.concat([pd.read_csv(p) for p in sorted(cdir.glob("*.csv"))])
    P.to_csv(out / "per_registration.csv", index=False)
    summary = analyse(d, P, args.horizon, args.t)
    finish_run(out, summary)
    print(json.dumps(summary["validation"], indent=1))
    for v in VARIANTS:
        s = summary[v]
        print(v, round(s["coverage_unflagged"], 3), round(s["coverage_unflagged_nongross"], 3), round(s["median_bound"], 3),
              "minimax", s["local"]["stop"]["minimax"], s["stable"]["stop"]["minimax"], round(s["stable"]["mean_correct"]["minimax"], 2),
              "fixed", s["local"]["stop"]["fixed"], round(s["stable"]["mean_correct"]["fixed"], 2))


if __name__ == "__main__":
    main()
