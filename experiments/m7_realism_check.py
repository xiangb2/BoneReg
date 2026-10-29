"""Do synthetic measurements with realistic structured noise give real-sized registration errors? (dev cases)

Per dev case: the M4/M5 scene, the M5 multi-view sets (AP + v1; AP + v2; AP + v1 + v2; AP + inlet +
outlet), measured images = the light simulator (M4/M5 settings) plus `RealisticNoise` (real DeepFluoro
residual correlation, variance A * c(0) * var(y)) for each amplitude in --amplitudes. MAP registration
from the CT pose (the planner's setting) and the M5 predictors at the estimate. Reported per amplitude:
mTRE of large bodies (>= --large-cm3, comparable to DeepFluoro hemipelves) by number of views, next to
the DeepFluoro Protocol B errors (results/m5_deepfluoro), and the raw (alpha = 1) coverage of the
map_spectral 95% bounds.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import time
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.m4_registration import load_hu_mu, moved_volume, tre_stats
from experiments.m5_calibration import PREDICTORS, VIEW_SETS, predict_all, random_views
from x1nbv.plan.loop import start_diagnostics
from x1nbv.plan.measure import LightMeasurement
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig, register
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.render.realistic_noise import NoisyMeasurement, RealisticNoise
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS, carm_rt_inv
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = torch.device("cuda")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m7_realism_check")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n-cases", type=int, default=10)
    ap.add_argument("--amplitudes", type=float, nargs="*", default=[1.0, 3.654])
    ap.add_argument("--residuals", default="results/m7_real_residuals/summary.json")
    ap.add_argument("--large-cm3", type=float, default=100.0)
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--select", choices=["data", "map", "map_polished"], default="data")
    ap.add_argument("--coarse-prior", action="store_true", help="MAP in every registration stage")
    ap.add_argument("--body-hop", action="store_true", help="per-body global MAP search after the starts")
    ap.add_argument("--temper", type=float, default=1.0, help="estimator temperature factor (calibrated Gibbs posterior)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.85)
    sid = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))["per_subject_median_of_source_to_pelvis_centroid"]
    cases = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))[args.split][: args.n_cases]
    noises = {a: RealisticNoise.from_summary(args.residuals, a) for a in args.amplitudes}
    loss, reg_cfg = GMNCC(standardize=True), RegConfig(n_starts=args.n_starts, select=args.select, coarse_prior=args.coarse_prior, body_hop=args.body_hop, temper=args.temper)
    out = start_run(args.out, vars(args) | {"reg_config": reg_cfg.to_dict(), "cases": cases, "noise_calibration": {str(a): n.calibration for a, n in noises.items()}}, seed=args.seed)
    light = LightSimConfig(n0=1e4, spr=0.5, scatter_sigma_mm=50.0, detector_blur_px=0.5, electronic_sigma=2.0, noise=True,
                           gain=(0.5, 2.0), offset=(-1.0, 1.0), gamma=(0.9, 1.1))
    rows, regs = [], []
    for cid in cases:
        name = f"pengwin{cid:03d}"
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, sid, np.random.default_rng([args.seed, cid]), volume_labels=(mu, lab))
        del hu, mu, lab
        K = scene.n_bodies
        rv = random_views(np.random.default_rng([args.seed, cid, 100]), 2)
        angles = {"AP": CLINICAL_VIEWS["AP"], "inlet": CLINICAL_VIEWS["inlet"], "outlet": CLINICAL_VIEWS["outlet"], "v1": rv[0], "v2": rv[1]}
        base = LightMeasurement(moved_volume(scene.dec, scene.T_gt, 0.0), PENGWIN_INTR, scene.isocenter, sid, light,
                                list(reg_cfg.scales), seed=args.seed * 1000 + cid, device=DEV)
        r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, backend="triton", supersample=2)
        r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
        prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(5), 10.0)
        T_gt = torch.from_numpy(scene.T_gt).to(DEV)
        q = [torch.from_numpy(t).to(DEV) for t in scene.targets]
        for a, noise in noises.items():
            meas = NoisyMeasurement(base, noise, seed=args.seed * 1000 + cid)
            for vs, names in VIEW_SETS.items():
                if len(names) < 2:
                    continue
                views = [angles[n] for n in names]
                pyrs = [meas.pyramid(v) for v in views]
                pyr = {s: torch.cat([p[s] for p in pyrs]).to(DEV) for s in reg_cfg.scales}
                rt = torch.from_numpy(np.stack([carm_rt_inv(*v, scene.isocenter, sid) for v in views])).to(DEV)
                r32.set_intrinsics(PENGWIN_INTR.resized(128))
                t0 = time.perf_counter()
                T, info = register(r32, PENGWIN_INTR, rt, pyr, I, loss, reg_cfg, q, r_polish=r64, prior=prior)
                t_reg = time.perf_counter() - t0
                diag = start_diagnostics(info, prior, q, T)
                regs.append({"case": name, "amplitude": a, "view_set": vs, "n_views": len(names), "tau": info["polish"]["tau"],
                             "tau_est": info["polish"].get("tau_est", info["polish"]["tau"]), "temper": info["polish"].get("temper", 1.0),
                             "best_start": info["best_start"], "maha": json.dumps(prior.mahalanobis(T).tolist()), "reg_seconds": t_reg,
                             **{k: json.dumps(v) for k, v in diag.items() if k != "best_start"}})
                bounds, nz = predict_all(r32, r64, rt, pyr[128], T, loss, prior, info["polish"]["tau"], q, 2000,
                                         torch.Generator().manual_seed(args.seed))
                true = tre_stats(T, T_gt, q)
                torch.cuda.empty_cache()
                for k in range(K):
                    rows.append({"case": name, "amplitude": a, "view_set": vs, "n_views": len(names), "body_name": scene.names[k],
                                 "volume_cm3": scene.volumes_cm3[k], "true_mtre": true[k][0],
                                 "rel_var_mean": float(np.mean(nz["rel_var"])),
                                 **{f"{p}_bound": bounds[p]["bound"][k] for p in PREDICTORS}})
                print(f"{name} A={a} {vs}: true {[round(t[0], 3) for t in true]} rel_var {np.round(nz['rel_var'], 3).tolist()}", flush=True)
            pd.DataFrame(rows).to_csv(out / "per_body.csv", index=False)
            pd.DataFrame(regs).to_csv(out / "per_registration.csv", index=False)
        del r32, r64, base
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    real = pd.read_csv("results/m5_deepfluoro/per_body.csv")
    summary = {"deepfluoro_hemipelvis_mtre": {"median": float(real.true_mtre.median()),
                                              "by_n_views": {int(k): float(g.true_mtre.median()) for k, g in real.groupby("n_views")}},
               "deepfluoro_rel_var_median": json.loads(Path(args.residuals).read_text(encoding="utf-8"))["rel_var_median"]}
    for a, g in df.groupby("amplitude"):
        big = g[g.volume_cm3 >= args.large_cm3]
        summary[f"A={a}"] = {"large_bodies_n": len(big), "large_mtre_median": float(big.true_mtre.median()),
                             "large_mtre_by_n_views": {int(k): float(x.true_mtre.median()) for k, x in big.groupby("n_views")},
                             "all_mtre_median": float(g.true_mtre.median()), "all_mtre_p90": float(g.true_mtre.quantile(0.9)),
                             "rel_var_median": float(g.rel_var_mean.median()),
                             "raw_coverage_alpha1": {p: float((g.true_mtre <= g[f"{p}_bound"]).mean()) for p in PREDICTORS},
                             "alpha_fit": {p: float(np.quantile(g.true_mtre / g[f"{p}_bound"], 0.95)) ** 2 for p in PREDICTORS}}
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
