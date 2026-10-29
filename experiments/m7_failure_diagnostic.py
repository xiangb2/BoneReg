"""Why do small bodies fail under realistic noise: optimizer or estimator? (dev cases, realism check)

For every registration of results/m7_realism_check with a body above --fail-mm, rebuild the identical
scene and measurement (same seeds), register again (the registration is deterministic), and polish a
second MAP estimate started at the ground truth (128 px Adam + MAP polish, no search: the local MAP
optimum of the true basin). Both are scored with the same MAP objective
    O(T) = sum_v (1 - gmNCC_v(render(T), y_v)) / tau + prior.neg_log(T)
(float64 renderer, tau from the registration's polish). The registration is the source run's
(`reg_config` in its config.yaml). O(true basin) < O(estimate) means the
optimizer missed a better basin (an optimization failure); O(estimate) <= O(true basin) means the MAP
estimate itself is in the wrong basin (an estimator failure: the data prefer it). Per failing body k the
objective is also evaluated with only body k moved to its true-basin pose (attribution). Each start's
final pose (before the polish) is scored too: would selecting the start by the MAP objective instead of
the 128 px data loss have avoided the failure?
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.m4_registration import load_hu_mu, moved_volume, tre_stats
from experiments.m5_calibration import VIEW_SETS, random_views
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


def objective(r64, rt, T, y, loss, tau, prior) -> tuple[float, float, float]:
    with torch.no_grad():
        x = r64(rt, T)
        data = float((1.0 - loss(x, y.to(x))).sum())
        pr = float(prior.neg_log(T))
    return data / tau + pr, data, pr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m7_failure_diagnostic")
    ap.add_argument("--source", default="results/m7_realism_check")
    ap.add_argument("--fail-mm", type=float, default=2.0)
    ap.add_argument("--max-regs", type=int, default=40)
    ap.add_argument("--max-per-case", type=int, default=None, help="spread the sample over cases")
    ap.add_argument("--amplitudes", type=float, nargs="*", default=None, help="only these noise amplitudes")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.85)
    src_cfg = yaml.safe_load((Path(args.source) / "config.yaml").read_text(encoding="utf-8"))
    seed = int(src_cfg["seed"])
    df = pd.read_csv(Path(args.source) / "per_body.csv")
    if args.amplitudes:
        df = df[df.amplitude.isin(args.amplitudes)]
    worst = df.groupby(["case", "amplitude", "view_set"]).true_mtre.max().reset_index()
    fails = worst[worst.true_mtre > args.fail_mm]
    if args.max_per_case:
        fails = fails.groupby("case", sort=False).head(args.max_per_case)
    fails = fails.head(args.max_regs)
    out = start_run(args.out, vars(args) | {"source_config": src_cfg, "n_failing_registrations": len(fails)}, seed=seed)
    sid = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))["per_subject_median_of_source_to_pelvis_centroid"]
    light = LightSimConfig(n0=1e4, spr=0.5, scatter_sigma_mm=50.0, detector_blur_px=0.5, electronic_sigma=2.0, noise=True,
                           gain=(0.5, 2.0), offset=(-1.0, 1.0), gamma=(0.9, 1.1))
    rc = dict(src_cfg.get("reg_config") or {})  # the source run's registration (default RegConfig() for runs that did not log it)
    if "scales" in rc:
        rc["scales"] = tuple(rc["scales"])
    loss, reg_cfg = GMNCC(standardize=True), RegConfig(**rc)
    local_cfg = RegConfig(scales=(128,), n_starts=1, search_cycles=0, lr_rot=2.5e-3, lr_trans=0.25, coarse_prior=reg_cfg.coarse_prior)  # usual 128 px step sizes
    rows, regs = [], []
    for name, g in fails.groupby("case", sort=False):
        cid = int(name.replace("pengwin", ""))
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, sid, np.random.default_rng([seed, cid]), volume_labels=(mu, lab))
        del hu, mu, lab
        K = scene.n_bodies
        rv = random_views(np.random.default_rng([seed, cid, 100]), 2)
        angles = {"AP": CLINICAL_VIEWS["AP"], "inlet": CLINICAL_VIEWS["inlet"], "outlet": CLINICAL_VIEWS["outlet"], "v1": rv[0], "v2": rv[1]}
        base = LightMeasurement(moved_volume(scene.dec, scene.T_gt, 0.0), PENGWIN_INTR, scene.isocenter, sid, light,
                                list(reg_cfg.scales), seed=seed * 1000 + cid, device=DEV)
        r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, backend="triton", supersample=2)
        r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
        prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(5), 10.0)
        T_gt = torch.from_numpy(scene.T_gt).to(DEV)
        q = [torch.from_numpy(t).to(DEV) for t in scene.targets]
        for _, row in g.iterrows():
            a, vs = float(row.amplitude), row.view_set
            meas = NoisyMeasurement(base, RealisticNoise.from_summary(src_cfg["residuals"], a), seed=seed * 1000 + cid)
            views = [angles[n] for n in VIEW_SETS[vs]]
            pyrs = [meas.pyramid(v) for v in views]
            pyr = {s: torch.cat([p[s] for p in pyrs]).to(DEV) for s in reg_cfg.scales}
            rt = torch.from_numpy(np.stack([carm_rt_inv(*v, scene.isocenter, sid) for v in views])).to(DEV)
            r32.set_intrinsics(PENGWIN_INTR.resized(128))
            T_hat, info = register(r32, PENGWIN_INTR, rt, pyr, I, loss, reg_cfg, q, r_polish=r64, prior=prior)
            r32.set_intrinsics(PENGWIN_INTR.resized(128))
            T_loc, info_loc = register(r32, PENGWIN_INTR, rt, {128: pyr[128]}, T_gt, loss, local_cfg, q, r_polish=r64, prior=prior)
            tau = info["polish"]["tau"]
            y = pyr[128]
            o_hat, d_hat, p_hat = objective(r64, rt, T_hat, y, loss, tau, prior)
            o_loc, d_loc, p_loc = objective(r64, rt, T_loc, y, loss, tau, prior)
            e_hat, e_loc = tre_stats(T_hat, T_gt, q), tre_stats(T_loc, T_gt, q)
            starts = []
            for j, Tj in enumerate(info["start_poses"]):
                Tj = Tj.to(DEV)
                oj, dj, pj = objective(r64, rt, Tj, y, loss, tau, prior)
                starts.append({"O": oj, "data": dj, "prior": pj, "worst_mtre": max(e[0] for e in tre_stats(Tj, T_gt, q)),
                               "loss128": float(info["starts"][j]["loss"]), "search": bool(info["start_used_search"][j])})
            j_map = min(range(len(starts)), key=lambda j: starts[j]["O"])
            regs.append({"case": name, "amplitude": a, "view_set": vs, "tau": tau, "O_hat": o_hat, "O_true_basin": o_loc,
                         "data_hat": d_hat, "data_true_basin": d_loc, "prior_hat": p_hat, "prior_true_basin": p_loc,
                         "kind": "optimization" if o_loc < o_hat else "estimator",
                         "worst_hat": max(e[0] for e in e_hat), "worst_true_basin": max(e[0] for e in e_loc),
                         "best_start_data": int(info["best_start"]), "best_start_map": j_map,
                         "worst_at_map_start": starts[j_map]["worst_mtre"], "starts": json.dumps(starts)})
            for k in range(K):
                if e_hat[k][0] <= args.fail_mm:
                    continue
                T_mix = T_hat.clone()
                T_mix[k] = T_loc[k]
                o_mix, d_mix, p_mix = objective(r64, rt, T_mix, y, loss, tau, prior)
                rows.append({"case": name, "amplitude": a, "view_set": vs, "body": k, "body_name": scene.names[k],
                             "volume_cm3": scene.volumes_cm3[k], "mtre_hat": e_hat[k][0], "mtre_true_basin": e_loc[k][0],
                             "dO_swap": o_mix - o_hat, "dData_swap_over_tau": (d_mix - d_hat) / tau, "dPrior_swap": p_mix - p_hat,
                             "maha_hat": float(prior.mahalanobis(T_hat)[k]), "maha_true": float(prior.mahalanobis(T_gt)[k])})
            print(f"{name} A={a} {vs}: O_hat {o_hat:.3f} O_true_basin {o_loc:.3f} -> {regs[-1]['kind']}; worst "
                  f"{regs[-1]['worst_hat']:.2f} vs {regs[-1]['worst_true_basin']:.2f} mm", flush=True)
            torch.cuda.empty_cache()
            pd.DataFrame(regs).to_csv(out / "per_registration.csv", index=False)
            pd.DataFrame(rows).to_csv(out / "per_body.csv", index=False)
        del r32, r64, base
        torch.cuda.empty_cache()
    R, B = pd.DataFrame(regs), pd.DataFrame(rows)
    summary = {"n_registrations": len(R), "kind_counts": R.kind.value_counts().to_dict(),
               "by_amplitude": {str(a): g.kind.value_counts().to_dict() for a, g in R.groupby("amplitude")},
               "true_basin_worst_mtre_median": float(R.worst_true_basin.median()),
               "n_failing_bodies": len(B), "bodies_swap_improves": int((B.dO_swap < 0).sum()) if len(B) else 0,
               "map_start_selection_fixes": int(((R.worst_at_map_start <= args.fail_mm) & (R.worst_hat > args.fail_mm)).sum()),
               "map_start_differs": int((R.best_start_map != R.best_start_data).sum())}
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
