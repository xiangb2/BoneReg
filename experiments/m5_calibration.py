"""M5: predicted vs true registration error on synthetic PENGWIN scenes (calibration data).

Setting = the planner's (M6/M7): the pre-operative CT pose is the prior mean and the start of every
registration; the true fragment displacements follow brief 4.3 (rotation U[0, 10] deg, translation
U[0, 15] mm); prior sigma 5 deg / 10 mm per axis (brief 5.3 / 5.5; conservative for these draws).
Per case (configs/splits/pengwin.yaml, --split): the M4 scene (same bodies and ground truth), five
views (AP, inlet 25, outlet 40, and two random views v1, v2 from the planner's candidate grid,
orbital and angular in [-45, 45] deg in 5 deg steps, at least 15 deg from AP), and five view sets:
  1v_AP = {AP}, 2v_a = {AP, v1}, 2v_b = {AP, v2}, 3v_rand = {AP, v1, v2}, 3v_clin = {AP, inlet, outlet}.
Measurements per condition (all five views rendered once): deepdrr (main) and light_noisy (as M4).
Registration: x1nbv.reg.register.register with the MAP polish (prior). At each estimate the
predicted covariances (x1nbv.fisher.predict) are computed from the residuals:
  map_white, map_kappa, map_spectral (MAP sandwich with white / kappa-scaled / spectral residual
  noise), crb_white, crb_kappa (Bayesian CRB, brief's form);
and their 95% bounds on every body's mTRE and on the worst body's mTRE (alpha = 1; calibration and
cross-validation are in experiments/m5_analysis.py). True errors: mTRE over 300 surface targets.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch loads

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.m4_registration import COND_IDS, load_hu_mu, measurements, moved_volume, tre_stats
from x1nbv.plan.loop import footprint_correlation, start_diagnostics
from x1nbv.plan.measure import LightMeasurement
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.realistic_noise import NoisyMeasurement, RealisticNoise
from x1nbv.fisher.fisher import flat
from x1nbv.fisher.jacobian import current_pivots, jacobian_fd
from x1nbv.fisher.predict import crb_covariance, data_terms, map_covariance, prior_hessian, residual_model, tre_bounds
from x1nbv.geometry import apply
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig, register
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS, beam_direction, carm_rt_inv
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = torch.device("cuda")
VIEW_SETS = {"1v_AP": ["AP"], "2v_a": ["AP", "v1"], "2v_b": ["AP", "v2"], "3v_rand": ["AP", "v1", "v2"],
             "3v_clin": ["AP", "inlet", "outlet"]}
PREDICTORS = ["map_white", "map_kappa", "map_spectral", "crb_white", "crb_kappa"]


def random_views(rng: np.random.Generator, n: int, min_sep_deg: float = 15.0, half: float = 45.0, step: float = 5.0) -> list[tuple[float, float]]:
    grid = np.arange(-half, half + 1e-9, step)
    ap = beam_direction(0.0, 0.0)
    out = []
    while len(out) < n:
        o, a = float(rng.choice(grid)), float(rng.choice(grid))
        sep = np.degrees(np.arccos(np.clip(beam_direction(o, a) @ ap, -1, 1)))
        if sep >= min_sep_deg and (o, a) not in out:
            out.append((o, a))
    return out


def predict_all(r32, r64, rt, y128, T_hat, loss, prior, tau, targets_ref, n_mc, gen, relative_to=None) -> tuple[dict, dict]:
    with torch.no_grad():
        x = r64(rt, T_hat)[:, 0]
    J = flat(jacobian_fd(r32, rt, T_hat))
    res = residual_model(x, y128[:, 0])
    terms = data_terms(J, x, res, loss)
    P = prior_hessian(prior, r32, T_hat)
    S = {
        "map_white": map_covariance(terms.H, terms.V["white"], P, tau),
        "map_kappa": map_covariance(terms.H, terms.V["kappa"], P, tau),
        "map_spectral": map_covariance(terms.H, terms.V["spectral"], P, tau),
        "crb_white": crb_covariance(terms.F["white"], P),
        "crb_kappa": crb_covariance(terms.F["kappa"], P),
    }
    q_now = [apply(T_hat[k], targets_ref[k].to(T_hat)) for k in range(T_hat.shape[0])]
    c_now = current_pivots(r32, T_hat)
    bounds = {name: tre_bounds(Sig, q_now, c_now, n_mc=n_mc, generator=gen) for name, Sig in S.items()}
    if relative_to is not None:  # errors relative to another body (e.g. hemipelvis vs sacrum)
        for name, Sig in S.items():
            bounds[name + "@rel"] = tre_bounds(Sig, q_now, c_now, n_mc=n_mc, generator=gen, relative_to=relative_to)
    noise = {"rel_var": res.rel_var.tolist(), "kappa": res.kappa.tolist(), "gain": res.gain.tolist()}
    return bounds, noise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m5_calibration")
    ap.add_argument("--split", default="calib")
    ap.add_argument("--n-cases", type=int, default=30)
    ap.add_argument("--cases", type=int, nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=["deepdrr", "light_noisy"])
    ap.add_argument("--view-sets", nargs="*", default=list(VIEW_SETS))
    ap.add_argument("--sigma-rot-deg", type=float, default=5.0)
    ap.add_argument("--sigma-trans-mm", type=float, default=10.0)
    ap.add_argument("--rot-deg", type=float, nargs=2, default=[0.0, 10.0])
    ap.add_argument("--trans-mm", type=float, nargs=2, default=[0.0, 15.0])
    ap.add_argument("--min-sep-deg", type=float, default=15.0)
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--n-mc", type=int, default=4000)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--sid", type=float, default=None)
    # measurement settings (as M4)
    ap.add_argument("--light-step-factor", type=float, default=0.5)
    ap.add_argument("--n0", type=float, default=1e4)
    ap.add_argument("--photon-count", type=float, default=1e4)
    ap.add_argument("--spr", type=float, default=0.5)
    ap.add_argument("--scatter-sigma-mm", type=float, default=50.0)
    ap.add_argument("--det-blur-px", type=float, default=0.5)
    ap.add_argument("--electronic-sigma", type=float, default=2.0)
    ap.add_argument("--gain", type=float, nargs=2, default=[0.5, 2.0])
    ap.add_argument("--offset", type=float, nargs=2, default=[-1.0, 1.0])
    ap.add_argument("--gamma", type=float, nargs=2, default=[0.9, 1.1])
    ap.add_argument("--spectrum", default="90KV_AL40")
    ap.add_argument("--deepdrr-step", type=float, default=0.1)
    ap.add_argument("--noise-amplitude", type=float, default=1.0, help="light_real: realistic noise amplitude A")
    ap.add_argument("--residuals", default="results/m7_real_residuals/summary.json")
    ap.add_argument("--select", choices=["data", "map", "map_polished"], default="data", help="registration start selection")
    ap.add_argument("--coarse-prior", action="store_true", help="MAP in every registration stage")
    ap.add_argument("--body-hop", action="store_true", help="per-body global MAP search after the starts")
    ap.add_argument("--temper", type=float, default=1.0, help="estimator temperature factor (calibrated Gibbs posterior)")
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--search-starts", default="alternate", choices=["alternate", "all", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.85,
                    help="cap the caching allocator: on WSL2 a full GPU spills into system RAM and slows 10x")
    ap.add_argument("--cache", default="cache/m5")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    if args.sid is None:
        geo = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))
        args.sid = geo["per_subject_median_of_source_to_pelvis_centroid"]
    split = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))
    candidates = args.cases if args.cases else split[args.split]
    reg_cfg = RegConfig(n_starts=args.n_starts, search_starts=args.search_starts, select=args.select, coarse_prior=args.coarse_prior, body_hop=args.body_hop, temper=args.temper)
    out = start_run(args.out, vars(args) | {"reg_config": reg_cfg.to_dict(), "candidates": candidates, "view_sets": VIEW_SETS}, seed=args.seed)
    run_cache = Path(args.cache) / Path(args.out).name
    loss = GMNCC(standardize=True)
    sizes = list(reg_cfg.scales)
    rows, regs, cases, n_done = [], [], {}, 0
    for cid in candidates:
        if n_done >= args.n_cases:
            break
        name = f"pengwin{cid:03d}"
        rng = np.random.default_rng([args.seed, cid])  # same draws as M4: same bodies and ground truth
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, args.sid, rng, tuple(args.rot_deg), tuple(args.trans_mm),
                                    n_targets=args.n_targets, target_seed=args.seed, volume_labels=(mu, lab))
        if scene is None:
            cases[name] = {"skipped": "no moving body visible in enough views"}
            continue
        del mu
        n_done += 1
        rv = random_views(np.random.default_rng([args.seed, cid, 100]), 2, args.min_sep_deg)
        angles = {"AP": CLINICAL_VIEWS["AP"], "inlet": CLINICAL_VIEWS["inlet"], "outlet": CLINICAL_VIEWS["outlet"], "v1": rv[0], "v2": rv[1]}
        vnames = list(angles)
        rt_np = np.stack([carm_rt_inv(*angles[n], scene.isocenter, args.sid) for n in vnames])
        scene5 = dataclasses.replace(scene, rt_inv=rt_np, view_names=vnames, angles=[angles[n] for n in vnames])
        rt_all = torch.from_numpy(rt_np).to(DEV)
        K = scene.n_bodies
        cases[name] = {"bodies": scene.names, "volumes_cm3": scene.volumes_cm3, "frozen": scene.frozen, "views": angles,
                       "xi_gt": scene.xi_gt.tolist(), "isocenter": scene.isocenter.tolist()}
        print(f"{name}: K={K} {scene.names} views {angles}", flush=True)
        r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(sizes[-1]), device=DEV, backend="triton", supersample=args.supersample)
        r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(sizes[-1]), device=DEV, dtype=torch.float64, backend="torch",
                                supersample=args.supersample)
        T_gt = torch.from_numpy(scene.T_gt).to(DEV)
        q_ref = [torch.from_numpy(t).to(DEV) for t in scene.targets]
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
        prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(args.sigma_rot_deg), args.sigma_trans_mm)
        cache = run_cache / name
        cache.mkdir(parents=True, exist_ok=True)
        for cond in args.conditions:
            t0 = time.perf_counter()
            if cond == "light_real":  # the M7 planner's measurement: light simulator + realistic noise, seeded per view
                light = LightSimConfig(n0=args.n0, spr=args.spr, scatter_sigma_mm=args.scatter_sigma_mm, detector_blur_px=args.det_blur_px,
                                       electronic_sigma=args.electronic_sigma, noise=True, gain=tuple(args.gain), offset=tuple(args.offset),
                                       gamma=tuple(args.gamma))
                base = LightMeasurement(moved_volume(scene.dec, scene.T_gt, 0.0), PENGWIN_INTR, scene.isocenter, args.sid, light,
                                        sizes, seed=args.seed * 1000 + cid, device=DEV)
                meas = NoisyMeasurement(base, RealisticNoise.from_summary(args.residuals, args.noise_amplitude), seed=args.seed * 1000 + cid)
                pys = [meas.pyramid(angles[n]) for n in vnames]
                pyr_all = {s: torch.cat([q[s] for q in pys]).to(DEV) for s in sizes}
                minfo = {"noise_amplitude": args.noise_amplitude}
                del base, meas
            else:
                pyr_all, minfo = measurements(cond, scene5, hu, lab, r32, rt_all, sizes, args, cache, np.random.default_rng([args.seed, cid, COND_IDS[cond]]))
            t_meas = time.perf_counter() - t0
            torch.cuda.empty_cache()
            for vs in args.view_sets:
                idx = [vnames.index(n) for n in VIEW_SETS[vs]]
                rt = rt_all[idx]
                pyr = {s: pyr_all[s][idx] for s in sizes}
                r32.set_intrinsics(PENGWIN_INTR.resized(sizes[-1]))
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                T_hat, info = register(r32, PENGWIN_INTR, rt, pyr, I, loss, reg_cfg, q_ref, r_polish=r64, prior=prior)
                t_reg = time.perf_counter() - t0
                tau = info["polish"]["tau"]
                t0 = time.perf_counter()
                gen = torch.Generator().manual_seed(int(np.random.default_rng([args.seed, cid, COND_IDS[cond], len(rows)]).integers(2**31)))
                bounds, noise = predict_all(r32, r64, rt, pyr[sizes[-1]], T_hat, loss, prior, tau, q_ref, args.n_mc, gen)
                t_pred = time.perf_counter() - t0
                torch.cuda.empty_cache()
                true = tre_stats(T_hat, T_gt, q_ref)
                init = tre_stats(I, T_gt, q_ref)
                maha = prior.mahalanobis(T_hat).tolist()
                case_true = max(t[0] for t in true)
                sdiag = start_diagnostics(info, prior, q_ref, T_hat)  # wrong-basin diagnostics (M7)
                with torch.no_grad():
                    x128 = r64(rt, T_hat)[:, 0]
                fpc = footprint_correlation(r32, rt, T_hat, x128, pyr[sizes[-1]][:, 0])
                del x128
                regs.append({"case": name, "condition": cond, "view_set": vs, "n_views": len(idx), "K": K, "tau": tau,
                             "true_case_max_mtre": case_true, **{f"{p}_case_bound": bounds[p]["case_bound"] for p in PREDICTORS},
                             "rel_var": json.dumps(noise["rel_var"]), "kappa": json.dumps(noise["kappa"]),
                             "best_start": info["best_start"], "reg_seconds": t_reg,
                             **{k: json.dumps(v) for k, v in sdiag.items() if k != "best_start"},
                             "start_objectives": json.dumps(info.get("start_objectives")),
                             "tau_est": info["polish"].get("tau_est", tau), "temper": info["polish"].get("temper", 1.0),
                             "gpu_reserved_gb": torch.cuda.memory_reserved() / 1e9, "gpu_max_alloc_gb": torch.cuda.max_memory_allocated() / 1e9, "pred_seconds": t_pred, "meas_seconds": t_meas})
                for k in range(K):
                    rows.append({"case": name, "condition": cond, "view_set": vs, "n_views": len(idx), "body": k,
                                 "body_name": scene.names[k], "volume_cm3": scene.volumes_cm3[k], "K": K,
                                 "init_mtre": init[k][0], "true_mtre": true[k][0], "true_maxtre": true[k][1], "prior_mahalanobis": maha[k],
                                 "fp_corr": fpc[k], "tau": tau, **({"start_dist": json.dumps([d[k] for d in sdiag["start_dist"]])} if sdiag else {}),
                                 **{f"{p}_bound": bounds[p]["bound"][k] for p in PREDICTORS},
                                 **{f"{p}_rms": bounds[p]["rms_tre"][k] for p in PREDICTORS},
                                 **{f"{p}_median": bounds[p]["median"][k] for p in PREDICTORS}})
                print(f"  {cond} {vs}: true {[round(t[0], 3) for t in true]} map_spectral bound "
                      f"{[round(b, 3) for b in bounds['map_spectral']['bound']]} crb_white {[round(b, 3) for b in bounds['crb_white']['bound']]} "
                      f"tau {tau:.2e} ({t_reg:.0f} s + {t_pred:.1f} s)", flush=True)
            pd.DataFrame(rows).to_csv(out / "per_body.csv", index=False)
            pd.DataFrame(regs).to_csv(out / "per_registration.csv", index=False)
            (out / "cases.json").write_text(json.dumps(cases, indent=2, default=float), encoding="utf-8")
        del r32, r64, hu, lab, scene, scene5
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_body.csv", index=False)
    pd.DataFrame(regs).to_csv(out / "per_registration.csv", index=False)
    (out / "cases.json").write_text(json.dumps(cases, indent=2, default=float), encoding="utf-8")
    summary = {"n_cases": int(df.case.nunique()) if len(df) else 0, "n_body_rows": len(df)}
    if len(df):
        for (cond, vs), g in df.groupby(["condition", "view_set"]):
            summary[f"{cond}/{vs}"] = {"n": len(g), "median_true_mtre": float(g.true_mtre.median()),
                                       **{f"{p}_raw_coverage": float((g.true_mtre <= g[f"{p}_bound"]).mean()) for p in PREDICTORS}}
    finish_run(out, summary)


if __name__ == "__main__":
    main()
