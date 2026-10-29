"""M4: multi-body registration accuracy and capture range on synthetic PENGWIN scenes.

Brief M4 pass: on 20 synthetic PENGWIN cases with 3 known views, median fragment mTRE below 1 mm
without noise and below 2 mm with DeepDRR-like noise; log success rate versus initial error.

Per case (split order of configs/splits/pengwin.yaml): scene from x1nbv.scene.synth (body plan,
field-of-view rule, ground-truth displacement), views AP + inlet + outlet (x1nbv.scene.carm), tracked
C-arm (views known), anchor and static bodies known. Measured images per condition:
- inverse_crime: the registration's own renderer at the truth (optimizer check only, not a gate
  condition);
- light_clean: line integrals of the physically moved CT at full detector resolution, intensity
  area-averaged to each working size, -log (no noise, no scatter): "without noise";
- deepdrr: DeepDRR (polychromatic, its own materials) of the moved HU CT at full resolution with
  scatter (SPR x blurred primary, added before noise) and Poisson noise: "DeepDRR-like noise";
- light_noisy: the brief's light simulator (x1nbv.render.measure_sim) with noise, scatter, blur and a
  random gain/offset/gamma per view (ablation).
Initial poses: ground truth plus s x a draw from the prior N(0, diag(sigma_rot^2, sigma_trans^2)) per
body (brief 5.3), with one standard draw per case shared by all s (common random numbers). The gate
uses s = 1 on every condition; the capture-range ladder adds the other s on `--ladder-conditions`.
Registration: x1nbv.reg.register.register (coarse to fine Adam, multi-start, float64 Newton polish).
Metrics per body: mean TRE over surface targets (mTRE) at the start, after each start, and final.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from x1nbv.fisher.tre import pose_tre
from x1nbv.io import pengwin
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.register import RegConfig, register
from x1nbv.render.measure_sim import (
    LightSimConfig,
    full_res_line_integrals,
    light_counts,
    line_integral_pyramid,
    neglog_pyramid,
    random_intensity_transform,
)
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.cases import hu_volume_to_mu
from x1nbv.scene.fragments import decompose, resample_moved
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene, initial_poses
from x1nbv.scene.volume import Volume

DEV = torch.device("cuda")
COND_IDS = {"inverse_crime": 0, "light_clean": 1, "deepdrr": 2, "light_noisy": 3, "light_real": 4}


def load_hu_mu(cid: int) -> tuple[Volume, Volume, np.ndarray]:
    case = pengwin.load_case(cid)
    img, lab = case.image(), case.labels()
    if not np.allclose(img.affine, lab.affine, atol=1e-4) or img.shape != lab.shape:
        raise ValueError(f"PENGWIN case {cid}: image and label grids differ")
    A = np.asarray(img.affine, dtype=np.float64)
    hu = Volume(img.data[0].numpy().astype(np.float32), A)
    mu = Volume(hu_volume_to_mu(img.data[0]), A.copy())
    return hu, mu, lab.data[0].numpy().astype(np.int16)


def moved_volume(dec, T_gt: np.ndarray, pad_value: float) -> Volume:
    pad = 20.0 if any(f.touches_edge for f in dec.fragments) else 0.0
    return resample_moved(dec.background, [f.excess for f in dec.fragments], list(T_gt), pad_mm=pad, pad_value=pad_value)


def measurements(cond: str, scene, hu: Volume, lab: np.ndarray, r32: MultiBodyRenderer, rt: torch.Tensor,
                 sizes: list[int], args, cache: Path, rng: np.random.Generator) -> tuple[dict[int, torch.Tensor], dict]:
    """{size: (V, 1, s, s)} measured images and a dict of measurement info."""
    T_gt = torch.from_numpy(scene.T_gt).to(DEV)
    info: dict = {}
    if cond == "inverse_crime":
        out = {}
        with torch.no_grad():
            for s in sizes:
                r32.set_intrinsics(PENGWIN_INTR.resized(s))
                out[s] = r32(rt, T_gt).double()
        return out, info
    if cond in ("light_clean", "light_noisy"):
        f = cache / "p_full.npy"
        if f.exists():
            p = torch.from_numpy(np.load(f)).to(DEV)
        else:
            vol = moved_volume(scene.dec, scene.T_gt, 0.0)
            p = full_res_line_integrals(vol, PENGWIN_INTR, rt, step_factor=args.light_step_factor, device=DEV)
            del vol
            np.save(f, p.cpu().numpy())
        if cond == "light_clean":
            return line_integral_pyramid(p, sizes), info
        cfg = LightSimConfig(n0=args.n0, spr=args.spr, scatter_sigma_mm=args.scatter_sigma_mm,
                             detector_blur_px=args.det_blur_px, electronic_sigma=args.electronic_sigma, noise=True,
                             gain=tuple(args.gain), offset=tuple(args.offset), gamma=tuple(args.gamma))
        gen = torch.Generator(device=DEV).manual_seed(int(rng.integers(2**31)))
        counts = light_counts(p, PENGWIN_INTR, cfg, gen)
        tr = random_intensity_transform(p.shape[0], cfg, rng)
        info["transforms"] = tr
        return neglog_pyramid(counts, cfg.n0, sizes, tr), info
    if cond == "deepdrr":
        from x1nbv.render import deepdrr_bridge as bridge

        sdir = cache / "deepdrr"
        if not (sdir / "intensity.npy").exists():
            dec_hu = decompose(hu, lab, scene.plan)
            vol = moved_volume(dec_hu, scene.T_gt, -1000.0)
            views = [(PENGWIN_INTR, scene.rt_inv[v]) for v in range(len(scene.rt_inv))]
            bridge.write_scene(sdir, vol, views, deepdrr={"spectrum": args.spectrum, "step": args.deepdrr_step, "mode": "linear",
                                                           "use_thresholding": True},
                               scatter={"spr": args.spr, "sigma_px": args.scatter_sigma_mm / PENGWIN_INTR.delx},
                               noise={"photon_count": args.photon_count}, seed=int(rng.integers(2**31)))
            del vol, dec_hu
            bridge.run_deepdrr(sdir, timeout_s=3600)
        o = bridge.read_outputs(sdir)
        info["deepdrr_meta"] = o.get("meta", {})
        I = torch.from_numpy(np.asarray(o["intensity"], dtype=np.float64)).to(DEV)
        ff = o["flat_field"]
        ff = torch.from_numpy(np.asarray(ff, dtype=np.float64)).to(DEV) if np.ndim(ff) > 0 else float(ff)
        return neglog_pyramid(I, ff, sizes), info
    raise ValueError(cond)


def tre_stats(T: torch.Tensor, T_gt: torch.Tensor, q: list[torch.Tensor]) -> list[tuple[float, float]]:
    out = []
    for k in range(len(q)):
        d = pose_tre(T[k], T_gt[k], q[k])
        out.append((float(d.mean()), float(d.max())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m4_registration")
    ap.add_argument("--split", default="calib")
    ap.add_argument("--n-cases", type=int, default=20)
    ap.add_argument("--cases", type=int, nargs="*", default=None, help="explicit case ids (override the split)")
    ap.add_argument("--conditions", nargs="*", default=["inverse_crime", "light_clean", "deepdrr", "light_noisy"])
    ap.add_argument("--ladder-conditions", nargs="*", default=["deepdrr"])
    ap.add_argument("--init-scales", type=float, nargs="*", default=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--sigma-rot-deg", type=float, default=5.0)
    ap.add_argument("--sigma-trans-mm", type=float, default=10.0)
    ap.add_argument("--rot-deg", type=float, nargs=2, default=[0.0, 10.0])
    ap.add_argument("--trans-mm", type=float, nargs=2, default=[0.0, 15.0])
    ap.add_argument("--views", nargs="*", default=["AP", "inlet", "outlet"])
    ap.add_argument("--min-visible-frac", type=float, default=0.5)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--sid", type=float, default=None)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--scales", type=int, nargs="*", default=[32, 64, 128])
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--start-rms-mm", type=float, default=5.0)
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--search-cycles", type=int, default=2)
    ap.add_argument("--search-half-mm", type=float, default=30.0)
    ap.add_argument("--search-step-mm", type=float, default=5.0)
    ap.add_argument("--search-starts", default="alternate", choices=["alternate", "all", "none"])
    ap.add_argument("--trust-trans-mm", type=float, default=20.0)
    ap.add_argument("--trust-rot-deg", type=float, default=30.0)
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
    ap.add_argument("--success-mm", type=float, nargs="*", default=[1.0, 2.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="cache/m4")
    ap.add_argument("--cache-name", default=None, help="measurement cache folder (default: the run name); share it to reuse identical measurements")
    args = ap.parse_args()
    if args.sid is None:
        geo = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))
        args.sid = geo["per_subject_median_of_source_to_pelvis_centroid"]
    split = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))
    candidates = args.cases if args.cases else split[args.split]
    reg_cfg = RegConfig(scales=tuple(args.scales), max_iter=args.max_iter, patience=args.patience, n_starts=args.n_starts,
                        start_rms_mm=args.start_rms_mm, polish=not args.no_polish, search_cycles=args.search_cycles,
                        search_half_mm=args.search_half_mm, search_step_mm=args.search_step_mm,
                        trust_trans_mm=args.trust_trans_mm, trust_rot_deg=args.trust_rot_deg,
                        search_starts=args.search_starts)
    cfg = vars(args) | {"reg_config": reg_cfg.to_dict(), "candidates": candidates}
    out = start_run(args.out, cfg, seed=args.seed)
    run_cache = Path(args.cache) / (args.cache_name or Path(args.out).name)
    views = {n: CLINICAL_VIEWS[n] for n in args.views}
    loss = GMNCC(standardize=True)
    sizes = sorted(set(args.scales))
    rows, cases, n_done = [], {}, 0
    for cid in candidates:
        if n_done >= args.n_cases:
            break
        name = f"pengwin{cid:03d}"
        t_case = time.perf_counter()
        rng = np.random.default_rng([args.seed, cid])
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, views, args.sid, rng, tuple(args.rot_deg), tuple(args.trans_mm),
                                    min_visible_frac=args.min_visible_frac, min_views=args.min_views,
                                    n_targets=args.n_targets, target_seed=args.seed, volume_labels=(mu, lab))
        if scene is None:
            cases[name] = {"skipped": "no moving body visible in enough views"}
            print(f"{name}: skipped", flush=True)
            continue
        del mu
        n_done += 1
        delta, T_init = initial_poses(scene, rng, args.sigma_rot_deg, args.sigma_trans_mm, args.init_scales)
        K = scene.n_bodies
        cases[name] = {"bodies": scene.names, "volumes_cm3": scene.volumes_cm3, "frozen": scene.frozen,
                       "visibility": scene.visibility, "isocenter": scene.isocenter.tolist(),
                       "xi_gt": scene.xi_gt.tolist(), "delta": delta.tolist(), "views": scene.view_names}
        print(f"{name}: K={K} bodies {scene.names} frozen {scene.frozen}", flush=True)
        rt = torch.from_numpy(scene.rt_inv).to(DEV)
        r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(sizes[-1]), device=DEV, backend="triton", supersample=args.supersample)
        r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(sizes[-1]), device=DEV, dtype=torch.float64, backend="torch",
                                supersample=args.supersample) if not args.no_polish else None
        T_gt = torch.from_numpy(scene.T_gt).to(DEV)
        q = [torch.from_numpy(t).to(DEV) for t in scene.targets]
        cache = run_cache / name
        cache.mkdir(parents=True, exist_ok=True)
        for cond in args.conditions:
            t0 = time.perf_counter()
            rng_meas = np.random.default_rng([args.seed, cid, COND_IDS[cond]])  # independent of condition order
            pyr, minfo = measurements(cond, scene, hu, lab, r32, rt, sizes, args, cache, rng_meas)
            t_meas = time.perf_counter() - t0
            cases[name].setdefault("measurement", {})[cond] = {"seconds": t_meas, **minfo}
            scales_here = args.init_scales if cond in args.ladder_conditions else [1.0]
            for s in scales_here:
                T0 = torch.from_numpy(T_init[s]).to(DEV)
                t0 = time.perf_counter()
                T_hat, info = register(r32, PENGWIN_INTR, rt, pyr, T0, loss, reg_cfg, [x for x in q], r_polish=r64)
                t_reg = time.perf_counter() - t0
                init = tre_stats(T0, T_gt, q)
                fin = tre_stats(T_hat, T_gt, q)
                per_start = [tre_stats(Ts.to(DEV), T_gt, q) for Ts in info["start_poses"]]
                adam_best = per_start[info["best_start"]]
                for k in range(K):
                    rows.append({
                        "case": name, "condition": cond, "init_scale": s, "body": k, "body_name": scene.names[k],
                        "volume_cm3": scene.volumes_cm3[k], "K": K,
                        "init_mtre": init[k][0], "adam_mtre": adam_best[k][0], "final_mtre": fin[k][0], "final_maxtre": fin[k][1],
                        "start0_mtre": per_start[0][k][0], "best_start": info["best_start"],
                        "start_used_search": "".join("1" if u else "0" for u in info["start_used_search"]),
                        **{f"start{i}_mtre": ps[k][0] for i, ps in enumerate(per_start)},
                        **{f"start{i}_loss": st["loss"] for i, st in enumerate(info["starts"])},
                        "final_loss": info.get("polish", {}).get("loss", info["starts"][info["best_start"]]["loss"]),
                        "polish_iters": info.get("polish", {}).get("n_iter"), "polish_grad_inf": info.get("polish", {}).get("grad_inf"),
                        "polish_step_mm": info.get("polish", {}).get("step_norm_mm"),
                        "adam_seconds": info["adam_seconds"], "search_seconds": info["search_seconds"],
                        "polish_seconds": info.get("polish", {}).get("seconds"),
                        "reg_seconds": t_reg, "meas_seconds": t_meas,
                    })
                print(f"  {cond} s={s}: init {[round(i[0], 2) for i in init]} -> final {[round(f[0], 3) for f in fin]} mm "
                      f"(best start {info['best_start']}, {t_reg:.1f} s)", flush=True)
            pd.DataFrame(rows).to_csv(out / "per_body.csv", index=False)
            (out / "cases.json").write_text(json.dumps(cases, indent=2, default=float), encoding="utf-8")
        cases[name]["seconds"] = time.perf_counter() - t_case
        del r32, r64, hu, lab, scene
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_body.csv", index=False)
    (out / "cases.json").write_text(json.dumps(cases, indent=2, default=float), encoding="utf-8")
    finish_run(out, summarize(df, args))


def summarize(df: pd.DataFrame, args) -> dict:
    if df.empty:
        return {"n_rows": 0}
    out: dict = {"n_cases": int(df.case.nunique()), "n_bodies": int(df[df.init_scale == 1.0].drop_duplicates(["case", "body"]).shape[0])}
    g1 = df[df.init_scale == 1.0]
    out["gate_init_scale_1"] = {}
    for cond, g in g1.groupby("condition"):
        d = {"n_bodies": len(g), "median_final_mtre": float(g.final_mtre.median()), "mean_final_mtre": float(g.final_mtre.mean()),
             "p90_final_mtre": float(g.final_mtre.quantile(0.9)), "max_final_mtre": float(g.final_mtre.max()),
             "median_init_mtre": float(g.init_mtre.median()), "median_start0_mtre": float(g.start0_mtre.median())}
        for thr in args.success_mm:
            d[f"body_success_{thr}mm"] = float((g.final_mtre < thr).mean())
            d[f"case_success_{thr}mm"] = float(g.groupby("case").final_mtre.max().lt(thr).mean())
            d[f"body_success_single_start_{thr}mm"] = float((g.start0_mtre < thr).mean())
        out["gate_init_scale_1"][cond] = d
    gate = out["gate_init_scale_1"]
    out["pass_noise_free"] = bool(gate.get("light_clean", {}).get("median_final_mtre", np.inf) < 1.0) if "light_clean" in gate else None
    out["pass_deepdrr"] = bool(gate.get("deepdrr", {}).get("median_final_mtre", np.inf) < 2.0) if "deepdrr" in gate else None
    lad = df[df.condition.isin(args.ladder_conditions)]
    out["capture_by_init_scale"] = {}
    for (cond, s), g in lad.groupby(["condition", "init_scale"]):
        out["capture_by_init_scale"][f"{cond}@{s}"] = {
            "n_bodies": len(g), "median_init_mtre": float(g.init_mtre.median()),
            **{f"body_success_{thr}mm": float((g.final_mtre < thr).mean()) for thr in args.success_mm},
            **{f"body_success_single_start_{thr}mm": float((g.start0_mtre < thr).mean()) for thr in args.success_mm},
        }
    edges = [0, 5, 10, 15, 20, 30, 40, 60, np.inf]
    lad = lad.assign(bin=pd.cut(lad.init_mtre, edges, right=False))
    out["capture_by_init_mtre_bin"] = {}
    for (cond, b), g in lad.groupby(["condition", "bin"], observed=True):
        out["capture_by_init_mtre_bin"][f"{cond}@[{b.left},{b.right})"] = {
            "n_bodies": len(g), **{f"body_success_{thr}mm": float((g.final_mtre < thr).mean()) for thr in args.success_mm},
            **{f"body_success_single_start_{thr}mm": float((g.start0_mtre < thr).mean()) for thr in args.success_mm}}
    out["seconds_per_registration_median"] = float(df.drop_duplicates(["case", "condition", "init_scale"]).reg_seconds.median())
    return out


if __name__ == "__main__":
    main()
