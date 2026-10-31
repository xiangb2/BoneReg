"""Wrong-basin failures in the planner studies: optimizer path or estimator? (exploratory, after the oracle ablation)

The oracle-start ablation (results/m7_oracle) registered every shot starting at the ground truth, yet as many
body registrations ended > 5 mm off as with the deployable starts (results/m7_s1). This script asks, per failing
registration, whether the registration's own objective prefers the wrong pose. For registrations of a planner study
whose worst body ends > --fail-mm from the truth at shot >= --min-shot, it rebuilds the identical scene and
measurement from the study's config.yaml (deterministic per case and view), and scores with the registration's
polished MAP objective (float64 renderer, the logged tempered tau, the study's prior)
    O(T) = sum_v (1 - gmNCC_v(render(T), y_v)) / tau + prior.neg_log(T)
three poses: the logged estimate T_hat, the truth T_gt, and the local optimum of the true basin (the pipeline's
own last stage: 128 px Adam with the study's 128 px step sizes and trust radii, MAP, tempered, then its MAP polish;
started at T_gt, one start, no search). O(true basin) < O(T_hat) means a better basin exists that the pipeline left
or missed (an optimization failure; under the oracle start it was left from the truth); otherwise the data and prior
prefer the wrong pose (an estimator failure, which no optimizer can fix). Per failing body k the objective is also
evaluated with only body k moved to its true-basin pose (attribution), as in `m7_failure_diagnostic.py`.

Each distinct (case, acquired views) registration is diagnosed once (shots are shared by policies through the path
cache); up to --per-case registrations per case and study are drawn at random (seeded).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.m4_registration import load_hu_mu, moved_volume, tre_stats
from x1nbv.plan.candidates import candidate_rt_inv
from x1nbv.plan.measure import LightMeasurement
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig, register
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.render.realistic_noise import NoisyMeasurement, RealisticNoise
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = torch.device("cuda")
f64 = torch.float64


def objective(r64, rt, T, y, loss, tau, prior) -> tuple[float, float, float]:
    with torch.no_grad():
        x = r64(rt, T)
        data = float((1.0 - loss(x, y.to(x))).sum())
        pr = float(prior.neg_log(T))
    return data / tau + pr, data, pr


def failing_registrations(study: Path, fail_mm: float, min_shot: int, cases: list[str] | None, per_case: int,
                          rng: np.random.Generator) -> pd.DataFrame:
    d = pd.read_csv(study / "per_shot.csv")
    d = d[(d.shot >= min_shot) & (d.true_max > fail_mm)]
    if cases is not None:
        d = d[d.case.isin(cases)]
    d = d.drop_duplicates(["case", "views"]).reset_index(drop=True)
    pick = []
    for _, g in d.groupby("case", sort=True):
        idx = g.index.to_numpy()
        pick.extend(sorted(rng.choice(idx, size=min(per_case, len(idx)), replace=False).tolist()))
    return d.loc[pick].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", nargs="+", default=["results/m7_oracle", "results/m7_s1"])
    ap.add_argument("--out", default="results/m7_oracle_failure_diagnostic")
    ap.add_argument("--fail-mm", type=float, default=5.0)
    ap.add_argument("--min-shot", type=int, default=2, help="shot 1 (one view) is prior-dominated in depth")
    ap.add_argument("--per-case", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.85)
    studies = [Path(s) for s in args.studies]
    cfgs = {s.name: yaml.safe_load((s / "config.yaml").read_text(encoding="utf-8")) for s in studies}
    oracle_cases = None
    for s in studies:  # restrict every study to the cases of the first (the oracle's 30)
        cases = sorted(pd.read_csv(s / "per_shot.csv").case.unique())
        oracle_cases = cases if oracle_cases is None else oracle_cases
    rng = np.random.default_rng(args.seed)
    todo = pd.concat([failing_registrations(s, args.fail_mm, args.min_shot, oracle_cases, args.per_case, rng).assign(study=s.name)
                      for s in studies], ignore_index=True)
    out = start_run(args.out, vars(args) | {"n_registrations": len(todo),
                                            "study_commits": {s.name: json.loads((s / "meta.json").read_text(encoding="utf-8")).get("commit")
                                                              for s in studies}}, seed=args.seed)
    keys = ("seed", "sid", "n_targets", "noise_amplitude", "residuals", "light", "reg_config", "sigma_rot_deg", "sigma_trans_mm")
    c0 = cfgs[studies[0].name]
    for s in studies[1:]:  # the scenes and measurements must be identical across the studies
        for k in keys:
            if k != "reg_config" and json.dumps(cfgs[s.name][k], sort_keys=True) != json.dumps(c0[k], sort_keys=True):
                raise ValueError(f"{s.name} differs from {studies[0].name} in {k}")
    c = c0
    seed = int(c["seed"])
    rc = c["reg_config"]
    reg_cfg = RegConfig(**{**rc, "scales": tuple(rc["scales"])})
    ls = reg_cfg.scales[0] / 128.0  # the pipeline's lr / trust scale at 128 px
    local_cfg = replace(reg_cfg, scales=(128,), n_starts=1, search_cycles=0, search_starts="none", body_hop=False,
                        lr_rot=reg_cfg.lr_rot * ls, lr_trans=reg_cfg.lr_trans * ls,
                        trust_trans_mm=reg_cfg.trust_trans_mm * ls, trust_rot_deg=reg_cfg.trust_rot_deg * ls)
    light = LightSimConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in c["light"].items()})
    noise = RealisticNoise.from_summary(c["residuals"], c["noise_amplitude"])
    loss = GMNCC(standardize=True)
    regs, rows = [], []
    for name, g in todo.groupby("case", sort=True):
        cid = int(name.replace("pengwin", ""))
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, c["sid"], np.random.default_rng([seed, cid]), n_targets=c["n_targets"],
                                    target_seed=seed, volume_labels=(mu, lab))
        del hu, mu, lab
        K = scene.n_bodies
        moved = moved_volume(scene.dec, scene.T_gt, 0.0)
        meas = NoisyMeasurement(LightMeasurement(moved, PENGWIN_INTR, scene.isocenter, c["sid"], light, list(reg_cfg.scales),
                                                 seed=seed * 1000 + cid, device=DEV), noise, seed=seed * 1000 + cid)
        del moved
        r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, backend="triton", supersample=2)
        r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, dtype=f64, backend="torch", supersample=2)
        I = torch.eye(4, dtype=f64, device=DEV).repeat(K, 1, 1)
        prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(c["sigma_rot_deg"]), c["sigma_trans_mm"])
        T_gt = torch.from_numpy(scene.T_gt).to(DEV)
        q = [torch.from_numpy(t).to(DEV) for t in scene.targets]
        for _, row in g.iterrows():
            views = [tuple(v) for v in json.loads(row.views)]
            y = torch.cat([meas.pyramid(v)[128] for v in views]).to(DEV)
            rt = torch.from_numpy(candidate_rt_inv(views, scene.isocenter, c["sid"])).to(DEV)
            T_hat = torch.tensor(json.loads(row.poses), dtype=f64, device=DEV)
            tau = float(row.tau)
            r32.set_intrinsics(PENGWIN_INTR.resized(128))
            T_loc, _ = register(r32, PENGWIN_INTR, rt, {128: y}, T_gt.clone(), loss, local_cfg, q, r_polish=r64, prior=prior)
            o_hat, d_hat, p_hat = objective(r64, rt, T_hat, y, loss, tau, prior)
            o_loc, d_loc, p_loc = objective(r64, rt, T_loc, y, loss, tau, prior)
            o_gt, d_gt, p_gt = objective(r64, rt, T_gt, y, loss, tau, prior)
            e_hat, e_loc = tre_stats(T_hat, T_gt, q), tre_stats(T_loc, T_gt, q)
            logged = json.loads(row.true_mtre)
            if max(abs(a[0] - b) for a, b in zip(e_hat, logged)) > 1e-2:  # the rebuilt scene must reproduce the logged errors
                # (logged poses are rounded to 1e-6, which moves the mTRE by up to ~1e-3 mm)
                raise RuntimeError(f"{name} {views}: rebuilt TRE {[e[0] for e in e_hat]} != logged {logged}")
            regs.append({"study": row.study, "case": name, "K": K, "shot": int(row.shot), "views": row.views, "tau": tau,
                         "O_hat": o_hat, "O_true_basin": o_loc, "O_truth": o_gt,
                         "data_hat": d_hat, "data_true_basin": d_loc, "data_truth": d_gt,
                         "prior_hat": p_hat, "prior_true_basin": p_loc, "prior_truth": p_gt,
                         "kind": "optimization" if o_loc < o_hat else "estimator",
                         "data_prefers_estimate": d_hat < d_loc,
                         # calibrated objective (the ambiguity check's): data / (alpha tau_est) + prior, tau_est = tau / temper
                         "dO_calibrated": (d_loc - d_hat) / (c["alpha"] * tau / reg_cfg.temper) + (p_loc - p_hat),
                         "worst_hat": max(e[0] for e in e_hat), "worst_true_basin": max(e[0] for e in e_loc),
                         "certified": bool(row.certified), "flagged": row.flagged})
            for k in range(K):
                if e_hat[k][0] <= args.fail_mm:
                    continue
                T_mix = T_hat.clone()
                T_mix[k] = T_loc[k]
                o_mix, d_mix, p_mix = objective(r64, rt, T_mix, y, loss, tau, prior)
                rows.append({"study": row.study, "case": name, "shot": int(row.shot), "views": row.views, "body": k,
                             "body_name": scene.names[k], "volume_cm3": scene.volumes_cm3[k], "mtre_hat": e_hat[k][0],
                             "mtre_true_basin": e_loc[k][0], "dO_swap": o_mix - o_hat, "dData_swap_over_tau": (d_mix - d_hat) / tau,
                             "dPrior_swap": p_mix - p_hat, "maha_hat": float(prior.mahalanobis(T_hat)[k]),
                             "maha_true": float(prior.mahalanobis(T_gt)[k])})
            r = regs[-1]
            print(f"{row.study} {name} shot {r['shot']}: O_hat {o_hat:.3f} O_true_basin {o_loc:.3f} O_truth {o_gt:.3f} -> {r['kind']}; "
                  f"worst {r['worst_hat']:.2f} vs {r['worst_true_basin']:.2f} mm", flush=True)
            torch.cuda.empty_cache()
            pd.DataFrame(regs).to_csv(out / "per_registration.csv", index=False)
            pd.DataFrame(rows).to_csv(out / "per_body.csv", index=False)
        del r32, r64, meas
        torch.cuda.empty_cache()
    R, B = pd.DataFrame(regs), pd.DataFrame(rows)
    summary = {"n_registrations": len(R), "fail_mm": args.fail_mm, "min_shot": args.min_shot}
    for st, g in R.groupby("study"):
        b = B[B.study == st]
        summary[st] = {"n_registrations": len(g), "kind_counts": g.kind.value_counts().to_dict(),
                       "optimization_share": float((g.kind == "optimization").mean()),
                       "truth_beats_estimate": int((g.O_truth < g.O_hat).sum()),
                       "true_basin_worst_mtre_median": float(g.worst_true_basin.median()),
                       "true_basin_worst_below_2mm": float((g.worst_true_basin <= 2.0).mean()),
                       "dO_median": float((g.O_true_basin - g.O_hat).median()),
                       "estimator_data_prefers_estimate": int((g.data_prefers_estimate & (g.kind == "estimator")).sum()),
                       "estimator_within_ln20_calibrated": int(((g.kind == "estimator") & (g.dO_calibrated < math.log(20))).sum()),
                       "certified_failures": int(g.certified.sum()),
                       "certified_optimization": int((g.certified & (g.kind == "optimization")).sum()),
                       "n_failing_bodies": len(b), "bodies_swap_improves": int((b.dO_swap < 0).sum()) if len(b) else 0,
                       "failing_body_volume_median": float(b.volume_cm3.median()) if len(b) else None}
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
