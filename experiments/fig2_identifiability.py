"""Data for paper figure 2 (brief 9): identifiability after the AP shot and the predicted value of every
candidate second view, for one S1 test case (default: the first test case in split order).

Rebuilds the case exactly as experiments/m7_study.py does for S1 (configuration read from the S1 run's
config.yaml: same scene draws, measurements, noise, registration, alpha), registers the AP shot (as S1's
shot 1; the estimate can differ in the last digits across GPUs), then for all 361 candidates computes the
predicted posterior (x1nbv.plan.info) and per fragment the predicted RMS TRE and 95% bound. Writes
candidates.csv (orbital, angular, per-fragment predicted RMS, worst-fragment RMS and 95% bound),
fragments.csv (volume, true and predicted error after AP; predicted error after minimax's, the fixed
protocol's and max-angle's second view), and summary.json; the AP measurement (an image derived from
patient CT) goes to cache/ only.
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

from experiments.m4_registration import load_hu_mu, moved_volume
from x1nbv.fisher.predict import tre_bounds
from x1nbv.plan.candidates import FIXED_PROTOCOL, grid_angles, view_angle_deg
from x1nbv.plan.info import body_rms, criteria, predicted_covariances
from x1nbv.plan.loop import LoopConfig, TrajectoryContext, all_candidate_hessians, evaluate_shot
from x1nbv.plan.measure import LightMeasurement
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.render.realistic_noise import NoisyMeasurement, RealisticNoise
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = torch.device("cuda")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="results/m7_s1")
    ap.add_argument("--case", type=int, default=None, help="PENGWIN id (default: the study's first case)")
    ap.add_argument("--out", default="results/fig2_identifiability")
    ap.add_argument("--n-mc", type=int, default=2000)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.3)
    args = ap.parse_args()
    c = yaml.safe_load((Path(args.study) / "config.yaml").read_text(encoding="utf-8"))
    cid = args.case if args.case is not None else int(c["case_list"][0])
    out = start_run(args.out, {**vars(args), "case": cid}, seed=int(c["seed"]))
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    rc = c["reg_config"]
    reg_cfg = RegConfig(**{**rc, "scales": tuple(rc["scales"])})
    light = LightSimConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in c["light"].items()})
    noise = RealisticNoise.from_summary(c["residuals"], c["noise_amplitude"])
    seed = int(c["seed"])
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
    r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
    prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(c["sigma_rot_deg"]), c["sigma_trans_mm"])
    loss = GMNCC(standardize=True)
    ctx = TrajectoryContext(r32, r64, PENGWIN_INTR, scene.isocenter, c["sid"], I, torch.from_numpy(scene.T_gt).to(DEV),
                            [torch.from_numpy(t).to(DEV) for t in scene.targets], prior, loss, reg_cfg, meas)
    cfg = LoopConfig(budget=c["budget"], threshold_mm=c["threshold_mm"], maha_threshold=c["maha_threshold"], alpha=c["alpha"],
                     n_mc=args.n_mc, ambiguity_nats=c["ambiguity_nats"], restart_from_prior=c["restart_from_prior"],
                     candidates=grid_angles(), mc_seed=seed)
    res = evaluate_shot(ctx, cfg, [(0.0, 0.0)], ctx.T_start.clone(), {})
    cands = [v for v in cfg.candidates if v != (0.0, 0.0)]
    idx = [i for i, v in enumerate(cfg.candidates) if v != (0.0, 0.0)]
    Hall = all_candidate_hessians(ctx, cfg, res)[torch.as_tensor(idx, device=DEV)]
    Sig = predicted_covariances(res.state, Hall)
    rms = body_rms(Sig, res.state.M).cpu().numpy()  # (N, K)
    crit = criteria(Sig, res.state, Hall)
    bounds = []
    for n in range(len(cands)):
        g = torch.Generator().manual_seed(n)
        b = tre_bounds(Sig[n, : 6 * K, : 6 * K], res.state.targets, res.state.pivots, n_mc=args.n_mc, generator=g)
        bounds.append((b["bound"], b["case_bound"]))
    cand = pd.DataFrame({"orbital": [v[0] for v in cands], "angular": [v[1] for v in cands],
                         "worst_rms": rms.max(1), "case_bound": [b[1] for b in bounds],
                         **{f"rms_{k}": rms[:, k] for k in range(K)}, **{f"bound_{k}": [b[0][k] for b in bounds] for k in range(K)}})
    cand.to_csv(out / "candidates.csv", index=False)
    choice = {"minimax": cands[int(torch.argmin(crit["minimax"]))], "fixed": tuple(FIXED_PROTOCOL[1][1]),
              "max_angle": cands[int(np.argmax([view_angle_deg(v, (0.0, 0.0)) for v in cands]))],
              "dopt": cands[int(torch.argmin(crit["dopt"]))], "aopt": cands[int(torch.argmin(crit["aopt"]))]}
    pos = {v: i for i, v in enumerate(cands)}
    frag = pd.DataFrame({"fragment": scene.names, "volume_cm3": scene.volumes_cm3, "true_after_ap": res.row["true_mtre"],
                         "bound_after_ap": res.row["bound"], "rms_after_ap": res.row["pred_rms"],
                         **{f"bound_after_{p}": [bounds[pos[v]][0][k] for k in range(K)] for p, v in choice.items()}})
    frag.to_csv(out / "fragments.csv", index=False)
    cache = Path("cache/fig2_identifiability")
    cache.mkdir(parents=True, exist_ok=True)
    y = meas.pyramid((0.0, 0.0))[128][0, 0].cpu().numpy()
    np.save(cache / f"pengwin{cid:03d}_ap_measured.npy", y)
    with torch.no_grad():
        foot = [r32.render_fragment(k, ctx.rt([(0.0, 0.0)]), res.T[k])[0, 0].float().cpu().numpy() for k in range(K)]
    np.save(cache / f"pengwin{cid:03d}_ap_footprints.npy", np.stack(foot))
    summary = {"case": f"pengwin{cid:03d}", "K": K, "fragments": scene.names, "volumes_cm3": scene.volumes_cm3,
               "choices": {p: list(v) for p, v in choice.items()},
               "case_bound_after_ap": res.row["case_bound"], "true_max_after_ap": res.row["true_max"],
               "case_bound_after": {p: bounds[pos[v]][1] for p, v in choice.items()},
               "fraction_of_candidates_certifying_2mm": float((cand.case_bound <= 2.0).mean()),
               "rank_of_fixed_inlet": int((cand.case_bound < bounds[pos[choice["fixed"]]][1]).sum()) + 1}
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
