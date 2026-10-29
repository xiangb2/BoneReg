"""How much does the choice of the second view matter? (M6 diagnostic, dev cases.)

For each case: register the AP shot (MAP, as in the planning loop; light simulator), compute the
calibrated posterior, and for every remaining candidate of the 361-view grid the predicted posterior
if it were the second view (x1nbv.plan.info). Per candidate: the predicted worst-body RMS TRE (the
minimax criterion) and the predicted worst-body 95% mTRE bound (sampling, unit alpha; the bound
scales with sqrt(alpha)). Reported per case and calibration alpha (synthetic light simulator, DeepDRR,
real DeepFluoro; data-term scaling): the fraction of second views that would certify at 1 and 2 mm,
the best / median / worst bound, where the fixed protocol's inlet view and the minimax choice rank.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.m4_registration import load_hu_mu, moved_volume
from x1nbv.fisher.predict import tre_bounds
from x1nbv.plan.candidates import candidate_rt_inv, grid_angles, view_angle_deg
from x1nbv.plan.info import body_rms, candidate_hessians, posterior_state, predicted_covariances
from x1nbv.plan.measure import LightMeasurement
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig, register
from x1nbv.render.measure_sim import LightSimConfig
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = torch.device("cuda")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m6_view_landscape")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n-cases", type=int, default=5)
    ap.add_argument("--n-mc", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.85)
    sid = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))["per_subject_median_of_source_to_pelvis_centroid"]
    m5 = json.loads(Path("results/m5_analysis/summary.json").read_text(encoding="utf-8"))
    real = json.loads(Path("results/m5_deepfluoro_analysis/summary.json").read_text(encoding="utf-8"))
    alphas = {"light": m5["light_noisy"]["map_spectral"]["alpha_all"], "deepdrr": m5["deepdrr"]["map_spectral"]["alpha_all"],
              "real": real["m5_deepfluoro"]["map_spectral"]["alpha_all"]}
    cases = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))[args.split][: args.n_cases]
    out = start_run(args.out, vars(args) | {"alphas": alphas, "cases": cases}, seed=args.seed)
    light = LightSimConfig(n0=1e4, spr=0.5, scatter_sigma_mm=50.0, detector_blur_px=0.5, electronic_sigma=2.0, noise=True,
                           gain=(0.5, 2.0), offset=(-1.0, 1.0), gamma=(0.9, 1.1))
    loss, reg_cfg = GMNCC(standardize=True), RegConfig(n_starts=2)
    grid = [v for v in grid_angles() if v != (0.0, 0.0)]
    inlet = grid.index(CLINICAL_VIEWS["inlet"])
    summary: dict = {"alphas": alphas}
    for cid in cases:
        name = f"pengwin{cid:03d}"
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, sid, np.random.default_rng([args.seed, cid]), volume_labels=(mu, lab))
        del hu, mu, lab
        K = scene.n_bodies
        meas = LightMeasurement(moved_volume(scene.dec, scene.T_gt, 0.0), PENGWIN_INTR, scene.isocenter, sid, light,
                                list(reg_cfg.scales), seed=args.seed * 1000 + cid, device=DEV)
        r32 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, backend="triton", supersample=2)
        r64 = MultiBodyRenderer(scene.dec, PENGWIN_INTR.resized(128), device=DEV, dtype=torch.float64, backend="torch", supersample=2)
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
        prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(5), 10.0)
        q = [torch.from_numpy(t).to(DEV) for t in scene.targets]
        pyr = {s: v.to(DEV) for s, v in meas.pyramid((0.0, 0.0)).items()}
        rt = torch.from_numpy(candidate_rt_inv([(0.0, 0.0)], scene.isocenter, sid)).to(DEV)
        T, info = register(r32, PENGWIN_INTR, rt, pyr, I, loss, reg_cfg, q, r_polish=r64, prior=prior)
        with torch.no_grad():
            x = r64(rt, T)[:, 0]
        res = {}
        for an, a in alphas.items():
            st = posterior_state(r32, x, pyr[128][:, 0], rt, T, loss, prior, info["polish"]["tau"], a, q)
            if an == "light":
                Hv = candidate_hessians(r32, torch.from_numpy(candidate_rt_inv(grid, scene.isocenter, sid)).to(DEV), T, loss, st.rel_var)
            S = predicted_covariances(st, Hv)
            crit = body_rms(S, st.M).max(-1).values.cpu().numpy()
            gen = torch.Generator().manual_seed(args.seed)
            bounds = np.array([tre_bounds(S[n], st.targets, st.pivots, n_mc=args.n_mc, generator=gen)["case_bound"] for n in range(S.shape[0])])
            best = int(np.argmin(crit))
            res[an] = {"alpha": a, "frac_certify_2mm": float((bounds <= 2.0).mean()), "frac_certify_1mm": float((bounds <= 1.0).mean()),
                       "bound_best_median_worst": [float(bounds.min()), float(np.median(bounds)), float(bounds.max())],
                       "minimax_choice": grid[best], "minimax_choice_bound": float(bounds[best]),
                       "minimax_choice_angle_from_AP": view_angle_deg(grid[best], (0.0, 0.0)),
                       "inlet_bound": float(bounds[inlet]), "inlet_rank_fraction": float((bounds < bounds[inlet]).mean()),
                       "after_AP_only_case_bound": tre_bounds(st.covariance(), st.targets, st.pivots, n_mc=args.n_mc, generator=gen)["case_bound"]}
        summary[name] = {"K": K, "bodies": scene.names, "volumes_cm3": scene.volumes_cm3, **res}
        print(name, json.dumps({an: {k: v for k, v in r.items() if k in ("frac_certify_2mm", "frac_certify_1mm", "bound_best_median_worst", "inlet_bound")}
                                for an, r in res.items()}), flush=True)
        del r32, r64, meas
        torch.cuda.empty_cache()
    finish_run(out, summary)


if __name__ == "__main__":
    main()
