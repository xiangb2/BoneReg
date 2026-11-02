"""Data for the method figure (figure 2): image formation, rendered derivatives and the first shots of one logged S1
trajectory, rendered at the trajectory's own logged estimates (no new registration).

Rebuilds the case as experiments/m7_study.py does for S1 (configuration from the S1 run's config.yaml: same scene
draws, measurements and noise), reads the trajectory's per-shot rows (views, logged poses) and renders at 128 px:
  - the AP measurement and the measurement of the second view (identical to S1's: deterministic per view);
  - the multi-body decomposition at the AP estimate: background DRR and one DRR per fragment;
  - the finite-difference Jacobian (6 columns) of one fragment's DRR in the AP view at the AP estimate;
  - fragment footprints at the shot-2 estimate in the second view.
Images are derived from patient CT and go to cache/ only; results/fig_method/summary.json records the case, the
views, the fragment tags and the energy of each Jacobian column (sum of squares).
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
from x1nbv.fisher.jacobian import jacobian_fd
from x1nbv.plan.loop import TrajectoryContext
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
    ap.add_argument("--case", type=int, default=31)
    ap.add_argument("--policy", default="minimax")
    ap.add_argument("--out", default="results/fig_method")
    ap.add_argument("--cache", default="cache/fig_method")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.3)
    args = ap.parse_args()
    c = yaml.safe_load((Path(args.study) / "config.yaml").read_text(encoding="utf-8"))
    cid = args.case
    out = start_run(args.out, vars(args), seed=int(c["seed"]))
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    d = pd.read_csv(Path(args.study) / "per_shot.csv")
    rows = d[(d.case == f"pengwin{cid:03d}") & (d.policy == args.policy)].sort_values("shot")
    if args.policy == "random":
        rows = rows[rows.seed == rows.seed.min()]
    views = [tuple(json.loads(v)) for v in rows.view]
    poses = {int(s): torch.tensor(json.loads(p), dtype=torch.float64, device=DEV) for s, p in zip(rows.shot, rows.poses)}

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
    I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(K, 1, 1)
    prior = PosePrior(I.clone(), torch.from_numpy(scene.pivots).to(DEV), math.radians(c["sigma_rot_deg"]), c["sigma_trans_mm"])
    ctx = TrajectoryContext(r32, r32, PENGWIN_INTR, scene.isocenter, c["sid"], I, torch.from_numpy(scene.T_gt).to(DEV),
                            [torch.from_numpy(t).to(DEV) for t in scene.targets], prior, GMNCC(standardize=True), reg_cfg, meas)
    tag_order = np.argsort(-np.asarray(scene.volumes_cm3))
    big = int(tag_order[0])  # F1, the largest fragment
    rt_ap, rt_v2 = ctx.rt([views[0]]), ctx.rt([views[1]])
    with torch.no_grad():
        bg = r32.render_background(rt_ap)[0, 0].float().cpu().numpy()
        frag_ap = np.stack([r32.render_fragment(k, rt_ap, poses[1][k])[0, 0].float().cpu().numpy() for k in range(K)])
        foot_v2 = np.stack([r32.render_fragment(k, rt_v2, poses[2][k])[0, 0].float().cpu().numpy() for k in range(K)])
    J = jacobian_fd(r32, rt_ap, base=poses[1], bodies=[big])[0, 0].float().cpu().numpy()  # (6, H, W)
    y_ap = meas.pyramid(views[0])[128][0, 0].cpu().numpy()
    y_v2 = meas.pyramid(views[1])[128][0, 0].cpu().numpy()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / f"pengwin{cid:03d}_{args.policy}.npz", background_ap=bg, fragments_ap=frag_ap, jacobian_ap=J,
                        measured_ap=y_ap, measured_v2=y_v2, footprints_v2=foot_v2)
    energy = (J.astype(np.float64) ** 2).sum(axis=(1, 2))
    summary = {"case": f"pengwin{cid:03d}", "policy": args.policy, "views": [list(v) for v in views[:2]],
               "fragments": scene.names, "volumes_cm3": scene.volumes_cm3, "jacobian_fragment": big,
               "jacobian_columns": ["omega_x", "omega_y", "omega_z", "t_x", "t_y", "t_z"],
               "jacobian_column_energy": energy.tolist(),
               "depth_over_inplane_translation_energy": float(energy[4] / max(energy[3], energy[5])),
               "note": "AP beam along world +y (anterior), so t_y is depth in the AP view"}
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
