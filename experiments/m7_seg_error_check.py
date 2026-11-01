"""Size of the model-side segmentation error for study S5, on development cases only (DECISIONS 2026-11-01).

For each development case and boundary-error SD sigma (mm; correlation length --corr-mm): the scene as in the
studies (x1nbv.scene.synth.build_pengwin_scene, same displacement draws), the registration model rebuilt from
the perturbed segmentation (x1nbv.scene.seg_error), and in the three clinical views the noise-free renders
of the true scene and of the model at the true poses (128 px). Reported: Dice of every moving body with its
true region, and the persistent residual's variance relative to the image variance (rel_var, the quantity the
realistic noise is matched on: real DeepFluoro residuals have median rel_var 0.146, results/m7_real_residuals),
over the whole image and inside the moving fragments' footprint. No registration is run: this sizes the
perturbation; it does not look at any outcome.

Writes results/m7_seg_error_check/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.m4_registration import load_hu_mu
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.fragments import decompose
from x1nbv.scene.seg_error import perturb_segmentation
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene

DEV = "cuda"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m7_seg_error_check")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--corr-mm", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    split = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))
    sid = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))["per_subject_median_of_source_to_pelvis_centroid"]
    intr = PENGWIN_INTR.resized(128)
    res: dict = {}
    for cid in split["dev"]:
        hu, mu, lab = load_hu_mu(cid)
        scene = build_pengwin_scene(cid, CLINICAL_VIEWS, sid, np.random.default_rng([args.seed, cid]), volume_labels=(mu, lab))
        if scene is None:
            continue
        rt = torch.from_numpy(scene.rt_inv).to(DEV)
        T = torch.from_numpy(scene.T_gt).to(DEV)
        r_true = MultiBodyRenderer(scene.dec, intr, device=DEV, backend="triton", supersample=2)
        with torch.no_grad():
            x_true = r_true(rt, T)[:, 0].double()
            fp = torch.stack([r_true.render_fragment(k, rt, T[k])[:, 0] for k in range(scene.n_bodies)]).amax(0) > 1e-3
        del r_true
        case: dict = {"K": scene.n_bodies, "volumes_cm3": scene.volumes_cm3, "sigmas": {}}
        for sg in args.sigmas:
            lab_m, stats = perturb_segmentation(lab, scene.plan, mu.spacing, sg, args.corr_mm, np.random.default_rng([args.seed, cid, 7]))
            dec_m = decompose(mu, lab_m, scene.plan, soft_value=scene.dec.soft_value)
            r_m = MultiBodyRenderer(dec_m, intr, device=DEV, backend="triton", supersample=2)
            with torch.no_grad():
                x_m = r_m(rt, T)[:, 0].double()
            del r_m, dec_m
            d = x_m - x_true
            rv = (d.var(dim=(-2, -1)) / x_true.var(dim=(-2, -1))).tolist()
            rv_fp = [float(d[v][fp[v]].var() / x_true[v][fp[v]].var()) if fp[v].sum() > 10 else None for v in range(d.shape[0])]
            case["sigmas"][str(sg)] = {"dice": {n: round(s["dice"], 4) for n, s in stats.items()},
                                       "volume_ratio": {n: round(s["volume_ratio"], 4) for n, s in stats.items()},
                                       "rel_var_image": rv, "rel_var_footprint": rv_fp}
            print(f"case {cid} sigma {sg}: dice {[round(s['dice'], 3) for s in stats.values()]} rel_var {np.round(rv, 4).tolist()} "
                  f"footprint {np.round([v for v in rv_fp if v is not None], 4).tolist()}", flush=True)
            torch.cuda.empty_cache()
        res[str(cid)] = case
        del hu, mu, lab, scene
        torch.cuda.empty_cache()
    agg = {}
    for sg in args.sigmas:
        dice = [v for c in res.values() for v in c["sigmas"][str(sg)]["dice"].values()]
        rv = [v for c in res.values() for v in c["sigmas"][str(sg)]["rel_var_image"]]
        rf = [v for c in res.values() for v in c["sigmas"][str(sg)]["rel_var_footprint"] if v is not None]
        agg[str(sg)] = {"dice_median": float(np.median(dice)), "dice_p10": float(np.quantile(dice, 0.1)),
                        "rel_var_image_median": float(np.median(rv)), "rel_var_footprint_median": float(np.median(rf))}
    finish_run(out, {"cases": res, "aggregate": agg, "real_rel_var_median": 0.146})
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
