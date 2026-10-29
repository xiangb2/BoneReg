"""Residual statistics of real-image registrations (DeepFluoro Protocol B), for realistic synthetic noise.

Registers DeepFluoro view sets exactly as experiments/m5_deepfluoro.py (Protocol B: hemipelves free,
sacrum + vertebrae static, femurs at their per-view ground-truth poses, MAP from a prior draw about
the truth) and, at each estimate and for each view, takes the residual r = (y - b)/a - x (DRR units,
x1nbv.fisher.predict.residual_fit) at the working resolution (128 px). Saved per view: the residual's
autocovariance relative to the render's variance, c(D) / var(x) with c the biased autocovariance
(zero-padded FFT), radially averaged over integer lags 0..`max_lag` px. Its mean over views is the
template for `x1nbv.render.realistic_noise` (the noise that makes synthetic residuals look like real
ones). Only these profiles (statistics, not images) are written.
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

from experiments.m5_deepfluoro import ANCHOR, BODIES, view_sets
from x1nbv.fisher.jacobian import body_poses
from x1nbv.fisher.predict import residual_fit
from x1nbv.io import deepfluoro_h5 as dfh
from x1nbv.io import deepfluoro_xvr as dfx
from x1nbv.reg.losses import GMNCC
from x1nbv.reg.prior import PosePrior
from x1nbv.reg.register import RegConfig, register
from x1nbv.render.measure_sim import area_downsample
from x1nbv.render.multibody import FixedExtrasRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.cases import deepfluoro_case
from x1nbv.scene.fragments import decompose, explicit_body_plan
from x1nbv.scene.targets import surface_points

DEV = torch.device("cuda")


def radial_autocov(r: torch.Tensor, max_lag: int) -> np.ndarray:
    """Radially averaged biased autocovariance of a (H, W) field at integer lags 0..max_lag."""
    r = r.double() - r.double().mean()
    H, W = r.shape
    F = torch.fft.rfft2(r, s=(2 * H, 2 * W))
    ac = torch.fft.fftshift(torch.fft.irfft2(F * F.conj(), s=(2 * H, 2 * W))) / (H * W)
    dy = torch.arange(-H, H, device=r.device, dtype=torch.float64)[:, None]
    dx = torch.arange(-W, W, device=r.device, dtype=torch.float64)[None]
    rad = torch.sqrt(dy * dy + dx * dx).round().long().flatten()
    keep = rad <= max_lag
    s = torch.zeros(max_lag + 1, dtype=torch.float64, device=r.device).index_add_(0, rad[keep], ac.flatten()[keep])
    n = torch.bincount(rad[keep], minlength=max_lag + 1).double()
    return (s / n).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m7_real_residuals")
    ap.add_argument("--subjects", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--n-pairs", type=int, default=6)
    ap.add_argument("--n-triples", type=int, default=4)
    ap.add_argument("--min-sep", type=float, default=15.0)
    ap.add_argument("--max-sep", type=float, default=45.0)
    ap.add_argument("--sets-per-subject", type=int, default=4, help="first n_pairs pairs then triples: take sets 0,1 and the first two triples")
    ap.add_argument("--max-lag", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.85)
    out = start_run(args.out, vars(args), seed=args.seed)
    reg_cfg, loss, sizes = RegConfig(), GMNCC(standardize=True), [32, 64, 128]
    h5 = dfh.open_h5()
    rows = []
    for sid in args.subjects:
        subj = dfx.load_subject(sid)
        M = dfh.lps_to_world(h5, subj)
        vol, lab = deepfluoro_case(sid)
        dec = decompose(vol, lab, explicit_body_plan(BODIES, static_labels=ANCHOR))
        good = [v for v in subj.view_ids if v not in dfx.QUESTIONABLE.get(sid, set())]
        metas = {v: torch.load(subj.root / "xrays" / f"{v:03d}.pt", weights_only=True) for v in good}
        rts = {v: dfx.xvr_pose_to_rt_inv(m["pose"], subj.center) for v, m in metas.items()}
        intr = dfx.xvr_intrinsics_to_ours(metas[good[0]]["intrinsics"])
        sets, _ = view_sets(sid, rts, args, np.random.default_rng([args.seed, sid]))
        pick = sets[:2] + sets[args.n_pairs : args.n_pairs + 2] if len(sets) > args.n_pairs else sets[: args.sets_per_subject]
        r32 = FixedExtrasRenderer(dec, intr.resized(128), n_free=2, device=DEV, backend="triton", supersample=2)
        r64 = FixedExtrasRenderer(dec, intr.resized(128), n_free=2, device=DEV, dtype=torch.float64, backend="torch", supersample=2)
        q = [torch.from_numpy(surface_points(f.mask, 300, seed=args.seed)).to(DEV) for f in dec.fragments[:2]]
        I = torch.eye(4, dtype=torch.float64, device=DEV).repeat(2, 1, 1)
        for vs in pick:
            i_set = sets.index(vs)
            rt = torch.stack([rts[v] for v in vs]).to(DEV)
            imgs = [subj.view(v, mode="xvr", load_masks=False).image[0, 0].to(DEV, torch.float64) for v in vs]
            pyr = {s: torch.stack([area_downsample(im, s) for im in imgs])[:, None] for s in sizes}
            fem = torch.stack([torch.stack([dfh.body_displacement(dfh.load_h5_view(h5, sid, v), M, side) for v in vs])
                               for side in ("left", "right")]).to(DEV)
            r32.fixed_poses, r64.fixed_poses = fem, fem
            rng = np.random.default_rng([args.seed, sid, i_set])  # same start draw as m5_deepfluoro
            z = rng.standard_normal((2, 6)) * np.array([math.radians(5)] * 3 + [10.0] * 3)
            with torch.no_grad():
                T0 = body_poses(r32, torch.from_numpy(z).to(DEV), I)
            prior = PosePrior(T0.clone(), r32.pivots.clone(), math.radians(5), 10.0)
            r32.set_intrinsics(intr.resized(128))
            T, info = register(r32, intr, rt, pyr, T0, loss, reg_cfg, q, r_polish=r64, prior=prior)
            with torch.no_grad():
                x = r64(rt, T)[:, 0]
            res, _, _ = residual_fit(x, pyr[128][:, 0])
            for j, v in enumerate(vs):
                c = radial_autocov(res[j], args.max_lag) / float(x[j].var(correction=0))
                rows.append({"subject": sid, "set": i_set, "view": int(v), "n_views": len(vs), "rel_var": float(c[0]),
                             **{f"c{L}": float(c[L]) for L in range(args.max_lag + 1)}})
            print(f"subject{sid:02d} set {i_set} views {vs}: rel_var {[round(r['rel_var'], 4) for r in rows[-len(vs):]]}", flush=True)
            torch.cuda.empty_cache()
        del r32, r64, vol, lab, dec
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_view.csv", index=False)
    cols = [f"c{L}" for L in range(args.max_lag + 1)]
    mean = df[cols].mean().to_numpy()
    corr = mean / mean[0]
    half = int(np.argmax(corr < 0.5)) if (corr < 0.5).any() else None
    summary = {"n_views": len(df), "rel_var_median": float(df.rel_var.median()), "rel_var_mean": float(df.rel_var.mean()),
               "rel_var_p10_p90": [float(df.rel_var.quantile(0.1)), float(df.rel_var.quantile(0.9))],
               "mean_relative_autocov": mean.tolist(), "correlation_half_lag_px": half,
               "correlation_at_lag": {str(L): float(corr[L]) for L in (1, 2, 4, 8, 16, 32, 64)}}
    finish_run(out, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "mean_relative_autocov"}, indent=1))


if __name__ == "__main__":
    main()
