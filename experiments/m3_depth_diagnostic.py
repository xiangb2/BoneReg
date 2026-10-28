"""M3 follow-up to check (e): why a second view adds little depth information for some bodies.

The logged gate (results/m3_fisher_checks) found that a second view 20-40 deg from the frontal one
raised each body's weakest translation eigenvalue >= 10x for all PENGWIN bodies but only 2.9-5.8x
for two DeepFluoro femurs (specimens 04, 05). Two candidate causes, separated here with the frontal
view fixed:
- truncation: the real second view shows only part of the femur. Scenario `wide` doubles the
  detector extent (same pixel size), so no view cuts the bodies off.
- rotation axis: a view rotated about the left-right axis mixes depth with the body's long
  (superior-inferior) axis, along which an elongated bone carries little in-plane information;
  a rotation about the superior-inferior axis mixes depth with left-right. Scenarios rotate the
  frontal camera by +-30 deg about world S-I (z) and L-R (x) through the point of the frontal
  central ray closest to the moving bodies' mean centroid, on the wide detector.
For PENGWIN: the gate pair (AP, LAO 30) and (AP, cranial 30), on the gate and wide detectors.
Metrics as in the gate: per body, Schur complement of the translation block (tracked camera,
profiled Gaussian model and gmNCC Hessian), eigenvalue ratio, gain lam_min(2 views)/lam_min(1 view);
plus the fraction of each body's projected signal that falls on the real detector, the weakest
direction after two views, and each body's long axis.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from experiments.m3_fisher_checks import PENGWIN_INTR, deepfluoro_views, q
from x1nbv.fisher.fisher import flat, gmncc_hessian, profiled_information, schur_complement
from x1nbv.fisher.jacobian import current_pivots, jacobian_fd
from x1nbv.io import deepfluoro_xvr as dfx
from x1nbv.reg.losses import GMNCC
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.cases import bone_centroid, deepfluoro_case, pengwin_case
from x1nbv.scene.fragments import decompose, explicit_body_plan, pengwin_body_plan

DEV = torch.device("cuda")


def rotation(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.deg2rad(deg)
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def rotate_camera(rt0: torch.Tensor, axis, deg: float, p: np.ndarray) -> torch.Tensor:
    """Camera-to-world rt0 rotated by `deg` about the world line through p along `axis`."""
    T = np.eye(4)
    R = rotation(axis, deg)
    T[:3, :3] = R
    T[:3, 3] = p - R @ p
    return torch.from_numpy(T) @ rt0.cpu().double()


def relative_rotation(rt0: torch.Tensor, rt1: torch.Tensor) -> tuple[float, np.ndarray]:
    """Angle (deg) and unit world axis of R1 R0^T."""
    R = (rt1[:3, :3] @ rt0[:3, :3].T).cpu().double().numpy()
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(ax)
    return float(np.rad2deg(ang)), (ax / n if n > 0 else ax)


def long_axis(f) -> tuple[np.ndarray, float]:
    """Unit principal axis of the body's mask (world) and elongation sqrt(l1 / l2)."""
    idx = np.argwhere(f.mask.data > 0).astype(np.float64)
    w = idx @ f.mask.affine[:3, :3].T
    lam, vec = np.linalg.eigh(np.cov(w.T))
    return vec[:, -1], float(np.sqrt(lam[-1] / lam[-2]))


def wide(intr):
    """Same pixel size, twice the detector extent in each direction (principal point kept)."""
    return replace(intr, height=2 * intr.height, width=2 * intr.width)


def depth_rows(dec, intr_res, rt2: torch.Tensor, args, wide_detector: bool = False) -> list[dict]:
    """Gate (e) metrics for the view pair rt2 (2, 4, 4) on detector intr_res."""
    r = MultiBodyRenderer(dec, intr_res, device=DEV, backend="triton", supersample=args.supersample)
    rt2 = rt2.to(DEV)
    with torch.no_grad():
        x = r(rt2)[:, 0]
    J = flat(jacobian_fd(r, rt2, h_rot=args.h_rot, h_trans=args.h_trans))
    K = r.n_bodies
    sig = J.reshape(2, K, 6, -1).norm(dim=-1)[:, :, 3:].amax(-1)
    vis = sig / sig.amax(-1, keepdim=True)
    frac = torch.full((2, K), float("nan"))
    if wide_detector:  # wide detector: fraction of each body's projected signal on the central (real) detector
        h, w = x.shape[-2:]
        with torch.no_grad():
            for k in range(K):
                img = r.render_fragment(k, rt2)[:, 0]
                frac[:, k] = (img[:, h // 4: h - h // 4, w // 4: w - w // 4].sum((-2, -1)) / img.sum((-2, -1))).cpu()
    c_now = current_pivots(r, None)
    src = rt2[0, :3, 3]
    rows = []
    gm = GMNCC(standardize=True)
    for model, Fm in (("profiled", profiled_information(J, x)), ("gmncc", gmncc_hessian(J, x, gm))):
        d = torch.diagonal(Fm, dim1=-2, dim2=-1)
        Fm = Fm + torch.diag_embed(1e-9 * d + 1e-14 * d.amax(-1, keepdim=True))  # as in the gate
        for k in range(K):
            keep = list(range(6 * k + 3, 6 * k + 6))
            lam1, vec1 = torch.linalg.eigh(schur_complement(Fm[0], keep))
            lam2, vec2 = torch.linalg.eigh(schur_complement(Fm.sum(0), keep))
            ray = (c_now[k] - src) / (c_now[k] - src).norm()
            rows.append({
                "model": model, "body": k, "ratio_1view": float(lam1[0] / lam1[-1]), "ratio_2views": float(lam2[0] / lam2[-1]),
                "lam_min_gain": float(lam2[0] / lam1[0]),
                "angle_ray_deg": float(np.rad2deg(np.arccos(min(1.0, abs(float(vec1[:, 0] @ ray)))))),
                "visibility": float(vis[0, k]), "visibility_2": float(vis[1, k]),
                "frac_on_detector": float(frac[0, k]), "frac_on_detector_2": float(frac[1, k]),
                **{f"weak2_{a}": abs(float(vec2[i, 0])) for i, a in enumerate("xyz")},
            })
    del r
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m3_depth_diagnostic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pengwin", type=int, nargs="*", default=[2, 4, 8, 18, 26, 30, 48, 59, 78, 82])
    ap.add_argument("--deepfluoro", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--res", type=int, default=128, help="pixels per side of the real detector (gate (e): 128)")
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--h-rot", type=float, default=1e-3)
    ap.add_argument("--h-trans", type=float, default=0.1)
    ap.add_argument("--deg", type=float, default=30.0)
    ap.add_argument("--sid", type=float, default=None)
    args = ap.parse_args()
    if args.sid is None:
        geo = json.loads(Path("results/m2_carm_geometry/summary.json").read_text(encoding="utf-8"))
        args.sid = geo["per_subject_median_of_source_to_pelvis_centroid"]
    out = start_run(args.out, vars(args), seed=args.seed)
    rows: list[dict] = []
    info: dict = {}

    def run(case, dec, intr, pairs):
        for scen, (rt2, det) in pairs.items():
            ir = intr.resized(args.res) if det == "real" else wide(intr).resized(2 * args.res)
            ang, ax = relative_rotation(rt2[0], rt2[1])
            for row in depth_rows(dec, ir, rt2, args, wide_detector=(det == "wide")):
                rows.append({"case": case, "scenario": scen, "detector": det, "pair_angle_deg": ang,
                             **{f"pair_axis_{a}": abs(float(v)) for a, v in zip("xyz", ax)}, **row})
        info[case]["long_axis"] = []
        for f in dec.fragments:
            la, el = long_axis(f)
            info[case]["long_axis"].append({"name": f.name, "axis_abs_xyz": np.abs(la).round(3).tolist(), "elongation": round(el, 2)})
        pd.DataFrame(rows).to_csv(Path(out) / "per_pair.csv", index=False)
        (Path(out) / "cases.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
        print(case, "done", flush=True)

    plan_a = explicit_body_plan({"femur_L": [5], "femur_R": [6]}, static_labels=list(dfx.PELVIS_LABELS))
    for sid in args.deepfluoro:
        vol, lab = deepfluoro_case(sid)
        dec = decompose(vol, lab, plan_a)
        del vol, lab
        # the gate's view pair (deterministic: the rng only picks extra timing views)
        rt, intr, sel = deepfluoro_views(sid, dec, SimpleNamespace(second_view_deg=30.0, timing_views=2), np.random.default_rng(0))
        rt0, rt1 = rt[0].double(), rt[1].double()
        cbar = np.mean([f.centroid for f in dec.fragments], 0)
        src, beam = rt0[:3, 3].numpy(), rt0[:3, 2].numpy() / np.linalg.norm(rt0[:3, 2].numpy())
        p = src + float((cbar - src) @ beam) * beam
        name = f"deepfluoro{sid:02d}"
        info[name] = {**sel, "femur_centroid_diff_xyz": (dec.fragments[1].centroid - dec.fragments[0].centroid).round(1).tolist()}
        pairs = {"gate_pair": (torch.stack([rt0, rt1]), "real"), "gate_pair_wide": (torch.stack([rt0, rt1]), "wide")}
        for lbl, axis in (("SI", (0, 0, 1)), ("LR", (1, 0, 0))):
            for sgn in (1, -1):
                pairs[f"rot_{lbl}{'+' if sgn > 0 else '-'}{args.deg:g}_wide"] = (torch.stack([rt0, rotate_camera(rt0, axis, sgn * args.deg, p)]), "wide")
        run(name, dec, intr, pairs)

    for cid in args.pengwin:
        vol, lab = pengwin_case(cid)
        dec = decompose(vol, lab, pengwin_body_plan(lab, vol.voxel_volume, anchor="sacrum+hip"))
        iso = bone_centroid(vol, lab)
        del vol, lab
        rts = {a: torch.from_numpy(carm_rt_inv(*a, iso, args.sid)) for a in ((0.0, 0.0), (args.deg, 0.0), (0.0, args.deg))}
        ap_, lao, cran = rts[(0.0, 0.0)], rts[(args.deg, 0.0)], rts[(0.0, args.deg)]
        name = f"pengwin{cid:03d}"
        info[name] = {"bodies": [f.name for f in dec.fragments]}
        pairs = {"gate_pair": (torch.stack([ap_, lao]), "real"), "gate_pair_wide": (torch.stack([ap_, lao]), "wide"),
                 "cranial_pair": (torch.stack([ap_, cran]), "real"), "cranial_pair_wide": (torch.stack([ap_, cran]), "wide")}
        run(name, dec, PENGWIN_INTR, pairs)

    df = pd.DataFrame(rows)
    df["dataset"] = df.case.str.replace(r"\d+$", "", regex=True)
    summary: dict = {"per_scenario": {}}
    # bodies visible in the frontal view (gate rule); deepfluoro03's gate pair is 9.6 deg apart and
    # excluded from gain statistics as in the gate
    sel = df[(df.visibility >= 0.1) & ~((df.case == "deepfluoro03") & df.scenario.str.startswith("gate_pair"))]
    for (ds, scen, model), g in sel.groupby(["dataset", "scenario", "model"]):
        g2 = g[g.visibility_2 >= 0.1]
        summary["per_scenario"][f"{ds}/{scen}/{model}"] = {
            "lam_min_gain": q(g2.lam_min_gain), "ratio_2views": q(g2.ratio_2views), "n_gain_below_10": int((g2.lam_min_gain < 10).sum())}
    df_g = df[(df.dataset == "deepfluoro") & (df.model == "gmncc")]
    summary["deepfluoro_gmncc_gain"] = {
        f"{c}/body{int(b)}": {s: round(float(v), 2) for s, v in zip(g.scenario, g.lam_min_gain)} for (c, b), g in df_g.groupby(["case", "body"])}
    finish_run(out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
