"""M1: geometric sanity of DeepFluoro (xvr-data) loaders in our conventions.

For every view, render the CT at the ground-truth pose with nanodrr and compare to
(1) the real fluoroscopy image: intensity NCC (both log-preprocessing modes) and the 2D shift of
    the DRR that maximises gradient NCC with the real image (should be ~0 px if geometry is right);
(2) the dataset's 2D segmentations: per-structure Dice and centroid offsets at full resolution;
(3) the 3D fiducials: projected position and depth, and reprojection error against the original
    HDF5 2D ground-truth landmarks (brief M1(a));
(4) the femurs: Dice of the femur silhouette rendered with the HDF5 femur pose (good-FOV views).
Per subject, fit the 3D translation of the CT that best explains the 2D offsets (least squares).

Run once with --voxel-shift 0 (affine as distributed) and once with 0.5 (our correction).

Usage (WSL, repo root):
    python experiments/m1_deepfluoro_geometry.py --voxel-shift 0.5 --out results/m1_geometry_vs0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from nanodrr.metrics.ncc import _Sobel

from x1nbv.geometry import project
from x1nbv.io.deepfluoro_h5 import body_displacement, load_h5_view, lps_to_world, open_h5
from x1nbv.io.deepfluoro_xvr import LABELS, PELVIS_LABELS, ct_subject, load_subject, resize, silhouette_subject
from x1nbv.runlog import finish_run, start_run


def ncc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    return (a * b).mean().item()


def centroid(m: torch.Tensor) -> tuple[float, float]:
    """Centroid (u, v) in continuous pixel coords (pixel [r, c] centred at (c + .5, r + .5))."""
    rr, cc = torch.nonzero(m, as_tuple=True)
    return cc.double().mean().item() + 0.5, rr.double().mean().item() + 0.5


def touches_border(m: torch.Tensor) -> bool:
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


class ShiftSearch:
    """Shift (du, dv) of a moving image that maximises gradient NCC with a fixed one (grid search)."""

    def __init__(self, size: int, max_shift: float, step: float, device: torch.device, margin: int = 10):
        self.sobel = _Sobel(1.0).to(device)
        g = torch.arange(-max_shift, max_shift + 1e-9, step, device=device)
        du, dv = torch.meshgrid(g, g, indexing="xy")
        self.shifts = torch.stack([du.flatten(), dv.flatten()], -1)  # (S, 2) in pixels at `size`
        theta = torch.zeros(len(self.shifts), 2, 3, device=device)
        theta[:, 0, 0] = 1
        theta[:, 1, 1] = 1
        theta[:, 0, 2] = -2 * self.shifts[:, 0] / size
        theta[:, 1, 2] = -2 * self.shifts[:, 1] / size
        self.grid = F.affine_grid(theta, (len(self.shifts), 1, size, size), align_corners=False)
        self.m = margin

    def _g(self, x: torch.Tensor) -> torch.Tensor:
        g = self.sobel(x)[..., self.m : -self.m, self.m : -self.m].flatten(1)
        return (g - g.mean(1, keepdim=True)) / g.std(1, keepdim=True)

    def __call__(self, fixed: torch.Tensor, moving: torch.Tensor) -> tuple[float, float, float, float]:
        mov = F.grid_sample(
            moving[None, None].expand(len(self.shifts), 1, -1, -1), self.grid, align_corners=False, padding_mode="border"
        )
        gf = self._g(fixed[None, None])
        scores = (self._g(mov) * gf).mean(1)
        i = int(scores.argmax())
        zero = int((self.shifts.abs().sum(1)).argmin())
        return self.shifts[i, 0].item(), self.shifts[i, 1].item(), scores[i].item(), scores[zero].item()


def proj_jacobian(p: torch.Tensor, rt_inv: torch.Tensor, intr, eps: float = 0.5) -> np.ndarray:
    """d(u, v)/d(world point) (2 x 3) by central differences."""
    J = np.zeros((2, 3))
    for a in range(3):
        d = torch.zeros(3, dtype=torch.float64)
        d[a] = eps
        up, _ = project((p + d)[None], rt_inv, intr)
        um, _ = project((p - d)[None], rt_inv, intr)
        J[:, a] = ((up - um)[0] / (2 * eps)).numpy()
    return J


def lsq_shift(J_rows: list[np.ndarray], d_rows: list[np.ndarray]) -> tuple[np.ndarray, float, float, int]:
    if not J_rows:
        return np.full(3, np.nan), np.nan, np.nan, 0
    J = np.concatenate(J_rows, 0)
    d = np.concatenate(d_rows, 0)
    t, *_ = np.linalg.lstsq(J, d, rcond=None)
    r0 = np.sqrt((d.reshape(-1, 2) ** 2).sum(1))
    r1 = np.sqrt(((d - J @ t).reshape(-1, 2) ** 2).sum(1))
    return t, float(np.median(r0)), float(np.median(r1)), len(d_rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--voxel-shift", type=float, default=0.5)
    p.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--ncc-px", type=int, default=256)
    p.add_argument("--shift-px", type=int, default=359, help="resolution for the gradient-NCC shift search")
    p.add_argument("--n-samples", type=int, default=800)
    p.add_argument("--min-area", type=int, default=5000, help="full-res px; smaller structures skipped for centroids")
    p.add_argument("--fig-dir", default=None)
    args = p.parse_args()
    out = start_run(args.out, vars(args))
    fig_dir = Path(args.fig_dir) if args.fig_dir else None
    if fig_dir:
        fig_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    vs = (args.voxel_shift,) * 3
    search = ShiftSearch(args.shift_px, max_shift=3.0, step=0.125, device=dev)
    to_full = 1436 / args.shift_px

    h5 = open_h5()
    rows, subj_rows, lm_errs = [], [], []
    for sid in args.subjects:
        s = load_subject(sid)
        M = lps_to_world(h5, s)
        ct = ct_subject(s, voxel_shift=vs).to(dev)
        binsub = silhouette_subject(s, voxel_shift=vs).to(dev)
        bone_vox = torch.nonzero(binsub.label[0, 0] > 0).double()  # (n, 3) as (D, H, W) = (k, j, i)
        bone_c = (binsub.voxel_to_world.double() @ torch.cat([bone_vox.flip(-1), torch.ones(len(bone_vox), 1, device=dev, dtype=torch.float64)], 1).T).T[:, :3].mean(0).cpu()
        label_c = {}
        for k in range(1, 8):
            idx = torch.nonzero(binsub.label[0, 0] == k).double()
            if len(idx):
                hom = torch.cat([idx.flip(-1), torch.ones(len(idx), 1, device=dev, dtype=torch.float64)], 1)
                label_c[k] = (binsub.voxel_to_world.double() @ hom.T).T[:, :3].mean(0).cpu()
        fig_views = [s.view_ids[0], s.view_ids[len(s.view_ids) // 2], s.view_ids[-1]]
        J_img, d_img, J_seg, d_seg = [], [], [], []
        for vid in s.view_ids:
            v = s.view(vid, mode="neglog")
            vx = s.view(vid, mode="xvr", load_masks=False)
            rt = v.rt_inv[None].float().to(dev)
            row = dict(subject=sid, view=vid, questionable=v.questionable)

            # (1) image similarity
            with torch.no_grad():
                drr = v.intrinsics.resized(args.ncc_px).drr(device=dev)(ct, rt, n_samples=args.n_samples)[0, 0]
                r_neg = resize(v.image, args.ncc_px)[0, 0].to(dev)
                row["ncc_neglog"] = ncc(r_neg, drr)
                row["ncc_xvr"] = ncc(resize(vx.image, args.ncc_px)[0, 0].to(dev), drr)
                row["ncc_neglog_vflip"] = ncc(r_neg, drr.flip(-2))
                drr_s = v.intrinsics.resized(args.shift_px).drr(device=dev)(ct, rt, n_samples=args.n_samples)[0, 0]
                du, dv, g_best, g_zero = search(resize(v.image, args.shift_px)[0, 0].to(dev), drr_s)
            row.update(img_du=du * to_full, img_dv=dv * to_full, gncc_best=g_best, gncc_zero=g_zero)
            if not v.questionable:
                J_img.append(proj_jacobian(bone_c, v.rt_inv, v.intrinsics))
                d_img.append(np.array([du, dv]) * to_full)

            # (2) silhouettes at full resolution
            with torch.no_grad():
                path = v.intrinsics.drr(device=dev)(binsub, rt, n_samples=args.n_samples)[0]
            pred = path[1:] > 0.5
            gt = v.masks2d.to(dev)
            dus, dvs, ws = [], [], []
            for k in range(1, 8):
                pk, gk = pred[k - 1], gt[k - 1]
                a_p, a_g = pk.sum().item(), gk.sum().item()
                row[f"area_gt_{k}"] = a_g
                row[f"dice_{k}"] = 2 * (pk & gk).sum().item() / (a_p + a_g) if a_p + a_g > 0 else np.nan
                # femurs (5, 6) move independently of the pelvis GT pose: Dice only
                if k in PELVIS_LABELS and a_g >= args.min_area and a_p >= args.min_area:
                    up, vp = centroid(pk)
                    ug, vg = centroid(gk)
                    row[f"du_{k}"], row[f"dv_{k}"] = up - ug, vp - vg
                    dus.append(up - ug)
                    dvs.append(vp - vg)
                    ws.append(a_g)
                    if not v.questionable and not touches_border(gk) and k in label_c:
                        J_seg.append(proj_jacobian(label_c[k], v.rt_inv, v.intrinsics))
                        d_seg.append(np.array([ug - up, vg - vp]))
            row["seg_du_mean"] = float(np.average(dus, weights=ws)) if ws else np.nan
            row["seg_dv_mean"] = float(np.average(dvs, weights=ws)) if ws else np.nan

            # (3) fiducials
            uv, z = project(s.fiducials, v.rt_inv, v.intrinsics)
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < 1436) & (uv[:, 1] >= 0) & (uv[:, 1] < 1436)
            row["fid_in_fov"] = int(inside.sum())
            row["fid_depth_min"] = z.min().item()
            hv = load_h5_view(h5, sid, vid)
            gt_in = (hv.landmarks2d[:, 0] >= 0) & (hv.landmarks2d[:, 0] < 1436) & (hv.landmarks2d[:, 1] >= 0) & (hv.landmarks2d[:, 1] < 1436)
            e = (uv - hv.landmarks2d).norm(dim=1)[gt_in]
            row["lm_n"] = int(gt_in.sum())
            row["lm_err_px_median"] = e.median().item() if len(e) else np.nan
            row["lm_err_px_max"] = e.max().item() if len(e) else np.nan
            if not v.questionable:
                lm_errs.extend(e.tolist())

            # (4) femurs with their own HDF5 poses
            for side, k in (("left", 5), ("right", 6)):
                row[f"femur_{side}_good_fov"] = hv.femur_good_fov[side]
                if hv.femur_good_fov[side]:
                    cam = torch.linalg.inv(body_displacement(hv, M, side)) @ v.rt_inv
                    with torch.no_grad():
                        pf = v.intrinsics.drr(device=dev)(binsub, cam[None].float().to(dev), n_samples=args.n_samples)[0, k] > 0.5
                    gk = gt[k - 1]
                    row[f"dice_femur_{side}_femurpose"] = 2 * (pf & gk).sum().item() / (pf.sum() + gk.sum()).item()
            rows.append(row)
            print(
                f"s{sid} v{vid:03d} ncc {row['ncc_neglog']:.3f}/{row['ncc_xvr']:.3f} (vflip {row['ncc_neglog_vflip']:.3f}) "
                f"img shift ({row['img_du']:+.1f},{row['img_dv']:+.1f}) seg offset ({row['seg_du_mean']:+.1f},{row['seg_dv_mean']:+.1f}) "
                f"dice L/R {row['dice_1']:.3f}/{row['dice_2']:.3f}",
                flush=True,
            )

            if fig_dir and vid in fig_views:
                img = v.image[0, 0].numpy()
                fig, ax = plt.subplots(1, 2, figsize=(12, 6))
                ax[0].imshow(img, cmap="gray")
                ax[0].set_title(f"subject{sid:02d} view {vid:03d}: real (rows flipped)")
                ax[1].imshow(img, cmap="gray")
                colors = plt.cm.tab10(np.arange(7))
                for k in range(7):
                    if gt[k].any():
                        ax[1].contour(gt[k].cpu().numpy(), levels=[0.5], colors=[colors[k]], linewidths=0.6, linestyles="dashed")
                    if pred[k].any():
                        ax[1].contour(pred[k].cpu().numpy(), levels=[0.5], colors=[colors[k]], linewidths=0.8)
                ax[1].scatter(uv[inside, 0] - 0.5, uv[inside, 1] - 0.5, s=14, c="yellow", marker="+")
                ax[1].set_title("solid: projected 3D labels @ GT; dashed: 2D seg; +: fiducials")
                for a in ax:
                    a.axis("off")
                fig.savefig(fig_dir / f"m1_s{sid:02d}_v{vid:03d}.png", dpi=80, bbox_inches="tight")
                plt.close(fig)

        t_img, m0_img, m1_img, n_img = lsq_shift(J_img, d_img)
        t_seg, m0_seg, m1_seg, n_seg = lsq_shift(J_seg, d_seg)
        A = binsub.voxel_to_world.double().cpu()[:3, :3].numpy()
        subj_rows.append(
            dict(
                subject=sid,
                lsq_img_t_mm=t_img.round(3).tolist(),
                lsq_img_t_vox=np.linalg.solve(A, t_img).round(3).tolist(),
                lsq_img_median_px_before=m0_img,
                lsq_img_median_px_after=m1_img,
                lsq_img_n=n_img,
                lsq_seg_t_mm=t_seg.round(3).tolist(),
                lsq_seg_t_vox=np.linalg.solve(A, t_seg).round(3).tolist() if n_seg else None,
                lsq_seg_median_px_before=m0_seg,
                lsq_seg_median_px_after=m1_seg,
                lsq_seg_n=n_seg,
            )
        )
        print(subj_rows[-1], flush=True)
        del ct, binsub
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_view.csv", index=False)
    pd.DataFrame(subj_rows).to_json(out / "per_subject.json", orient="records", indent=2)
    ok = df[~df.questionable]
    lm = np.array(lm_errs)
    fem = pd.concat([ok["dice_femur_left_femurpose"].dropna(), ok["dice_femur_right_femurpose"].dropna()])
    summary = {
        "voxel_shift": args.voxel_shift,
        "n_views": int(len(df)),
        "n_questionable": int(df.questionable.sum()),
        "ncc_neglog_median": float(ok.ncc_neglog.median()),
        "ncc_xvr_median": float(ok.ncc_xvr.median()),
        "ncc_neglog_vflip_median": float(ok.ncc_neglog_vflip.median()),
        "frac_views_xvr_better": float((ok.ncc_xvr > ok.ncc_neglog).mean()),
        "img_shift_px_median": [float(ok.img_du.median()), float(ok.img_dv.median())],
        "img_shift_norm_px_median": float(np.hypot(ok.img_du, ok.img_dv).median()),
        "img_shift_norm_px_p90": float(np.hypot(ok.img_du, ok.img_dv).quantile(0.9)),
        "seg_offset_px_median": [float(ok.seg_du_mean.median()), float(ok.seg_dv_mean.median())],
        "seg_offset_norm_px_median": float(np.hypot(ok.seg_du_mean, ok.seg_dv_mean).median()),
        "dice_median_per_label": {LABELS[k]: float(ok[f"dice_{k}"].median()) for k in range(1, 8)},
        "dice_p10_per_label": {LABELS[k]: float(ok[f"dice_{k}"].quantile(0.1)) for k in range(1, 8)},
        "note": "seg offsets and LSQ use pelvis labels only (1,2,3,4,7); femur Dice reflects femur motion relative to the pelvis GT pose",
        "min_fiducial_depth_mm": float(df.fid_depth_min.min()),
        "landmark_reproj_n": int(len(lm)),
        "landmark_reproj_px_median": float(np.median(lm)),
        "landmark_reproj_px_max": float(lm.max()),
        "landmark_reproj_mm_at_detector_median": float(0.194 * np.median(lm)),
        "femur_femurpose_dice_n": int(len(fem)),
        "femur_femurpose_dice_median": float(fem.median()),
        "femur_femurpose_dice_p10": float(fem.quantile(0.1)),
        "per_subject": subj_rows,
    }
    finish_run(out, summary)
    print(pd.Series({k: v for k, v in summary.items() if k != "per_subject"}).to_string())


if __name__ == "__main__":
    main()
