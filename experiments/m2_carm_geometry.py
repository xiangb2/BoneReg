"""Source-to-isocenter distance (SID) from DeepFluoro ground-truth poses (brief Section 4.3).

Per subject: least-squares point closest to all principal rays (an estimate of the C-arm isocenter),
the distance from each source to it, and the distance from each source to the fiducial centroid
(a pelvis-centre proxy) and to the centroid of the pelvis labels (1, 2, 3, 4, 7) of the CT mask.
The chosen synthetic SID is the median source-to-pelvis-centroid distance (rays do not share one
isocenter in DeepFluoro, so the least-squares isocenter is reported only as a diagnostic).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from x1nbv.io.deepfluoro_xvr import PELVIS_LABELS, QUESTIONABLE, load_subject, xvr_pose_to_rt_inv
from x1nbv.runlog import finish_run, start_run


def ls_point(src: np.ndarray, d: np.ndarray) -> np.ndarray:
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for s, u in zip(src, d):
        P = np.eye(3) - np.outer(u, u)
        A += P
        b += P @ s
    return np.linalg.solve(A, b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m2_carm_geometry")
    args = ap.parse_args()
    out = start_run(args.out, vars(args))

    per_subject = {}
    sid_all, sfid_all, spel_all, sdd_all = [], [], [], []
    for sid in range(1, 7):
        subj = load_subject(sid)
        src, beam = [], []
        for v in subj.view_ids:
            if v in QUESTIONABLE.get(sid, set()):
                continue
            meta = torch.load(subj.root / "xrays" / f"{v:03d}.pt", weights_only=True)
            T = xvr_pose_to_rt_inv(meta["pose"], subj.center).numpy()
            src.append(T[:3, 3])
            beam.append(T[:3, 2])
            sdd_all.append(float(meta["intrinsics"]["sdd"]))
        src, beam = np.array(src), np.array(beam)
        iso = ls_point(src, beam)
        along = ((iso - src) * beam).sum(1)
        perp = np.linalg.norm((iso - src) - along[:, None] * beam, axis=1)
        fid_c = subj.fiducials.numpy().mean(0)
        sfid = np.linalg.norm(fid_c - src, axis=1)
        lab = subj.label_image()
        m = np.isin(lab.data[0].numpy(), PELVIS_LABELS)
        idx = np.argwhere(m).mean(0)
        A = np.asarray(lab.affine)
        pel_c = A[:3, :3] @ idx + A[:3, 3]
        spel = np.linalg.norm(pel_c - src, axis=1)
        per_subject[sid] = {
            "n_views": len(src),
            "sid_to_ls_isocenter_median": float(np.median(along)),
            "sid_to_ls_isocenter_range": [float(along.min()), float(along.max())],
            "ray_miss_distance_median": float(np.median(perp)),
            "source_to_fiducial_centroid_median": float(np.median(sfid)),
            "ls_isocenter_to_fiducial_centroid": float(np.linalg.norm(iso - fid_c)),
            "source_to_pelvis_centroid_median": float(np.median(spel)),
            "source_to_pelvis_centroid_p10_p90": [float(np.percentile(spel, 10)), float(np.percentile(spel, 90))],
            "pelvis_centroid_to_fiducial_centroid": float(np.linalg.norm(pel_c - fid_c)),
        }
        spel_all.append(spel)
        sid_all.append(along)
        sfid_all.append(sfid)
    sid_all = np.concatenate(sid_all)
    sfid_all = np.concatenate(sfid_all)
    spel_all = np.concatenate(spel_all)
    summary = {
        "per_subject": per_subject,
        "sid_to_ls_isocenter_median_all_views": float(np.median(sid_all)),
        "source_to_fiducial_centroid_median_all_views": float(np.median(sfid_all)),
        "source_to_pelvis_centroid_median_all_views": float(np.median(spel_all)),
        "source_to_pelvis_centroid_p10_p90_all_views": [
            float(np.percentile(spel_all, 10)),
            float(np.percentile(spel_all, 90)),
        ],
        "per_subject_median_of_source_to_pelvis_centroid": float(
            np.median([v["source_to_pelvis_centroid_median"] for v in per_subject.values()])
        ),
        "sdd_values": sorted(set(round(s, 3) for s in sdd_all)),
        "n_views": int(sid_all.size),
    }
    finish_run(out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
