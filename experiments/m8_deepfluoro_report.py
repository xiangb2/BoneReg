"""M8: DeepFluoro retrospective (brief 8.3), per specimen, from the logged real-image runs (no new registration).

Protocol B (DECISIONS 2026-10-29: the human approved B as the real-image study; multi-view Protocol A is
dropped because the femur poses differ between shots). Inputs:
- registration and calibration on all 6 specimens: `--calib` (M7 registration, results/m7_deepfluoro_protocolB;
  57 view sets of 2-3 real views) and `--calib-m5` (M5 registration, results/m5_deepfluoro), each per_body.csv;
  per specimen: median true mTRE (surface points), landmark max TRE, and coverage of the map_spectral 95%
  bound calibrated leave-one-specimen-out (alpha from the other five specimens, as the planner used);
- planning on the real views: `--planning` (results/m7_deepfluoro_planning, S4; specimens 01, 02, 04, 05,
  06, 4 start draws each; specimen 03 is excluded by design: its views span 10 deg). Per specimen and
  policy: shots to certification and to the true worst-body mTRE <= t (t = 2, 1 mm; random averaged over
  seeds), false certifications, and at the first certified shot the true surface mTRE and the landmark
  TRE of both hemipelves (landmarks: ASIS, GSN, IOF, MOF, IPS, SPS of each side, HDF5 = xvr fiducials;
  the true relative pose is the identity, so a landmark's error is |T_k q - q| for the logged estimate T_k).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.m5_deepfluoro import LM_L, LM_R
from experiments.m7_analysis import certify, load
from x1nbv.io import deepfluoro_xvr as dfx
from x1nbv.runlog import finish_run, start_run

SPECIMEN = {1: "17-1882", 2: "18-1109", 3: "18-0725", 4: "18-2799", 5: "18-2800", 6: "17-1905"}


def loso_coverage(pb: pd.DataFrame, predictor: str = "map_spectral") -> dict:
    """Per held-out specimen: alpha from the other specimens (0.95-quantile of true/bound, squared) and the
    held-out coverage of sqrt(alpha) x bound."""
    out = {}
    d = pb[pb.true_mtre.notna()]
    for s in sorted(d.subject.unique()):
        o, h = d[d.subject != s], d[d.subject == s]
        a = float(np.quantile(o.true_mtre / o[f"{predictor}_bound"], 0.95)) ** 2
        b = np.sqrt(a) * h[f"{predictor}_bound"]
        out[int(s)] = {"alpha": a, "coverage": float((h.true_mtre <= b).mean()), "n_bodies": int(len(h)),
                       "median_true_mtre": float(h.true_mtre.median()), "p90_true_mtre": float(h.true_mtre.quantile(0.9)),
                       "max_true_mtre": float(h.true_mtre.max()), "gross_gt5mm": int((h.true_mtre > 5).sum()),
                       "median_landmark_tre_max": float(h.landmark_tre_max.median()), "median_calibrated_bound": float(b.median())}
    return out


def landmark_errors(poses: list, lms: list[np.ndarray]) -> list[float]:
    """Max landmark TRE per body for estimated poses (truth = identity)."""
    out = []
    for k, q in enumerate(lms):
        T = np.asarray(poses[k], dtype=float)
        e = np.linalg.norm(q @ T[:3, :3].T + T[:3, 3] - q, axis=1)
        out.append(float(e.max()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="results/m7_deepfluoro_protocolB")
    ap.add_argument("--calib-m5", default="results/m5_deepfluoro")
    ap.add_argument("--planning", default="results/m7_deepfluoro_planning")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", type=float, nargs="*", default=[2.0, 1.0])
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    summary: dict = {"specimens": SPECIMEN}
    for key, path in (("registration_m7", args.calib), ("registration_m5", args.calib_m5)):
        pb = pd.read_csv(Path(path) / "per_body.csv")
        summary[key] = loso_coverage(pb)
    d = load(Path(args.planning))
    d["poses"] = d.poses.apply(lambda s: json.loads(s) if isinstance(s, str) else s)
    lms = {}
    for s in sorted(d.subject.unique()):
        f = dfx.load_subject(int(s)).fiducials.numpy()
        lms[int(s)] = [f[[dfx.FIDUCIAL_NAMES.index(n) for n in LM_L]], f[[dfx.FIDUCIAL_NAMES.index(n) for n in LM_R]]]
    d["landmark_tre_max"] = [landmark_errors(p, lms[int(s)]) for p, s in zip(d.poses, d.subject)]
    budget = int(d.shot.max())
    rows = []
    for t in args.thresholds:
        d["cert"] = certify(d, t, "local")
        d["stable"] = certify(d, t, "stable")
        for (s, case, pol, seed), g in d.groupby(["subject", "case", "policy", "seed"]):
            g = g.sort_values("shot")
            first = lambda m: int(g.shot[m].iloc[0]) if m.any() else budget + 1
            c = g[g.cert]
            rows.append({"t": t, "subject": int(s), "case": case, "policy": pol, "seed": seed,
                         "shots_to_cert": first(g.cert), "shots_to_cert_stable": first(g.stable), "shots_to_true": first(g.true_max <= t),
                         "false_cert_shots": int((g.cert & (g.true_max > t)).sum()), "cert_shots": int(g.cert.sum()),
                         "true_at_cert": float(c.true_max.iloc[0]) if len(c) else np.nan,
                         "landmark_at_cert": float(max(c.landmark_tre_max.iloc[0])) if len(c) else np.nan})
    tr = pd.DataFrame(rows)
    tr.to_csv(out / "trajectories.csv", index=False)
    per = (tr.groupby(["t", "subject", "case", "policy"]).mean(numeric_only=True).reset_index()  # random: mean over seeds
           .groupby(["t", "subject", "policy"]).agg(shots_to_cert=("shots_to_cert", "mean"), shots_to_cert_stable=("shots_to_cert_stable", "mean"),
                                                    shots_to_true=("shots_to_true", "mean"), false_cert_shots=("false_cert_shots", "sum"),
                                                    cert_shots=("cert_shots", "sum"), true_at_cert=("true_at_cert", "median"),
                                                    landmark_at_cert=("landmark_at_cert", "median")).reset_index())
    per.to_csv(out / "per_specimen_policy.csv", index=False)
    summary["planning"] = {f"t={t}": {int(s): {p: {k: (float(v) if pd.notna(v) else None) for k, v in r.drop(["t", "subject"]).items()}
                                               for p, r in g.set_index("policy").iterrows()}
                                      for s, g in per[per.t == t].groupby("subject")} for t in args.thresholds}
    u = d.drop_duplicates(["case", "path"])
    summary["planning_landmarks"] = {"median_max_landmark_tre_by_shot": {int(s): float(np.median([max(x) for x in g.landmark_tre_max]))
                                                                         for s, g in u.groupby("shot")}}
    finish_run(out, summary)
    for t in args.thresholds:
        print(f"== t = {t}")
        print(per[per.t == t].drop(columns="t").round(2).to_string(index=False))
    for key in ("registration_m7", "registration_m5"):
        print(key, {s: (round(v["coverage"], 3), round(v["alpha"], 2), round(v["median_true_mtre"], 2), v["gross_gt5mm"]) for s, v in summary[key].items()})


if __name__ == "__main__":
    main()
