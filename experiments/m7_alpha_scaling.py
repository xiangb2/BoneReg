"""How much the calibration's sqrt(alpha) scaling assumption differs from the deployed bound (exploratory;
DECISIONS 2026-11-01, after an outside review).

The calibration factor was fitted (experiments/m7_calibration_analysis.py) as the squared 0.95-quantile of true
error over the uncalibrated bound, i.e. assuming the bound scales with sqrt(alpha). The planner applies alpha to
the data term only, Sigma_alpha = G^-1 (alpha V / tau^2 + P) G^-1, so where the prior contributes the deployed
bound is narrower than sqrt(alpha) times the uncalibrated one. On the S1 registrations, whose posteriors
experiments/m7_certificate_ablation.py recomputed at the logged estimates (results/m7_certificate_ablation:
`full` = deployed, `alpha1` = uncalibrated, same Monte-Carlo seed), this reports per fragment the ratio
deployed / (sqrt(alpha) x uncalibrated) by shot, and the coverage of unflagged fragment registrations (all, and
within 5 mm of the truth) with the deployed and with the sqrt(alpha)-scaled bounds. No outcome is tuned.

Writes results/m7_alpha_scaling/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.m7_analysis import load
from x1nbv.runlog import finish_run, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default="results/m7_certificate_ablation")
    ap.add_argument("--run", default="results/m7_s1")
    ap.add_argument("--calib-summary", default="results/m7_calibration_analysis/summary.json")
    ap.add_argument("--out", default="results/m7_alpha_scaling")
    ap.add_argument("--gross-mm", type=float, default=5.0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    alpha = float(json.loads(Path(args.calib_summary).read_text(encoding="utf-8"))["chosen"]["alpha"])
    ab = pd.read_csv(Path(args.ablation) / "per_registration.csv")
    d = load(Path(args.run)).drop_duplicates(["case", "path"])
    key = {(r.case, r.path): r for _, r in d.iterrows()}
    rows = []
    for _, r in ab.iterrows():
        s = key.get((r.case, json.dumps(json.loads(r.path))))
        if s is None:
            continue
        fl = set(s.flagged) if isinstance(s.flagged, list) else set()
        for k, (fb, a1) in enumerate(zip(json.loads(r.full_bound), json.loads(r.alpha1_bound))):
            rows.append({"shot": int(r.shot), "true": s.true_mtre[k], "flagged": k in fl, "deployed": fb, "sqrt_scaled": np.sqrt(alpha) * a1})
    F = pd.DataFrame(rows)
    F["ratio"] = F.deployed / F.sqrt_scaled
    res: dict = {"alpha": alpha, "n_fragment_registrations": int(len(F)), "ratio": {}}
    for name, g in (("shot1", F[F.shot == 1]), ("shot2plus", F[F.shot >= 2])):
        res["ratio"][name] = {"n": int(len(g)), "median": float(g.ratio.median()), "p05": float(g.ratio.quantile(0.05)),
                              "p01": float(g.ratio.quantile(0.01)), "min": float(g.ratio.min())}
    u = F[~F.flagged]
    ng = u[u.true <= args.gross_mm]
    res["coverage"] = {b: {"unflagged": float((u.true <= u[b]).mean()), "unflagged_nongross": float((ng.true <= ng[b]).mean())}
                       for b in ("deployed", "sqrt_scaled")}
    finish_run(out, res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
