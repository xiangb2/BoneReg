"""Error-predictor comparison on the calibration split (offline; the M7 calibration registrations log the
uncalibrated bounds of five predictors, x1nbv.fisher.predict):
  map_spectral  MAP sandwich, residual-spectrum noise (the planner's predictor)
  map_white     MAP sandwich, white noise
  map_kappa     MAP sandwich, white noise scaled by the residual's autocorrelation area
  crb_white     Bayesian Cramer-Rao bound (F + P)^-1, Gaussian Fisher information, white noise
  crb_kappa     the same with the autocorrelation-area scaling
Each is calibrated by the planner's rule (experiments/m7_calibration_analysis.py: the same flags, which do not
depend on the predictor; alpha = squared 0.95-quantile of true / bound over the non-gross bodies of accepted
registrations; 5-fold cross-validation by case). Reported per predictor: alpha on all cases, coverage at
alpha = 1, held-out coverage of the non-gross accepted bodies (overall and by volume class: one factor must fit
fragments of every size), the median calibrated bound (sharpness at equal coverage) and the held-out
certifications at 2 mm with the false ones. Exploratory: the planner's predictor was chosen in M5 on other
simulator conditions.

Writes results/m7_predictor_comparison/summary.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.m7_calibration_analysis import VOLUME_BINS, apply_rule, body_table, choose_c, fit_alpha, load
from x1nbv.runlog import finish_run, start_run

PREDICTORS = ["map_spectral", "map_white", "map_kappa", "crb_white", "crb_kappa"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/m7_calibration")
    ap.add_argument("--out", default="results/m7_predictor_comparison")
    ap.add_argument("--condition", default="light_real")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--maha", type=float, default=4.10)
    ap.add_argument("--amb-mm", type=float, default=2.0)
    ap.add_argument("--amb-grid", type=float, nargs="*", default=[float(np.log(20.0))] + [4, 5, 6, 8, 10, 12, 15, 20, 30])
    ap.add_argument("--max-false-flag", type=float, default=0.02)
    ap.add_argument("--gross-mm", type=float, default=5.0)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    flag_alpha = float(yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")).get("temper", 1.0))
    out = start_run(args.out, vars(args) | {"flag_alpha": flag_alpha}, seed=args.seed)
    body, reg, order = load(run, args.condition)
    reg = reg[reg.n_views >= args.min_views]
    summary: dict = {"predictors": {}}
    for pred in PREDICTORS:
        B = body_table(body, reg, flag_alpha, args, predictor=pred)
        cases = [c for c in order if c in set(B.case)]
        B["fold"] = B.case.map({c: i % args.folds for i, c in enumerate(cases)})
        held = []
        for f in range(args.folds):
            tr = B[B.fold != f]
            c = choose_c(tr, args)
            a = fit_alpha(apply_rule(tr, c, args), args)
            held.append(apply_rule(B[B.fold == f], c, args).assign(alpha=a))
        H = pd.concat(held)
        H["bound_cal"] = H.bound * np.sqrt(H.alpha)
        H["covered"] = H.true <= H.bound_cal
        acc = H[~H.reg_flagged & (H.true <= args.gross_mm)]
        acc = acc.assign(vbin=pd.cut(acc.volume_cm3, VOLUME_BINS, right=False))
        byv = {str(k): float(g.covered.mean()) for k, g in acc.groupby("vbin", observed=True)}
        R = H.groupby(["case", "view_set"]).agg(flagged=("reg_flagged", "first"), alpha=("alpha", "first"),
                                                cb=("case_bound_raw", "first"), tmax=("true_case_max", "first")).reset_index()
        R["cert"] = ~R.flagged & (R.cb * np.sqrt(R.alpha) <= args.threshold_mm)
        c_all = choose_c(B, args)
        Ball = apply_rule(B, c_all, args)
        ok = Ball[~Ball.reg_flagged & (Ball.true <= args.gross_mm)]
        summary["predictors"][pred] = {
            "alpha_all": fit_alpha(Ball, args),
            "coverage_alpha1": float((ok.true <= ok.bound).mean()),
            "cv_coverage": float(acc.covered.mean()),
            "cv_coverage_by_volume": byv,
            "cv_coverage_volume_range": float(max(byv.values()) - min(byv.values())),
            "cv_median_bound_mm": float(acc.bound_cal.median()),
            "cv_certified": int(R.cert.sum()), "cv_false_certified": int((R.cert & (R.tmax > args.threshold_mm)).sum()),
            "n_bodies": int(len(acc)),
        }
    finish_run(out, summary)
    for p, v in summary["predictors"].items():
        print(p, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "cv_coverage_by_volume"},
              {k: round(x, 3) for k, x in v["cv_coverage_by_volume"].items()})


if __name__ == "__main__":
    main()
