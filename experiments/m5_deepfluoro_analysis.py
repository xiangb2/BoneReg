"""M5 real images: calibration of predicted errors on DeepFluoro (Protocol B), no GPU.

Inputs: experiments/m5_deepfluoro.py runs (`--runs`; the main run with the sacrum fixed at the
ground-truth cameras and, optionally, the free-sacrum diagnostic whose evaluated errors are relative to
the sacrum) and the synthetic M5 analysis (`--synthetic`) for the synthetic alpha.
Per run and predictor (bounds at alpha = 1; ratio = true mTRE / bound):
- coverage with the synthetic alpha (transfer, no refit);
- leave-one-specimen-out (LOSO) alpha: alpha_s = (0.95-quantile of the ratio over the other five
  specimens)^2, applied to specimen s; pooled LOSO coverage and median calibrated bound;
- alpha fitted on all specimens and its ratio to the synthetic alpha;
- Spearman correlation of true mTRE with the predicted bound, calibration slope (least squares of
  log true mTRE on log bound);
- gross errors (true mTRE > 5 mm) listed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from x1nbv.runlog import finish_run, start_run

PREDICTORS = ["map_white", "map_kappa", "map_spectral", "crb_white", "crb_kappa"]


def analyse(df: pd.DataFrame, pred: str, alpha_syn: float) -> dict:
    ratio = (df.true_mtre / df[f"{pred}_bound"]).to_numpy()
    subj = df.subject.to_numpy()
    cov, bounds, alphas = [], [], {}
    for s in np.unique(subj):
        a = float(np.quantile(ratio[subj != s], 0.95)) ** 2
        alphas[int(s)] = a
        m = subj == s
        cov.append(ratio[m] <= np.sqrt(a))
        bounds.append(df[f"{pred}_bound"].to_numpy()[m] * np.sqrt(a))
    cov, bounds = np.concatenate(cov), np.concatenate(bounds)
    a_all = float(np.quantile(ratio, 0.95)) ** 2
    lt, lb = np.log(df.true_mtre.to_numpy()), np.log(df[f"{pred}_bound"].to_numpy())
    slope, intercept = np.polyfit(lb, lt, 1)
    return {
        "n_bodies": len(df), "raw_coverage_alpha1": float((ratio <= 1).mean()),
        "coverage_synthetic_alpha": float((ratio <= np.sqrt(alpha_syn)).mean()), "alpha_synthetic": alpha_syn,
        "loso_coverage": float(cov.mean()), "loso_alpha_per_held_out_specimen": alphas, "loso_median_bound_mm": float(np.median(bounds)),
        "alpha_all": a_all, "alpha_real_over_synthetic": a_all / alpha_syn,
        "spearman_true_vs_bound": float(stats.spearmanr(df.true_mtre, df[f"{pred}_bound"]).statistic),
        "calibration_slope": float(slope), "calibration_intercept": float(intercept),
        "loso_coverage_excluding_true_gt_5mm": float(cov[df.true_mtre.to_numpy() <= 5].mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["results/m5_deepfluoro", "results/m5_deepfluoro_free_sacrum"])
    ap.add_argument("--synthetic", default="results/m5_analysis/summary.json")
    ap.add_argument("--condition", default="deepdrr", help="synthetic condition whose alpha is transferred")
    ap.add_argument("--out", default="results/m5_deepfluoro_analysis")
    args = ap.parse_args()
    out = start_run(args.out, vars(args))
    syn = json.loads(Path(args.synthetic).read_text(encoding="utf-8"))
    summary: dict = {"synthetic_chosen_predictor": syn.get("chosen_predictor")}
    for run in args.runs:
        run = Path(run)
        df = pd.read_csv(run / "per_body.csv")
        df = df[df.true_mtre.notna()] if "true_mtre" in df else df
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        res = {"run_commit": meta.get("commit"), "run_dirty": meta.get("dirty"), "n_bodies": len(df),
               "true_mtre": {"median": float(df.true_mtre.median()), "p90": float(df.true_mtre.quantile(0.9)), "max": float(df.true_mtre.max())},
               "true_mtre_by_n_views": {int(k): float(g.true_mtre.median()) for k, g in df.groupby("n_views")},
               "true_mtre_by_subject": {int(k): float(g.true_mtre.median()) for k, g in df.groupby("subject")},
               "landmark_tre_max_median": float(df.landmark_tre_max.median()),
               "gross_errors_gt_5mm": df[df.true_mtre > 5][["subject", "set", "views", "body_name", "true_mtre", "map_spectral_bound"]].round(3).to_dict("records")}
        if "true_abs_mtre" in df:
            res["true_abs_mtre_median"] = float(df.true_abs_mtre.median())
        for p in PREDICTORS:
            res[p] = analyse(df, p, syn[args.condition][p]["alpha_all"])
        summary[run.name] = res
    finish_run(out, summary)
    for run in args.runs:
        r = summary[Path(run).name]
        print(Path(run).name, "median", round(r["true_mtre"]["median"], 3))
        for p in PREDICTORS:
            v = r[p]
            print(f"  {p:13s} syn-alpha cov {v['coverage_synthetic_alpha']:.3f}  LOSO cov {v['loso_coverage']:.3f} "
                  f"med bound {v['loso_median_bound_mm']:.3f}  alpha real/syn {v['alpha_real_over_synthetic']:.2f}  "
                  f"rho {v['spearman_true_vs_bound']:.2f} slope {v['calibration_slope']:.2f}")


if __name__ == "__main__":
    main()
