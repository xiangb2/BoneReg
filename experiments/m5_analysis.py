"""M5 analysis: calibration of predicted registration errors (no GPU).

Input: experiments/m5_calibration.py output (per_body.csv, per_registration.csv). For each
measurement condition and predictor (bounds computed at alpha = 1):
- ratio = true mTRE / predicted 95% bound. A covariance scaled by alpha scales every bound by
  sqrt(alpha), so the alpha that gives 95% coverage on a set of bodies is (0.95-quantile of ratio)^2.
- Cross-validation by case (cases in split order assigned to `--folds` folds round-robin): alpha is
  fitted on the other folds and the held-out bodies are scored (covered if ratio <= sqrt(alpha)).
  Reported: pooled held-out coverage with a case-cluster bootstrap 95% interval, the median
  calibrated bound (sharpness), coverage by number of views and by body volume.
- Alpha fitted on all cases (the value M6/M7 use), raw coverage at alpha = 1.
- Calibration slope and intercept: least squares of log(true mTRE) on log(predicted RMS TRE);
  Spearman correlation of true mTRE with the predicted RMS TRE.
- Case level ("all fragments < 2 mm"): the worst-body bound scaled by the body-level CV alpha;
  coverage of the true worst-body mTRE; certification = calibrated worst-body bound <= 2 mm;
  false-certification rate = fraction of certified registrations whose true worst-body mTRE > 2 mm.
Predictor choice (fixed before the calib run, DECISIONS): on the main condition (deepdrr), among
predictors whose CV body coverage lies in [0.85, 0.99], the one with the smallest held-out median
calibrated bound. Gate (brief M5): its CV coverage on held-out cases lies in [0.85, 0.99].
Exploratory (added after the logged calib run, see DECISIONS; thresholds from first principles, not
tuned): prior plausibility check. A body whose estimate lies more than sqrt(chi2_6(q)) prior sigmas
from the prior mean (`prior_mahalanobis`, q = 0.99 and 0.999) is flagged and its registration is not
certified. Reported: flagged correct bodies, flagged bodies with true mTRE > threshold, and the
false-certification count with the check.
Alpha, the CV and the gate use registrations with >= --min-views views (default 2): with one view the
bounds are dominated by the prior (depth unobserved) and are almost always met, which would make the
gate easy; one-view registrations are reported separately with the alpha fitted on >= 2 views.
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


def alpha_for(ratios: np.ndarray, q: float = 0.95) -> float:
    return float(np.quantile(ratios, q)) ** 2


def boot_ci(groups: list[np.ndarray], stat, n: int, rng) -> list[float]:
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(np.concatenate([groups[i] for i in pick])))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def analyse(body: pd.DataFrame, reg: pd.DataFrame, case_order: list[str], pred: str, folds: int, n_boot: int, rng, thr: float) -> dict:
    b = body.copy()
    b["ratio"] = b.true_mtre / b[f"{pred}_bound"]
    fold_of = {c: i % folds for i, c in enumerate([c for c in case_order if c in set(b.case)])}
    b["fold"] = b.case.map(fold_of)
    r = reg.copy()
    r["fold"] = r.case.map(fold_of)
    alphas = {}
    for f in range(folds):
        train = b[b.fold != f]
        alphas[f] = alpha_for(train.ratio.to_numpy())
    b["alpha_cv"] = b.fold.map(alphas)
    b["covered"] = b.ratio <= np.sqrt(b.alpha_cv)
    b["bound_cal"] = b[f"{pred}_bound"] * np.sqrt(b.alpha_cv)
    r["alpha_cv"] = r.fold.map(alphas)
    r["case_bound_cal"] = r[f"{pred}_case_bound"] * np.sqrt(r.alpha_cv)
    r["case_covered"] = r.true_case_max_mtre <= r.case_bound_cal
    r["certified"] = r.case_bound_cal <= thr
    groups = [g.covered.to_numpy(dtype=float) for _, g in b.groupby("case")]
    lt, lp = np.log(b.true_mtre.to_numpy()), np.log(b[f"{pred}_rms"].to_numpy())
    slope, intercept = np.polyfit(lp, lt, 1)
    cert = r[r.certified]
    out = {
        "n_bodies": len(b), "n_cases": int(b.case.nunique()),
        "alpha_all": alpha_for(b.ratio.to_numpy()),
        "alpha_cv_folds": [alphas[f] for f in range(folds)],
        "raw_coverage_alpha1": float((b.ratio <= 1).mean()),
        "cv_coverage": float(b.covered.mean()),
        "cv_coverage_ci": boot_ci(groups, np.mean, n_boot, rng),
        "cv_median_bound_mm": float(b.bound_cal.median()),
        "cv_coverage_by_n_views": {int(k): float(g.covered.mean()) for k, g in b.groupby("n_views")},
        "cv_median_bound_by_n_views": {int(k): float(g.bound_cal.median()) for k, g in b.groupby("n_views")},
        "cv_coverage_by_volume_cm3": {str(k): float(g.covered.mean()) for k, g in b.groupby(pd.cut(b.volume_cm3, [0, 10, 30, 100, np.inf], right=False), observed=True)},
        "calibration_slope": float(slope), "calibration_intercept": float(intercept),
        "spearman_true_vs_rms": float(stats.spearmanr(b.true_mtre, b[f"{pred}_rms"]).statistic),
        "case_cv_coverage": float(r.case_covered.mean()),
        "n_registrations": len(r),
        f"n_certified_{thr}mm": int(r.certified.sum()),
        f"false_certification_rate_{thr}mm": float((cert.true_case_max_mtre > thr).mean()) if len(cert) else None,
        f"n_false_certified_{thr}mm": int((cert.true_case_max_mtre > thr).sum()),
        f"n_truly_below_{thr}mm": int((r.true_case_max_mtre <= thr).sum()),
        "certified_by_n_views": {int(k): int(g.certified.sum()) for k, g in r.groupby("n_views")},
        "cv_coverage_excluding_true_gt_10mm": float(b[b.true_mtre <= 10].covered.mean()),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/m5_calibration")
    ap.add_argument("--out", default="results/m5_analysis")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    ap.add_argument("--main-condition", default="deepdrr")
    ap.add_argument("--coverage-range", type=float, nargs=2, default=[0.85, 0.99])
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    run = Path(args.run)
    body = pd.read_csv(run / "per_body.csv")
    reg = pd.read_csv(run / "per_registration.csv")
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    case_order = list(json.loads((run / "cases.json").read_text(encoding="utf-8")).keys())
    summary: dict = {"run": str(run), "run_commit": meta.get("commit"), "run_dirty": meta.get("dirty")}
    for cond, bc_all in body.groupby("condition"):
        bc = bc_all[bc_all.n_views >= args.min_views]
        rc = reg[(reg.condition == cond) & (reg.n_views >= args.min_views)]
        summary[cond] = {p: analyse(bc, rc, case_order, p, args.folds, args.n_boot, rng, args.threshold_mm) for p in PREDICTORS}
        one = bc_all[bc_all.n_views < args.min_views]
        if len(one):
            summary[cond]["below_min_views"] = {p: {"n_bodies": len(one), "coverage_with_alpha_all": float(
                (one.true_mtre / one[f"{p}_bound"] <= np.sqrt(summary[cond][p]["alpha_all"])).mean()),
                "median_bound_mm": float((one[f"{p}_bound"] * np.sqrt(summary[cond][p]["alpha_all"])).median())} for p in PREDICTORS}
        summary[cond]["true_mtre_by_n_views"] = {int(k): {"median": float(g.true_mtre.median()), "p90": float(g.true_mtre.quantile(0.9)),
                                                          "max": float(g.true_mtre.max()), "n": len(g)} for k, g in bc_all.groupby("n_views")}
        summary[cond]["gross_errors_gt_5mm"] = bc[bc.true_mtre > 5][["case", "view_set", "body_name", "volume_cm3", "true_mtre",
                                                                      "map_spectral_bound", "crb_white_bound"]].round(3).to_dict("records")
    plaus = {}
    for cond, bc_all in body.groupby("condition"):
        bc = bc_all[bc_all.n_views >= args.min_views]
        rc = reg[(reg.condition == cond) & (reg.n_views >= args.min_views)].copy()
        mah = bc.groupby(["case", "view_set"]).prior_mahalanobis.max()
        rc["max_mahalanobis"] = [float(mah.loc[(c, v)]) for c, v in zip(rc.case, rc.view_set)]
        a = summary[cond]["map_spectral"]["alpha_cv_folds"]
        fold_of = {c: i % args.folds for i, c in enumerate([c for c in case_order if c in set(bc.case)])}
        rc["bound_cal"] = rc["map_spectral_case_bound"] * np.sqrt(rc.case.map(fold_of).map(lambda f: a[f]))
        res = {}
        for q in (0.99, 0.999):
            thr = float(np.sqrt(stats.chi2.ppf(q, 6)))
            flag = bc.prior_mahalanobis > thr
            cert = (rc.bound_cal <= args.threshold_mm) & (rc.max_mahalanobis <= thr)
            res[str(q)] = {"threshold_sigma": thr,
                           "correct_bodies_flagged": int((flag & (bc.true_mtre <= args.threshold_mm)).sum()),
                           "n_correct_bodies": int((bc.true_mtre <= args.threshold_mm).sum()),
                           "failed_bodies_flagged": int((flag & (bc.true_mtre > args.threshold_mm)).sum()),
                           "n_failed_bodies": int((bc.true_mtre > args.threshold_mm).sum()),
                           "n_certified": int(cert.sum()),
                           "n_false_certified": int((cert & (rc.true_case_max_mtre > args.threshold_mm)).sum())}
        res["without_check"] = {"n_certified": int((rc.bound_cal <= args.threshold_mm).sum()),
                                "n_false_certified": int(((rc.bound_cal <= args.threshold_mm) & (rc.true_case_max_mtre > args.threshold_mm)).sum())}
        plaus[cond] = res
    summary["exploratory_prior_plausibility_map_spectral"] = plaus
    main = summary.get(args.main_condition, {})
    lo, hi = args.coverage_range
    ok = {p: v for p, v in main.items() if p in PREDICTORS and lo <= v["cv_coverage"] <= hi}
    chosen = min(ok, key=lambda p: ok[p]["cv_median_bound_mm"]) if ok else None
    summary["chosen_predictor"] = chosen
    summary["gate_pass"] = chosen is not None
    if chosen:
        summary["chosen"] = {k: main[chosen][k] for k in ("alpha_all", "cv_coverage", "cv_coverage_ci", "cv_median_bound_mm",
                                                          "calibration_slope", "spearman_true_vs_rms", "case_cv_coverage",
                                                          f"false_certification_rate_{args.threshold_mm}mm")}
    finish_run(out, summary)
    print(json.dumps({k: summary[k] for k in ("chosen_predictor", "gate_pass")}, indent=1))
    for cond in [c for c in summary if c in set(body.condition)]:
        for p in PREDICTORS:
            v = summary[cond][p]
            print(f"{cond:12s} {p:13s} raw {v['raw_coverage_alpha1']:.3f} alpha {v['alpha_all']:.3g} cv {v['cv_coverage']:.3f} "
                  f"med_bound {v['cv_median_bound_mm']:.3f} slope {v['calibration_slope']:.2f} rho {v['spearman_true_vs_rms']:.2f} "
                  f"case_cov {v['case_cv_coverage']:.3f} cert {v[f'n_certified_{args.threshold_mm}mm']} false {v[f'n_false_certified_{args.threshold_mm}mm']}")


if __name__ == "__main__":
    main()
