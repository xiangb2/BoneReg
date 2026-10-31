"""M7 calibration under realistic noise: local calibration factor, wrong-basin flags, failure rates.

Input: experiments/m5_calibration.py output for one condition (default light_real), registration with
the M7 pipeline, whose per-registration rows carry the polished-start and global-search alternatives
(x1nbv.plan.loop.start_diagnostics). Registrations with >= --min-views views.

Amended rule (DECISIONS, after the first calib cases, before any test run). The originally registered
rule (alpha fitted on accepted registrations, iterated with the alpha-dependent ambiguity flag to a fixed
point) is reported as `original_rule`: unflagged gross failures (confident wrong basins) make that alpha
explode and the bounds uninformative, and the fixed point does not exist in general. Now:
- Flags: a body is flagged if it lies > --maha prior sigmas from the prior mean, or if an alternative
  optimum of it at least --amb-mm away (mean TRE) has a calibrated objective (data / (--flag-alpha tau_est)
  + prior) within c of the final estimate's (`x1nbv.plan.loop.ambiguous_bodies`). --flag-alpha = the
  estimator's temper (the tempered Gibbs posterior's own temperature; not iterated). The threshold c is
  chosen on the training cases: the largest c on the grid --amb-grid whose flag rate among non-gross
  bodies (true mTRE <= --gross-mm) is <= --max-false-flag (ln 20 if none qualifies).
- Local calibration factor alpha: (0.95-quantile of true / bound)^2 over the non-gross bodies of accepted
  registrations (no flagged body): the predictor's own regime. Gross failures are not covered by any
  finite alpha; they are measured instead: their rate among accepted bodies (by volume) and the
  false certifications they cause.
- Cross-validation by case (split order, round robin into --folds folds): c and alpha fitted on the
  other folds, applied to the held-out fold. Reported: held-out coverage of accepted bodies (all and
  non-gross, case-bootstrap 95% CI), acceptance rate, gross failures flagged, certification at
  --threshold-mm (accepted and calibrated worst-body bound <= threshold) and false certifications
  (true worst-body mTRE > threshold), by number of views and body volume. The planner uses c and alpha
  fitted on all calib cases (`chosen`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from x1nbv.plan.loop import ambiguous_bodies
from x1nbv.runlog import finish_run, start_run

VOLUME_BINS = [0, 10, 30, 100, np.inf]


def load(run: Path, condition: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    body = pd.read_csv(run / "per_body.csv")
    reg = pd.read_csv(run / "per_registration.csv")
    body, reg = body[body.condition == condition].copy(), reg[reg.condition == condition].copy()
    for c in ("polished_data_loss", "polished_prior", "polished_dist", "hop_alts", "final_data", "final_prior"):
        if c in reg:
            reg[c] = reg[c].apply(lambda s: json.loads(s) if isinstance(s, str) else s)
    order = list(json.loads((run / "cases.json").read_text(encoding="utf-8")).keys())
    return body, reg, order


def body_table(body: pd.DataFrame, reg: pd.DataFrame, flag_alpha: float, args, predictor: str = "map_spectral") -> pd.DataFrame:
    """One row per body and registration with its ambiguity gap and Mahalanobis distance; `bound` and
    `case_bound_raw` are the uncalibrated bounds of `predictor` (the planner's: map_spectral)."""
    rows = []
    for _, r in reg.iterrows():
        diag = {k: r.get(k) for k in ("polished_data_loss", "polished_prior", "polished_dist", "final_data", "final_prior")}
        diag["hop_alts"] = r.get("hop_alts") if isinstance(r.get("hop_alts"), list) else []
        tau_est = float(r.tau_est) if "tau_est" in r and pd.notna(r.tau_est) else float(r.tau)
        _, gap = ambiguous_bodies(diag, tau_est, flag_alpha, args.amb_mm, np.inf)
        bb = body[(body.case == r.case) & (body.view_set == r.view_set)].sort_values("body")
        for k, (_, br) in enumerate(bb.iterrows()):
            rows.append({"case": r.case, "view_set": r.view_set, "n_views": int(r.n_views), "body": int(br.body), "volume_cm3": br.volume_cm3,
                         "true": br.true_mtre, "bound": br[f"{predictor}_bound"], "maha": br.prior_mahalanobis,
                         "gap": gap[k] if gap else np.inf, "case_bound_raw": float(r[f"{predictor}_case_bound"]),
                         "true_case_max": float(r.true_case_max_mtre)})
    return pd.DataFrame(rows)


def choose_c(B: pd.DataFrame, args) -> float:
    ok = B[B.true <= args.gross_mm]
    best = None
    for c in sorted(args.amb_grid):
        if float((ok.gap < c).mean()) <= args.max_false_flag:
            best = c
    return float(best) if best is not None else float(np.log(20.0))


def apply_rule(B: pd.DataFrame, c: float, args) -> pd.DataFrame:
    B = B.copy()
    B["flagged"] = (B.maha > args.maha) | (B.gap < c)
    acc = B.groupby(["case", "view_set"]).flagged.any().rename("reg_flagged")
    return B.merge(acc, left_on=["case", "view_set"], right_index=True)


def fit_alpha(B: pd.DataFrame, args) -> float:
    a = B[~B.reg_flagged & (B.true <= args.gross_mm)]
    return float(np.quantile(a.true / a.bound, 0.95)) ** 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition", default="light_real")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--maha", type=float, default=4.10)
    ap.add_argument("--amb-mm", type=float, default=2.0)
    ap.add_argument("--flag-alpha", type=float, default=None, help="default: the run's temper")
    ap.add_argument("--amb-grid", type=float, nargs="*", default=[float(np.log(20.0))] + [4, 5, 6, 8, 10, 12, 15, 20, 30])
    ap.add_argument("--max-false-flag", type=float, default=0.02)
    ap.add_argument("--gross-mm", type=float, default=5.0)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    import yaml

    rcfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    if args.flag_alpha is None:
        args.flag_alpha = float(rcfg.get("temper", 1.0))
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    body, reg, order = load(run, args.condition)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    reg = reg[reg.n_views >= args.min_views]
    B = body_table(body, reg, args.flag_alpha, args)
    cases = [c for c in order if c in set(B.case)]
    fold_of = {c: i % args.folds for i, c in enumerate(cases)}
    B["fold"] = B.case.map(fold_of)
    held = []
    folds = {}
    for f in range(args.folds):
        tr = B[B.fold != f]
        c = choose_c(tr, args)
        a = fit_alpha(apply_rule(tr, c, args), args)
        folds[f] = {"c": c, "alpha": a}
        te = apply_rule(B[B.fold == f], c, args).assign(alpha=a, c=c)
        held.append(te)
    H = pd.concat(held)
    H["bound_cal"] = H.bound * np.sqrt(H.alpha)
    H["covered"] = H.true <= H.bound_cal
    R = H.groupby(["case", "view_set"]).agg(n_views=("n_views", "first"), flagged=("reg_flagged", "first"), alpha=("alpha", "first"),
                                            case_bound_raw=("case_bound_raw", "first"), true_case_max=("true_case_max", "first")).reset_index()
    R["case_bound_cal"] = R.case_bound_raw * np.sqrt(R.alpha)
    R["certified"] = ~R.flagged & (R.case_bound_cal <= args.threshold_mm)
    R["false_cert"] = R.certified & (R.true_case_max > args.threshold_mm)
    acc = H[~H.reg_flagged]
    gross = H.true > args.gross_mm

    def boot_cov(df):
        groups = [g.covered.to_numpy(dtype=float) for _, g in df.groupby("case")]
        if not groups:
            return [None, None]
        bs = [np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(args.n_boot)]
        return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]

    c_all = choose_c(B, args)
    BA = apply_rule(B, c_all, args)
    alpha_all = fit_alpha(BA, args)
    # the originally registered rule, for the record: alpha on all bodies of registrations accepted at
    # flag alpha = that alpha, iterated (reported, not used)
    a_orig, it_orig = float(np.quantile(B[B.true <= args.gross_mm].true / B[B.true <= args.gross_mm].bound, 0.95)) ** 2, 0
    for it_orig in range(1, 51):
        Bo = apply_rule(body_table(body, reg, a_orig, args), float(np.log(20.0)), args)
        acc_o = Bo[~Bo.reg_flagged]
        a_new = float(np.quantile(acc_o.true / acc_o.bound, 0.95)) ** 2 if len(acc_o) else np.nan
        if not np.isfinite(a_new) or abs(a_new - a_orig) <= 1e-3 * a_orig:
            a_orig = a_new
            break
        a_orig = a_new
    summary = {
        "run": str(run), "run_commit": meta.get("commit"), "condition": args.condition, "flag_alpha": args.flag_alpha,
        "chosen": {"ambiguity_nats": c_all, "alpha": alpha_all, "flag_rate_non_gross": float((BA[BA.true <= args.gross_mm].gap < c_all).mean()),
                   "gross_flagged_fraction": float(BA[BA.true > args.gross_mm].flagged.mean()) if (BA.true > args.gross_mm).any() else None},
        "cv_folds": folds,
        "n_registrations": len(R), "n_bodies": len(H), "acceptance_rate": float((~R.flagged).mean()),
        "acceptance_by_n_views": {int(k): float((~g.flagged).mean()) for k, g in R.groupby("n_views")},
        "cv_coverage_accepted_non_gross": float(acc[acc.true <= args.gross_mm].covered.mean()),
        "cv_coverage_accepted_non_gross_ci": boot_cov(acc[acc.true <= args.gross_mm]),
        "cv_coverage_accepted_all": float(acc.covered.mean()), "cv_coverage_accepted_all_ci": boot_cov(acc),
        "cv_median_bound_accepted_mm": float(acc.bound_cal.median()),
        "n_gross": int(gross.sum()), "gross_rate_all": float(gross.mean()), "gross_flagged": int((gross & H.flagged).sum()),
        "gross_rate_accepted": float((acc.true > args.gross_mm).mean()),
        "gross_rate_by_volume_cm3": {str(k): float((g.true > args.gross_mm).mean()) for k, g in H.groupby(pd.cut(H.volume_cm3, VOLUME_BINS, right=False), observed=True)},
        "non_gross_flag_rate": float(H[~gross].flagged.mean()),
        "cv_coverage_accepted_by_volume_cm3": {str(k): float(g.covered.mean()) for k, g in acc.groupby(pd.cut(acc.volume_cm3, VOLUME_BINS, right=False), observed=True)},
        f"n_certified_{args.threshold_mm}mm": int(R.certified.sum()), f"n_false_certified_{args.threshold_mm}mm": int(R.false_cert.sum()),
        f"n_truly_below_{args.threshold_mm}mm": int((R.true_case_max <= args.threshold_mm).sum()),
        "certified_by_n_views": {int(k): int(g.certified.sum()) for k, g in R.groupby("n_views")},
        "false_certified_registrations": R[R.false_cert][["case", "view_set", "true_case_max", "case_bound_cal"]].round(3).to_dict("records"),
        "original_rule": {"alpha": a_orig, "iterations": it_orig},
    }
    H.to_csv(out / "bodies_cv.csv", index=False)
    R.to_csv(out / "registrations_cv.csv", index=False)
    finish_run(out, summary)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
