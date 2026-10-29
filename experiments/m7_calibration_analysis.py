"""M7 calibration under realistic noise: alpha fitted on registrations the checks accept.

Input: experiments/m5_calibration.py output for one condition (default light_real), registration with
the M7 pipeline (MAP in every stage, polished starts, per-body global search), whose per-registration
rows carry the polished-start and global-search alternatives (x1nbv.plan.loop.start_diagnostics).

Flags (x1nbv.plan.loop, fixed in DECISIONS before the calib run): a body is flagged if it lies more than
--maha prior sigmas from the prior mean, or if an alternative optimum of it at least --amb-mm away (mean
TRE) has a tempered MAP objective (data / (alpha tau) + prior) within --amb-nats of the estimate's
(`ambiguous_bodies`). A registration is accepted if no body is flagged; only accepted registrations can
be certified.
Alpha: (0.95-quantile of true / bound over the bodies of accepted registrations with >= --min-views
views)^2 for map_spectral. The ambiguity flags depend on alpha, so alpha and the flags are iterated to
a fixed point (start: alpha fitted on all bodies with true mTRE <= --gross-mm, then refit on the
accepted ones; stops when alpha changes < 1e-3 relative; at most 50 iterations).
Cross-validation by case (cases in split order, round robin into --folds folds): alpha (and its flags)
fitted on the other folds; held-out registrations flagged with that alpha. Reported: held-out coverage
among accepted bodies (with a case-cluster bootstrap 95% CI), acceptance rate, gross bodies (> --gross-mm)
caught by the flags, certification at --threshold-mm and false certifications (certified while the true
worst-body mTRE > threshold), by number of views and body volume; also alpha on all bodies (no flags).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from x1nbv.plan.loop import ambiguous_bodies
from x1nbv.runlog import finish_run, start_run


def load(run: Path, condition: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    body = pd.read_csv(run / "per_body.csv")
    reg = pd.read_csv(run / "per_registration.csv")
    body, reg = body[body.condition == condition].copy(), reg[reg.condition == condition].copy()
    for c in ("polished_data_loss", "polished_prior", "polished_dist", "hop_alts", "final_data", "final_prior"):
        if c in reg:
            reg[c] = reg[c].apply(lambda s: json.loads(s) if isinstance(s, str) else None)
    order = list(json.loads((run / "cases.json").read_text(encoding="utf-8")).keys())
    return body, reg, order


def flags_for(body: pd.DataFrame, reg: pd.DataFrame, alpha: float, args) -> pd.Series:
    """Per registration (index of reg): any body flagged."""
    out = {}
    maha_max = body.groupby(["case", "view_set"]).prior_mahalanobis.max()
    for i, r in reg.iterrows():
        diag = {"polished_data_loss": r.get("polished_data_loss"), "polished_prior": r.get("polished_prior"),
                "polished_dist": r.get("polished_dist"), "hop_alts": r.get("hop_alts") or [],
                "final_data": r.get("final_data"), "final_prior": r.get("final_prior")}
        tau_est = float(r.tau_est) if "tau_est" in r and pd.notna(r.tau_est) else float(r.tau)
        amb, _ = ambiguous_bodies(diag, tau_est, alpha, args.amb_mm, args.amb_nats)
        out[i] = bool(maha_max.loc[(r.case, r.view_set)] > args.maha) or any(amb)
    return pd.Series(out)


def fit_alpha(body: pd.DataFrame, reg: pd.DataFrame, args) -> tuple[float, pd.Series, int]:
    b = body[body.n_views >= args.min_views]
    ok = b[b.true_mtre <= args.gross_mm]
    alpha = float(np.quantile(ok.true_mtre / ok.map_spectral_bound, 0.95)) ** 2
    it = 0
    for it in range(1, 51):
        fl = flags_for(body, reg, alpha, args)
        acc = reg[~fl][["case", "view_set"]]
        bb = b.merge(acc, on=["case", "view_set"])
        if len(bb) == 0:
            break
        a_new = float(np.quantile(bb.true_mtre / bb.map_spectral_bound, 0.95)) ** 2
        if abs(a_new - alpha) <= 1e-3 * alpha:
            alpha = a_new
            break
        alpha = a_new
    return alpha, flags_for(body, reg, alpha, args), it


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition", default="light_real")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--maha", type=float, default=4.10)
    ap.add_argument("--amb-mm", type=float, default=2.0)
    ap.add_argument("--amb-nats", type=float, default=float(np.log(20.0)))
    ap.add_argument("--gross-mm", type=float, default=5.0)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    run = Path(args.run)
    body, reg, order = load(run, args.condition)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    alpha_all, flags_all, n_it = fit_alpha(body, reg, args)
    reg["flag_alpha_all"] = flags_all
    cases = [c for c in order if c in set(body.case)]
    fold_of = {c: i % args.folds for i, c in enumerate(cases)}
    reg["fold"], body["fold"] = reg.case.map(fold_of), body.case.map(fold_of)
    held = []
    alphas = {}
    for f in range(args.folds):
        tr_b, tr_r = body[body.fold != f], reg[reg.fold != f]
        a, _, _ = fit_alpha(tr_b, tr_r, args)
        alphas[f] = a
        te_r = reg[reg.fold == f].copy()
        te_r["flagged"] = flags_for(body[body.fold == f], te_r, a, args)
        te_r["alpha"] = a
        held.append(te_r)
    R = pd.concat(held)
    R["case_bound_cal"] = R.map_spectral_case_bound * np.sqrt(R.alpha)
    R["certified"] = ~R.flagged & (R.case_bound_cal <= args.threshold_mm)
    R["false_cert"] = R.certified & (R.true_case_max_mtre > args.threshold_mm)
    B = body.merge(R[["case", "view_set", "flagged", "alpha"]], on=["case", "view_set"])
    B["bound_cal"] = B.map_spectral_bound * np.sqrt(B.alpha)
    B["covered"] = B.true_mtre <= B.bound_cal
    Bm, Rm = B[B.n_views >= args.min_views], R[R.n_views >= args.min_views]
    acc = Bm[~Bm.flagged]
    groups = [g.covered.to_numpy(dtype=float) for _, g in acc.groupby("case")]
    boot = [np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(args.n_boot)]
    gross = Bm.true_mtre > args.gross_mm
    summary = {
        "run": str(run), "run_commit": meta.get("commit"), "condition": args.condition,
        "alpha_accepted_all_cases": alpha_all, "alpha_iterations": n_it,
        "alpha_all_bodies_no_flags": float(np.quantile(Bm.true_mtre / Bm.map_spectral_bound, 0.95)) ** 2,
        "alpha_cv_folds": [alphas[f] for f in range(args.folds)],
        "n_registrations": len(Rm), "acceptance_rate": float((~Rm.flagged).mean()),
        "acceptance_by_n_views": {int(k): float((~g.flagged).mean()) for k, g in Rm.groupby("n_views")},
        "cv_coverage_accepted": float(acc.covered.mean()), "cv_coverage_accepted_ci": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "cv_coverage_all_bodies": float(Bm.covered.mean()),
        "cv_median_bound_accepted_mm": float(acc.bound_cal.median()),
        "cv_coverage_accepted_by_volume_cm3": {str(k): float(g.covered.mean()) for k, g in acc.groupby(pd.cut(acc.volume_cm3, [0, 10, 30, 100, np.inf], right=False), observed=True)},
        "n_gross_bodies": int(gross.sum()), "gross_bodies_in_flagged_registrations": int((gross & Bm.flagged).sum()),
        "gross_rate_by_volume_cm3": {str(k): float((g.true_mtre > args.gross_mm).mean()) for k, g in Bm.groupby(pd.cut(Bm.volume_cm3, [0, 10, 30, 100, np.inf], right=False), observed=True)},
        f"n_certified_{args.threshold_mm}mm": int(Rm.certified.sum()), f"n_false_certified_{args.threshold_mm}mm": int(Rm.false_cert.sum()),
        f"n_truly_below_{args.threshold_mm}mm": int((Rm.true_case_max_mtre <= args.threshold_mm).sum()),
        "certified_by_n_views": {int(k): int(g.certified.sum()) for k, g in Rm.groupby("n_views")},
        "false_certified_registrations": Rm[Rm.false_cert][["case", "view_set", "true_case_max_mtre", "case_bound_cal"]].round(3).to_dict("records"),
        "true_mtre_by_n_views": {int(k): {"median": float(g.true_mtre.median()), "p90": float(g.true_mtre.quantile(0.9))} for k, g in B.groupby("n_views")},
    }
    R.drop(columns=[c for c in ("polished_data_loss", "polished_prior", "polished_dist", "hop_alts") if c in R]).to_csv(out / "registrations_cv.csv", index=False)
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
