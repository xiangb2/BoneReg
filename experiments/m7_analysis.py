"""M7 analysis: certification curves, paired policy comparisons, coverage, wrong-basin detectors.

Input: one or more M7 run folders (experiments/m7_study.py or m7_deepfluoro_planning.py) with
per_shot.csv. Certification is re-evaluated offline from the logged per-shot bounds (no policy depends
on the threshold or on the certification rule: they run to the budget), for thresholds --thresholds:
    certified(shot) = case_bound <= t  AND  every body within --maha prior sigmas  [AND detector passes]
Per trajectory: shots to certification and shots until the true worst-body mTRE <= t (both censored at
budget + 1), false certifications (certified while the true worst-body mTRE > t). Random: averaged over
its seeds within a case before any comparison. Paired comparison of --reference against every other
policy over cases: mean difference with a 95% bootstrap CI (cases resampled, --n-boot), Wilcoxon
signed-rank p (zero differences dropped; Pratt), wins / ties / losses.
Coverage: per body and shot, true mTRE <= the calibrated 95% bound (all shots of all trajectories; the
same registration reached by several policies counts once, keyed by case and acquired path).
Detectors (per body and shot; "gross" = true mTRE > --gross-mm): prior Mahalanobis, start disagreement
(max over starts whose 128 px loss is within --start-dloss of the best of the per-body distance to the
selected start), footprint gradient correlation; AUC and the operating points listed in --detector-rules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from x1nbv.runlog import finish_run, start_run


def load(run: Path) -> pd.DataFrame:
    d = pd.read_csv(run / "per_shot.csv")
    for c in ("true_mtre", "bound", "maha", "pred_rms", "start_losses", "start_dist", "fp_corr", "views"):
        if c in d:
            d[c] = d[c].apply(lambda s: json.loads(s) if isinstance(s, str) else s)
    d["path"] = d.views.apply(lambda v: json.dumps(v))
    return d


def start_disagreement(losses, dist, dloss: float) -> list[float]:
    """Per body: max distance (mm) to the selected start over the starts within dloss of the best loss."""
    if not isinstance(losses, list) or not isinstance(dist, list):
        return []
    best = min(losses)
    K = len(dist[0])
    return [max((dist[j][k] for j in range(len(losses)) if losses[j] - best <= dloss), default=0.0) for k in range(K)]


def certify(d: pd.DataFrame, t: float, maha: float, detector=None) -> pd.Series:
    ok = (d.case_bound <= t) & d.maha.apply(lambda m: max(m) <= maha)
    if detector is not None:
        ok &= ~d.apply(detector, axis=1)
    return ok


def trajectories(d: pd.DataFrame, t: float, maha: float, budget: int, detector=None) -> pd.DataFrame:
    d = d.assign(cert=certify(d, t, maha, detector), ok=d.true_max <= t)
    rows = []
    for (case, pol, seed), g in d.groupby(["case", "policy", "seed"]):
        g = g.sort_values("shot")
        first = lambda m: int(g.shot[m].iloc[0]) if m.any() else budget + 1  # noqa: E731
        rows.append({"case": case, "policy": pol, "seed": seed, "shots_to_cert": first(g.cert), "shots_to_true": first(g.ok),
                     "false_cert_shots": int((g.cert & ~g.ok).sum()), "cert_shots": int(g.cert.sum()),
                     "true_at_cert": float(g.true_max[g.cert].iloc[0]) if g.cert.any() else np.nan,
                     "final_true": float(g.true_max.iloc[-1])})
    return pd.DataFrame(rows)


def paired(per_case: pd.DataFrame, ref: str, col: str, n_boot: int, rng: np.random.Generator) -> dict:
    w = per_case.pivot(index="case", columns="policy", values=col)
    out = {}
    for p in w.columns:
        if p == ref:
            continue
        diff = (w[ref] - w[p]).dropna().to_numpy()  # < 0: the reference needs fewer shots
        if len(diff) == 0:
            continue
        boot = rng.choice(diff, (n_boot, len(diff))).mean(1)
        nz = diff[diff != 0]
        pval = float(stats.wilcoxon(diff, zero_method="pratt").pvalue) if len(nz) > 0 else 1.0
        out[p] = {"mean_diff": float(diff.mean()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                  "wilcoxon_p": pval, "wins": int((diff < 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff > 0).sum()),
                  "n_cases": int(len(diff))}
    return out


def auc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", type=float, nargs="*", default=[1.0, 2.0, 3.0])
    ap.add_argument("--maha", type=float, default=4.10)
    ap.add_argument("--reference", default="minimax")
    ap.add_argument("--gross-mm", type=float, default=5.0)
    ap.add_argument("--start-dloss", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    summary: dict = {}
    for run in map(Path, args.runs):
        cfg = json.loads(json.dumps(__import__("yaml").safe_load((run / "config.yaml").read_text(encoding="utf-8"))))
        budget = int(cfg["budget"])
        d = load(run)
        res: dict = {"n_cases": int(d.case.nunique()), "policies": sorted(d.policy.unique())}
        for t in args.thresholds:
            tr = trajectories(d, t, args.maha, budget)
            pc = tr.groupby(["case", "policy"]).agg(shots_to_cert=("shots_to_cert", "mean"), shots_to_true=("shots_to_true", "mean"),
                                                    false_cert=("false_cert_shots", "sum"), cert_shots=("cert_shots", "sum"),
                                                    certified=("shots_to_cert", lambda x: float((x <= budget).mean()))).reset_index()
            res[f"t={t}"] = {
                "per_policy": {p: {"mean_shots_to_cert": float(g.shots_to_cert.mean()), "mean_shots_to_true": float(g.shots_to_true.mean()),
                                   "certified_within_budget": float(g.certified.mean()),
                                   "false_cert_per_cert_shot": float(g.false_cert.sum() / max(g.cert_shots.sum(), 1)),
                                   "false_cert_shots": int(g.false_cert.sum())} for p, g in pc.groupby("policy")},
                "paired_shots_to_cert": paired(pc, args.reference, "shots_to_cert", args.n_boot, rng),
                "paired_shots_to_true": paired(pc, args.reference, "shots_to_true", args.n_boot, rng),
            }
            tr.to_csv(out / f"{run.name}_trajectories_t{t}.csv", index=False)
        # coverage and detectors on unique registrations (case, path)
        u = d.drop_duplicates(["case", "path"]).copy()
        bodies = []
        for _, r in u.iterrows():
            sd = start_disagreement(r.get("start_losses"), r.get("start_dist"), args.start_dloss)
            for k in range(len(r.true_mtre)):
                bodies.append({"case": r.case, "shot": r.shot, "body": k, "true": r.true_mtre[k], "bound": r.bound[k], "maha": r.maha[k],
                               "start_dis": sd[k] if sd else np.nan,
                               "fp_corr": r.fp_corr[k] if isinstance(r.get("fp_corr"), list) else np.nan})
        b = pd.DataFrame(bodies)
        b.to_csv(out / f"{run.name}_bodies.csv", index=False)
        gross = (b.true > args.gross_mm).to_numpy()
        res["coverage"] = {"all": float((b.true <= b.bound).mean()),
                           "by_shot": {int(s): float((g.true <= g.bound).mean()) for s, g in b.groupby("shot")},
                           "non_gross": float((b.true[~gross] <= b.bound[~gross]).mean()) if (~gross).any() else None,
                           "n_body_shots": len(b), "n_gross": int(gross.sum())}
        res["detectors_auc_gross"] = {"maha": auc(b.maha.to_numpy(), gross), "start_dis": auc(b.start_dis.fillna(0).to_numpy(), gross),
                                      "neg_fp_corr": auc(-b.fp_corr.fillna(1).to_numpy(), gross)}
        summary[run.name] = res
    finish_run(out, summary)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
