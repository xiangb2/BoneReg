"""Supplementary M7 analyses (offline, from the logged shots; no new registrations).

1. Stable certification rule, paired: minimax minus every other policy on shots to certification under the
   stable rule (DECISIONS 2026-10-29, "Sequential stability rule"; m7_analysis reports its per-policy means
   only), at every threshold, with the same statistics as m7_analysis (case-bootstrap 95% CI, Wilcoxon
   signed-rank, Holm over the baselines). Own random stream, so m7_analysis's intervals are unchanged.
2. Number of moving fragments K (exploratory, S1): cases split into K <= 3, K = 4, K >= 5; per stratum the
   per-policy mean shots to true <= t and to certification (local rule), and minimax minus the fixed
   protocol and minus D-optimal design (bootstrap CI, unadjusted Wilcoxon p; descriptive only).

Writes results/m7_supplement_analysis/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from experiments.m7_analysis import load, paired, trajectories
from x1nbv.runlog import finish_run, start_run

K_STRATA = {"K<=3": (1, 3), "K=4": (4, 4), "K>=5": (5, 99)}


def per_case(tr: pd.DataFrame) -> pd.DataFrame:
    """Random averaged over its seeds within a case (as m7_analysis)."""
    return tr.groupby(["case", "policy"]).agg(shots_to_true=("shots_to_true", "mean"),
                                              shots_to_cert=("shots_to_cert", "mean")).reset_index()


def diff_stats(pc: pd.DataFrame, ref: str, other: str, col: str, n_boot: int, rng: np.random.Generator) -> dict:
    w = pc.pivot(index="case", columns="policy", values=col)
    if ref not in w or other not in w:
        return {}
    d = (w[ref] - w[other]).dropna().to_numpy()
    boot = rng.choice(d, (n_boot, len(d))).mean(1)
    p = float(stats.wilcoxon(d, zero_method="pratt").pvalue) if np.any(d != 0) else 1.0
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "wilcoxon_p_unadjusted": p, "n_cases": int(len(d))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/m7_s1", "results/m7_s2", "results/m7_s3", "results/m7_deepfluoro_planning"])
    ap.add_argument("--k-run", default="results/m7_s1")
    ap.add_argument("--out", default="results/m7_supplement_analysis")
    ap.add_argument("--thresholds", type=float, nargs="*", default=[2.0, 1.0, 3.0])
    ap.add_argument("--reference", default="minimax")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    summary: dict = {"stable_paired": {}, "k_strata": {}}
    data = {}
    for run in map(Path, args.runs):
        budget = int(yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["budget"])
        d = data[run.as_posix()] = (load(run), budget)
        res = {}
        for t in args.thresholds:
            pc = per_case(trajectories(d[0], t, budget, "stable"))
            res[f"t={t}"] = {"mean_shots_to_cert": {p: float(g.shots_to_cert.mean()) for p, g in pc.groupby("policy")},
                             "paired_shots_to_cert": paired(pc, args.reference, "shots_to_cert", args.n_boot, rng)}
        summary["stable_paired"][run.name] = res
    d, budget = data[args.k_run] if args.k_run in data else (load(Path(args.k_run)), None)
    K = d.groupby("case").K.first()
    for t in args.thresholds:
        pc = per_case(trajectories(d, t, budget))
        res = {}
        for name, (lo, hi) in K_STRATA.items():
            cases = K[(K >= lo) & (K <= hi)].index
            g = pc[pc.case.isin(cases)]
            res[name] = {"n_cases": int(len(cases)),
                         "mean_shots_to_true": {p: float(x.shots_to_true.mean()) for p, x in g.groupby("policy")},
                         "mean_shots_to_cert": {p: float(x.shots_to_cert.mean()) for p, x in g.groupby("policy")},
                         "diff": {f"{col}_vs_{o}": diff_stats(g, args.reference, o, col, args.n_boot, rng)
                                  for col in ("shots_to_true", "shots_to_cert") for o in ("fixed", "dopt")}}
        summary["k_strata"][f"t={t}"] = res
    finish_run(out, summary)
    for run, res in summary["stable_paired"].items():
        T = res["t=2.0"]
        print(run, "stable 2 mm:", "; ".join(f"{p} {v['mean_diff']:+.2f} Holm {v['holm_p']:.3f}" for p, v in T["paired_shots_to_cert"].items()))
    for name, v in summary["k_strata"]["t=2.0"].items():
        print(name, v["n_cases"], {k: (round(x["mean_diff"], 2), [round(c, 2) for c in x["ci95"]]) for k, x in v["diff"].items() if x})


if __name__ == "__main__":
    main()
