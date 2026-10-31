"""How much could a better second view help? (exploratory, offline; S1)

Every S1 trajectory starts with AP, so each case has many registered two-view sets (AP + v): one per policy and
random seed. For each case: the true worst-fragment mTRE after AP + v for every second view v registered (unique
registrations), the views' angular separation from AP, and which policies chose v. Reported over cases:
- the fraction of cases with a true worst-fragment mTRE <= t after two views, for each policy's second view
  (random: mean over seeds) and for the best registered second view (an optimistic bound: the best of several
  noisy outcomes, chosen with the truth), with the best of the random policy's own draws as a reference for
  that selection effect;
- the median, over cases, of the best, median and worst true error among the registered second views;
- the true error by angular separation from AP (all registered second views pooled).

Writes results/m7_second_view/summary.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.m7_analysis import load
from x1nbv.plan.candidates import view_angle_deg
from x1nbv.runlog import finish_run, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/m7_s1")
    ap.add_argument("--out", default="results/m7_second_view")
    ap.add_argument("--t", type=float, nargs="*", default=[2.0, 1.0])
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    d = load(Path(args.run))
    s2 = d[d.shot == 2].copy()
    s2["v2"] = s2.views.apply(lambda v: tuple(v[1]))
    s2["sep"] = s2.v2.apply(lambda v: view_angle_deg(v, (0.0, 0.0)))
    u = s2.drop_duplicates(["case", "path"])
    res: dict = {"n_cases": int(s2.case.nunique()), "second_views_per_case": {
        "median": float(u.groupby("case").size().median()), "min": int(u.groupby("case").size().min()), "max": int(u.groupby("case").size().max())}}
    for t in args.t:
        pol = {}
        for p, g in s2.groupby("policy"):
            pol[p] = float((g.true_max <= t).groupby(g.case).mean().mean())  # random: mean over seeds within a case
        best = u.groupby("case").true_max.min()
        # selection-bias reference: the best of the random policy's draws alone (5 seeds = 5 random second views)
        rnd = s2[s2.policy == "random"].groupby("case").true_max.min()
        res[f"t={t}"] = {"fraction_cases_true_le_t_after_two_views": pol, "best_registered": float((best <= t).mean()),
                         "best_of_random_draws": float((rnd <= t).mean())}
    g = u.groupby("case").true_max
    res["true_after_two_views_median_over_cases"] = {"best": float(g.min().median()), "median": float(g.median().median()),
                                                     "worst": float(g.max().median())}
    bins = [0, 15, 30, 45, 64]
    u = u.assign(sep_bin=pd.cut(u.sep, bins, right=False))
    res["by_separation_from_AP"] = {str(k): {"n": int(len(x)), "median_true": float(x.true_max.median()), "frac_le_2mm": float((x.true_max <= 2).mean())}
                                    for k, x in u.groupby("sep_bin", observed=True)}
    finish_run(out, res)
    import json

    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
