"""S5 (persistent model error: registration model from a perturbed segmentation) against S1 on the same cases and
policies (exploratory; design and readings fixed before running, DECISIONS 2026-11-01).

S1 is restricted to S5's cases and policies (minimax, A-opt, fixed, max angle, random with S5's seeds). For both:
  - coverage of the calibrated 95% bounds over unique registrations (case, acquired views), unflagged fragments,
    all and within 5 mm of the truth; gross rate (> 5 mm) from the second view on;
  - first 2 mm certificates under the local and the stable rule on the common five-shot horizon (as
    experiments/m7_stop_rules.py): correct / false (2-5 mm, > 5 mm) / none, false share with a case-bootstrap CI,
    minimax's outcomes with an exact CI;
  - detection (experiments/m7_failure_detection.py): AUC of the shift and of the bound, all fragments and those with
    a bound <= 2 mm; the stability check's sensitivity / specificity.
Pre-stated readings: (a) robust if the stable rule's false share <= 10% and the coverage within 5 mm >= 85%;
(b) degraded otherwise.

Writes results/m7_s5_compare/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.m7_analysis import load
from experiments.m7_failure_detection import analyse, fragment_table
from experiments.m7_stop_rules import boot_pooled, first_certificates, rule_summary
from x1nbv.runlog import finish_run, start_run


def coverage(d: pd.DataFrame, gross: float) -> dict:
    u = d.drop_duplicates(["case", "path"])
    rows = [(r.shot, t, b, k in (set(r.flagged) if isinstance(r.flagged, list) else set()))
            for r in u.itertuples() for k, (t, b) in enumerate(zip(r.true_mtre, r.bound))]
    F = pd.DataFrame(rows, columns=["shot", "true", "bound", "flagged"])
    un = F[~F.flagged]
    ng = un[un.true <= gross]
    later = F[F.shot >= 2]
    return {"n_fragment_registrations": int(len(F)), "coverage_unflagged": float((un.true <= un.bound).mean()),
            "coverage_unflagged_nongross": float((ng.true <= ng.bound).mean()),
            "gross_rate_shot2plus": float((later.true > gross).mean()), "median_bound_unflagged": float(un.bound.median())}


def study(d: pd.DataFrame, args, rng: np.random.Generator) -> dict:
    t, H = args.t, args.horizon
    tr, _ = first_certificates(d, t, H)
    out: dict = {"n_cases": int(d.case.nunique()), "n_trajectories": int(len(tr)), "coverage": coverage(d, args.gross_mm), "stop": {}}
    for r in ("local", "stable"):
        pooled = rule_summary(tr, r, t, H, args.gross_mm)
        pooled.update(boot_pooled(tr, r, t, H, args.n_boot, rng))
        out["stop"][r] = {"pooled": pooled, "minimax": rule_summary(tr[tr.policy == "minimax"], r, t, H, args.gross_mm)}
    keys = set(zip(d.case[d.policy == "minimax"], d.path[d.policy == "minimax"]))
    det = analyse(fragment_table(d), args.n_boot, rng, t, args.gross_mm, keys)
    out["detection"] = {"n_fragments": det["n_fragments"], "gross_rate": det["gross_rate"],
                        "auc": {s: det["signals"][s]["auc"] for s in ("shift", "instability", "local_bound", "ambiguity", "prior_distance")},
                        "auc_ci95": {s: det["signals"][s]["ci95"] for s in ("shift", "local_bound")},
                        "stratum_auc": {s: det["confident_stratum"]["signals"][s]["auc"] for s in ("shift", "local_bound")},
                        "stratum_n": det["confident_stratum"]["n"], "stratum_gross": det["confident_stratum"]["n_gross"],
                        "confident_fraction_of_gross": det["confident_failures"]["fraction_of_gross"],
                        "instability": det["rules"]["instability"], "flags": det["rules"]["flags"],
                        "confident_caught_by_instability": det["confident_failures"]["caught_by_instability"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5", default="results/m7_s5")
    ap.add_argument("--s1", default="results/m7_s1")
    ap.add_argument("--out", default="results/m7_s5_compare")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--gross-mm", type=float, default=5.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    s5 = load(Path(args.s5))
    s1 = load(Path(args.s1))
    pol = sorted(s5.policy.unique())
    seeds = sorted(s5[s5.policy == "random"].seed.unique())
    s1 = s1[s1.case.isin(set(s5.case)) & s1.policy.isin(pol) & ((s1.policy != "random") | s1.seed.isin(seeds))]
    res = {"cases": sorted(s5.case.unique().tolist()), "policies": pol, "random_seeds": [int(x) for x in seeds],
           "s5": study(s5, args, rng), "s1_same": study(s1, args, rng)}
    st = res["s5"]["stop"]["stable"]["pooled"]["false_share"]
    cv = res["s5"]["coverage"]["coverage_unflagged_nongross"]
    res["reading"] = "a (robust)" if (st <= 0.10 and cv >= 0.85) else "b (degraded)"
    finish_run(out, res)
    for k in ("s1_same", "s5"):
        x = res[k]
        print(f"== {k}: {x['n_cases']} cases, {x['n_trajectories']} trajectories; coverage {x['coverage']}")
        for r, v in x["stop"].items():
            p, m = v["pooled"], v["minimax"]
            print(f"   {r}: correct {p['n_correct']} false {p['n_false']} ({p['n_false_t_to_gross']} 2-5, {p['n_false_gross']} >5) none {p['n_none']} "
                  f"share {p['false_share']:.1%} {p['false_share_ci95']}; minimax {m['n_correct']}/{m['n_false']}/{m['n_none']} {m['false_share_cp95']}")
        print("   detection", json.dumps({k2: v2 for k2, v2 in x["detection"].items() if k2 not in ("instability", "flags")}),
              "instab", round(x["detection"]["instability"]["sensitivity"], 3), round(x["detection"]["instability"]["specificity"], 3))
    print("reading:", res["reading"])


if __name__ == "__main__":
    main()
