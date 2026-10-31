"""M7 ablation (brief 8.2): oracle start vs the deployable registration, per policy, on the same cases.

Input: an oracle-start or oracle-basin study (experiments/m7_study.py --oracle-start / --oracle-basin) and a
matching study (the same setting; e.g. S1, or the oracle-start run for the oracle-basin one), each with
per_shot.csv; compared on their common cases ("oracle" = the first, "deployable" = the second). Per policy and
threshold t: shots until the true worst-body mTRE <= t (censored at budget + 1; random averaged over the
seeds both runs have, within a case) under each registration, and the paired difference deployable -
oracle over cases (the registration-failure cost of that policy; case-bootstrap 95% CI, Wilcoxon
signed-rank p). Also the interaction: (reference - baseline) under the deployable registration minus
(reference - baseline) under the oracle, i.e. how much registration failures change the reference
policy's advantage over each baseline (case bootstrap CI). Gross failures (true body mTRE > 5 mm) per
body registration in each run, over unique registrations (case, acquired path); false certifications
(local rule) in each run on the common cases (m7_analysis.false_cert_anatomy).
The within-run policy comparisons (paired tests, Holm) come from experiments/m7_analysis.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from experiments.m7_analysis import false_cert_anatomy, load
from x1nbv.runlog import finish_run, start_run


def shots_to_true(d: pd.DataFrame, t: float, budget: int) -> pd.DataFrame:
    """Per (case, policy): mean over seeds of the first shot with true worst-body mTRE <= t (budget + 1 if none)."""
    rows = []
    for (case, pol, seed), g in d.groupby(["case", "policy", "seed"]):
        g = g.sort_values("shot")
        hit = g.true_max <= t
        rows.append({"case": case, "policy": pol, "seed": seed, "shots": int(g.shot[hit].iloc[0]) if hit.any() else budget + 1})
    return pd.DataFrame(rows).groupby(["case", "policy"]).shots.mean().reset_index()


def boot_ci(x: np.ndarray, n_boot: int, rng: np.random.Generator) -> list[float]:
    m = rng.choice(x, (n_boot, len(x))).mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def wilcoxon_p(x: np.ndarray) -> float:
    return float(stats.wilcoxon(x, zero_method="pratt").pvalue) if np.any(x != 0) else 1.0


def gross(d: pd.DataFrame) -> dict:
    u = d.drop_duplicates(["case", "path"])
    tm = np.concatenate([np.asarray(v, dtype=float) for v in u.true_mtre])
    return {"n_body_registrations": int(len(tm)), "gross_gt5mm_rate": float((tm > 5).mean()),
            "by_shot": {int(s): float((np.concatenate([np.asarray(v, dtype=float) for v in g.true_mtre]) > 5).mean()) for s, g in u.groupby("shot")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--deployable", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", type=float, nargs="*", default=[2.0, 1.0, 3.0])
    ap.add_argument("--reference", default="minimax")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    O, D = Path(args.oracle), Path(args.deployable)
    co = yaml.safe_load((O / "config.yaml").read_text(encoding="utf-8"))
    cd = yaml.safe_load((D / "config.yaml").read_text(encoding="utf-8"))
    if not (co.get("oracle_start") or co.get("oracle_basin")):
        raise SystemExit(f"{O} is not an oracle-start or oracle-basin run")
    budget = int(co["budget"])
    if int(cd["budget"]) != budget:
        raise SystemExit("budgets differ")
    do, dd = load(O), load(D)
    cases = sorted(set(do.case) & set(dd.case))
    pols = sorted(set(do.policy) & set(dd.policy))
    seeds = {p: sorted(set(do[do.policy == p].seed) & set(dd[dd.policy == p].seed)) for p in pols}
    keep = lambda d: d[d.case.isin(cases) & d.apply(lambda r: r.policy in pols and r.seed in seeds[r.policy], axis=1)]
    do, dd = keep(do), keep(dd)
    summary: dict = {"oracle": str(O), "deployable": str(D), "cases": cases, "n_cases": len(cases), "policies": pols,
                     "seeds": {p: [int(s) for s in v] for p, v in seeds.items()},
                     "gross": {"oracle": gross(do), "deployable": gross(dd)}}
    for t in args.thresholds:
        so = shots_to_true(do, t, budget).pivot(index="case", columns="policy", values="shots")
        sd = shots_to_true(dd, t, budget).pivot(index="case", columns="policy", values="shots")
        so.to_csv(out / f"oracle_shots_to_true_t{t}.csv")
        sd.to_csv(out / f"deployable_shots_to_true_t{t}.csv")
        res: dict = {"per_policy": {}, "interaction": {}}
        for p in pols:
            diff = (sd[p] - so[p]).to_numpy()
            res["per_policy"][p] = {"oracle_mean": float(so[p].mean()), "deployable_mean": float(sd[p].mean()),
                                    "oracle_reached": float((so[p] <= budget).mean()), "deployable_reached": float((sd[p] <= budget).mean()),
                                    "failure_cost_mean": float(diff.mean()), "failure_cost_ci95": boot_ci(diff, args.n_boot, rng),
                                    "failure_cost_wilcoxon_p": wilcoxon_p(diff)}
        ref = args.reference
        for p in pols:
            if p == ref:
                continue
            a_d = (sd[ref] - sd[p]).to_numpy()
            a_o = (so[ref] - so[p]).to_numpy()
            res["interaction"][p] = {"advantage_deployable": float(a_d.mean()), "advantage_oracle": float(a_o.mean()),
                                     "advantage_oracle_ci95": boot_ci(a_o, args.n_boot, rng),
                                     "difference": float((a_d - a_o).mean()), "difference_ci95": boot_ci(a_d - a_o, args.n_boot, rng)}
        res["false_cert"] = {"oracle": false_cert_anatomy(do, t), "deployable": false_cert_anatomy(dd, t)}
        summary[f"t={t}"] = res
    finish_run(out, summary)
    for t in args.thresholds:
        r = summary[f"t={t}"]
        print(f"t={t}: " + "; ".join(f"{p} oracle {v['oracle_mean']:.2f} deployable {v['deployable_mean']:.2f}" for p, v in r["per_policy"].items()))
    print(json.dumps(summary["gross"], indent=1)[:600])


if __name__ == "__main__":
    main()
