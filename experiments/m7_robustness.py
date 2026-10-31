"""Robustness and sensitivity analyses of the M7 endpoints (offline, from the logged shots; exploratory unless
stated). They answer points the pre-specified analysis (experiments/m7_analysis.py) leaves open:

1. Common horizon. The fixed protocol has 5 views (it stops when exhausted) but the pre-specified analysis
   censors every policy at budget + 1 = 7, so a fixed-protocol trajectory that fails by shot 5 scores 7 while
   other policies get a sixth shot. Here every trajectory is truncated at H = 5 shots and censored at 6
   (S1-S3 and the oracle ablations): minimax minus each baseline (as m7_analysis), both endpoints, local and
   stable certification.
   Also at H: shots to a correct certification (see 3) and the stop statistics of 3. Curves over the full budget
   (fraction of cases reaching each endpoint by each shot) for the figures.
2. Every policy against the fixed protocol (policy - fixed, Holm over the policies), at H = 5, true error and
   certification (local rule): which criteria reach the endpoints sooner than the clinical protocol.
3. Stop decisions (both rules, full budget): among trajectories that certify, the fraction whose first
   certificate is false ("false at stop") and the true worst-fragment mTRE at the first certificate (median,
   90th percentile); shots to a correct certification (the first certificate counts only if it is correct,
   otherwise the trajectory is censored at budget + 1) with minimax minus each baseline.
4. Flags: certification by the bound alone (no implausible / ambiguous flags) against the local rule: certified
   and false certified registrations (unique per case and acquired path).
5. Gross failures (> 5 mm) at shot 1 (one view: depth from the prior only) and at shots >= 2.
6. Real images (S4): PolyPose's pairs have 2 views, so they are compared at a 2-shot horizon (fraction of
   trajectories certified / true <= t by shot 2); and per specimen (mean over its starting poses, random over
   seeds), since the 4 starting poses of a specimen are not independent cases: minimax minus each baseline per
   specimen and the number of specimens on which minimax needs fewer / equal / more shots.

Writes results/m7_robustness/summary.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.m7_analysis import certify, holm, load, paired, trajectories
from x1nbv.runlog import finish_run, start_run


def per_case(tr: pd.DataFrame) -> pd.DataFrame:
    return tr.groupby(["case", "policy"]).agg(shots_to_true=("shots_to_true", "mean"), shots_to_cert=("shots_to_cert", "mean"),
                                              shots_to_correct=("shots_to_correct", "mean")).reset_index()


def with_correct(tr: pd.DataFrame, t: float, budget: int) -> pd.DataFrame:
    ok = tr.true_at_cert <= t
    return tr.assign(shots_to_correct=np.where(ok, tr.shots_to_cert, budget + 1))


def versus(pc: pd.DataFrame, ref: str, col: str, n_boot: int, rng: np.random.Generator) -> dict:
    """policy - ref for every policy (negative: the policy needs fewer shots than ref), Holm over the policies."""
    p = paired(pc, ref, col, n_boot, rng)  # ref - policy
    return {k: {"mean_diff": -v["mean_diff"], "ci95": [-v["ci95"][1], -v["ci95"][0]], "holm_p": v["holm_p"],
                "wilcoxon_p": v["wilcoxon_p"], "n_cases": v["n_cases"]} for k, v in p.items()}


def stop_stats(tr: pd.DataFrame, t: float) -> dict:
    out = {}
    for pol, g in tr.groupby("policy"):
        c = g[g.true_at_cert.notna()]
        out[pol] = {"n_traj": int(len(g)), "n_certified": int(len(c)),
                    "certified_frac": float(len(c) / len(g)),
                    "false_at_stop": float((c.true_at_cert > t).mean()) if len(c) else None,
                    "n_false_at_stop": int((c.true_at_cert > t).sum()),
                    "true_at_stop_median": float(c.true_at_cert.median()) if len(c) else None,
                    "true_at_stop_p90": float(c.true_at_cert.quantile(0.9)) if len(c) else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/m7_s1", "results/m7_s2", "results/m7_s3", "results/m7_oracle",
                                                  "results/m7_oracle_basin", "results/m7_deepfluoro_planning"])
    ap.add_argument("--real", default="results/m7_deepfluoro_planning")
    ap.add_argument("--out", default="results/m7_robustness")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    t, H = args.t, args.horizon
    summary: dict = {}
    for run in map(Path, args.runs):
        budget = int(yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["budget"])
        d = load(run)
        res: dict = {"budget": budget, "horizon": H}
        # 1-2: common horizon
        dh = d[d.shot <= H]  # (S4: budget 5 = H, nothing truncated)
        for rule in ("local", "stable"):
            tr = with_correct(trajectories(dh, t, H, rule), t, H)
            pc = per_case(tr)
            r = {"mean": {p: {"true": float(g.shots_to_true.mean()), "cert": float(g.shots_to_cert.mean())} for p, g in pc.groupby("policy")},
                 "reached_within": {p: {"true": float((g.shots_to_true <= H).groupby(g.case).mean().mean()),
                                        "cert": float((g.shots_to_cert <= H).groupby(g.case).mean().mean())} for p, g in tr.groupby("policy")},
                 "minimax_vs_cert": paired(pc, "minimax", "shots_to_cert", args.n_boot, rng),
                 "minimax_vs_correct": paired(pc, "minimax", "shots_to_correct", args.n_boot, rng),
                 "mean_correct": {p: float(g.shots_to_correct.mean()) for p, g in pc.groupby("policy")},
                 "stop": stop_stats(tr, t)}
            if rule == "local":
                r["minimax_vs_true"] = paired(pc, "minimax", "shots_to_true", args.n_boot, rng)
                if "fixed" in pc.policy.values:
                    r["vs_fixed_true"] = versus(pc, "fixed", "shots_to_true", args.n_boot, rng)
                    r["vs_fixed_cert"] = versus(pc, "fixed", "shots_to_cert", args.n_boot, rng)
            res[f"horizon_{rule}"] = r
        # curves over the full budget: fraction of cases (random: mean over seeds) whose endpoint is reached by
        # each shot, drawn up to each policy's last acquired shot (fixed protocol 5, PolyPose pairs 2)
        res["n_shots"] = {p: int(g.shot.max()) for p, g in d.groupby("policy")}
        res["curves"] = {}
        # 3: stop decisions over the full budget
        for rule in ("local", "stable"):
            tr = with_correct(trajectories(d, t, budget, rule), t, budget)
            for col, name in ((("shots_to_true", "true"),) if rule == "local" else ()) + (("shots_to_cert", f"cert_{rule}"),
                                                                                            ("shots_to_correct", f"correct_{rule}")):
                res["curves"][name] = {p: [float((g[col] <= s).groupby(g.case).mean().mean()) for s in range(1, budget + 1)]
                                       for p, g in tr.groupby("policy")}
            pc = per_case(tr)
            res[f"stop_{rule}"] = {"per_policy": stop_stats(tr, t),
                                   "mean_shots_to_correct": {p: float(g.shots_to_correct.mean()) for p, g in pc.groupby("policy")},
                                   "minimax_vs_correct": paired(pc, "minimax", "shots_to_correct", args.n_boot, rng)}
        # 4: flags
        u = d.drop_duplicates(["case", "path"]).copy()
        loc = certify(u, t, "local")
        bound_only = u.case_bound <= t
        res["flags"] = {"n_registrations": int(len(u)),
                        "certified_local": int(loc.sum()), "false_local": int((loc & (u.true_max > t)).sum()),
                        "certified_bound_only": int(bound_only.sum()), "false_bound_only": int((bound_only & (u.true_max > t)).sum())}
        # 5: gross by shot
        rows = [(r.shot, tm) for _, r in u.iterrows() for tm in r.true_mtre]
        g = pd.DataFrame(rows, columns=["shot", "true"])
        res["gross"] = {"shot1": float((g.true[g.shot == 1] > 5).mean()), "shot2plus": float((g.true[g.shot >= 2] > 5).mean()),
                        "n_shot1": int((g.shot == 1).sum()), "n_shot2plus": int((g.shot >= 2).sum())}
        summary[run.name] = res
    # oracle ablations: S1 (deployable) on the same cases at the common horizon, and the failure cost per policy
    s1 = load(Path("results/m7_s1"))
    for name in [k for k in summary if k.startswith("m7_oracle")]:
        cases = set(load(Path("results") / name).case.unique())
        tr = trajectories(s1[s1.case.isin(cases) & (s1.shot <= H)], t, H)
        dep = per_case(with_correct(tr, t, H)).groupby("policy").shots_to_true.mean()
        orc = summary[name]["horizon_local"]["mean"]
        summary[name]["deployable_same_cases"] = {p: {"deployable_true": float(dep[p]), "oracle_true": orc[p]["true"],
                                                      "failure_cost": float(dep[p] - orc[p]["true"])} for p in orc}
    # 6: real images
    run = Path(args.real)
    budget = int(yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["budget"])
    d = load(run)
    tr = trajectories(d, t, budget)
    real: dict = {"cases": sorted(tr.case.unique().tolist())}
    real["two_shot"] = {p: {"cert_by_2": float((g.shots_to_cert <= 2).groupby(g.case).mean().mean()),
                            "true_by_2": float((g.shots_to_true <= 2).groupby(g.case).mean().mean())} for p, g in tr.groupby("policy")}
    spec = tr.assign(specimen=tr.case.astype(str).str.extract(r"(subject\d+|\d+)", expand=False))
    real["specimen_of_case"] = dict(zip(spec.case.astype(str), spec.specimen))
    ps = spec.groupby(["specimen", "policy"]).agg(shots_to_cert=("shots_to_cert", "mean"), shots_to_true=("shots_to_true", "mean")).reset_index()
    w = ps.pivot(index="specimen", columns="policy", values="shots_to_cert")
    real["per_specimen_cert"] = w.round(4).to_dict()
    real["minimax_minus_by_specimen"] = {}
    for p in w.columns:
        if p == "minimax":
            continue
        dd = (w["minimax"] - w[p]).dropna()
        real["minimax_minus_by_specimen"][p] = {"mean": float(dd.mean()), "fewer": int((dd < 0).sum()), "equal": int((dd == 0).sum()),
                                                "more": int((dd > 0).sum()), "n_specimens": int(len(dd))}
    summary["real"] = real
    finish_run(out, summary)
    s1 = summary["m7_s1"]
    print("S1 horizon minimax-fixed cert", {k: round(v, 2) if isinstance(v, float) else v for k, v in s1["horizon_local"]["minimax_vs_cert"]["fixed"].items()})
    print("S1 horizon minimax-fixed true", s1["horizon_local"]["minimax_vs_true"]["fixed"])
    print("S1 vs fixed true:", {p: (round(v["mean_diff"], 2), round(v["holm_p"], 3)) for p, v in s1["horizon_local"]["vs_fixed_true"].items()})
    for k in ("m7_oracle", "m7_oracle_basin"):
        print(k, "vs fixed true:", {p: (round(v["mean_diff"], 2), round(v["holm_p"], 3)) for p, v in summary[k]["horizon_local"]["vs_fixed_true"].items()})
    print("S1 false at stop local:", {p: (v["n_false_at_stop"], v["n_certified"], round(v["false_at_stop"] or 0, 2)) for p, v in s1["stop_local"]["per_policy"].items()})
    print("S1 false at stop stable:", {p: (v["n_false_at_stop"], v["n_certified"]) for p, v in s1["stop_stable"]["per_policy"].items()})
    print("S1 correct-cert minimax-:", {p: (round(v["mean_diff"], 2), round(v["holm_p"], 3)) for p, v in s1["stop_local"]["minimax_vs_correct"].items()})
    print("S1 flags", s1["flags"], "gross", s1["gross"])
    print("real two-shot", real["two_shot"])
    print("real by specimen", real["minimax_minus_by_specimen"])


if __name__ == "__main__":
    main()
