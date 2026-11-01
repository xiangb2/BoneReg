"""Stop-rule controls (exploratory; DECISIONS 2026-10-31, after an internal review): is the stable rule's
reduction of false stops more than the effect of stopping later?

On the common five-shot horizon (as experiments/m7_robustness.py), every trajectory's first certificate under:
  local       calibrated worst-fragment (case) bound <= t and no flagged fragment (pre-specified)
  local_from3 local, but no stop before shot 3 (pure delay control: the stable rule cannot stop at shot 1)
  local_twice local at this shot and at the previous shot of the same trajectory (repetition without the
              shift test)
  stable      local, and adding the newest view moved no fragment beyond its calibrated bound (pre-specified)
Per policy and pooled over the policies of a setting (random views: every seed's trajectory): trajectories,
certified, false first certificates (true worst-fragment mTRE > t at the first certificate), correct first
certificates, mean shots to a correct certificate (per case, random averaged over seeds; a false or missing
certificate counts as horizon + 1). Pooled false share (false / certified) and per-trajectory rates with a
case-bootstrap 95% CI (cases resampled; all trajectories of a case move together, since policies share
registrations). Policies that share a registration are not independent; the pool is descriptive.

Writes results/m7_stop_rules/summary.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.m7_analysis import certify, load
from x1nbv.runlog import finish_run, start_run

RULES = ["local", "local_from3", "local_twice", "stable"]


def first_certificates(d: pd.DataFrame, t: float, H: int) -> pd.DataFrame:
    d = d[d.shot <= H].copy()
    d["c_local"] = certify(d, t, "local")
    d["c_stable"] = certify(d, t, "stable")
    rows = []
    for (case, pol, seed), g in d.groupby(["case", "policy", "seed"]):
        g = g.sort_values("shot")
        loc = g.c_local.to_numpy()
        shots = g.shot.to_numpy()
        prev = np.concatenate([[False], loc[:-1]]) & (np.diff(np.concatenate([[0], shots])) == 1)
        masks = {"local": loc, "local_from3": loc & (shots >= 3), "local_twice": loc & prev, "stable": g.c_stable.to_numpy()}
        row = {"case": case, "policy": pol, "seed": seed}
        for r, m in masks.items():
            if m.any():
                i = int(np.flatnonzero(m)[0])
                row[f"{r}_shot"], row[f"{r}_true"] = int(shots[i]), float(g.true_max.iloc[i])
            else:
                row[f"{r}_shot"], row[f"{r}_true"] = H + 1, np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def rule_summary(tr: pd.DataFrame, r: str, t: float, H: int) -> dict:
    cert = tr[f"{r}_shot"] <= H
    false = cert & (tr[f"{r}_true"] > t)
    correct = cert & ~false
    shots_correct = np.where(correct, tr[f"{r}_shot"], H + 1)
    pc = tr.assign(sc=shots_correct).groupby("case").sc.mean()
    return {"n_traj": int(len(tr)), "n_certified": int(cert.sum()), "n_false": int(false.sum()), "n_correct": int(correct.sum()),
            "false_share": float(false.sum() / max(cert.sum(), 1)), "mean_shots_to_correct": float(pc.mean()),
            "mean_shots_to_cert": float(tr.assign(s=tr[f"{r}_shot"]).groupby("case").s.mean().mean())}


def boot_pooled(tr: pd.DataFrame, r: str, t: float, H: int, n_boot: int, rng: np.random.Generator) -> dict:
    cases = tr.case.unique()
    by = {c: g for c, g in tr.groupby("case")}
    fs, fr, cr = [], [], []
    for _ in range(n_boot):
        g = pd.concat([by[c] for c in rng.choice(cases, len(cases))])
        cert = g[f"{r}_shot"] <= H
        false = cert & (g[f"{r}_true"] > t)
        fs.append(false.sum() / max(cert.sum(), 1))
        fr.append(false.mean())
        cr.append((cert & ~false).mean())
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]  # noqa: E731
    return {"false_share_ci95": q(fs), "false_per_traj_ci95": q(fr), "correct_per_traj_ci95": q(cr)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/m7_s1", "results/m7_s3", "results/m7_s2", "results/m7_deepfluoro_planning"])
    ap.add_argument("--out", default="results/m7_stop_rules")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    t, H = args.t, args.horizon
    summary: dict = {}
    for run in map(Path, args.runs):
        d = load(run)
        d = d[d.policy != "polypose"]  # two-view pairs, compared separately
        tr = first_certificates(d, t, H)
        res: dict = {"n_cases": int(tr.case.nunique()), "rules": {}}
        for r in RULES:
            pol = {p: rule_summary(g, r, t, H) for p, g in tr.groupby("policy")}
            pooled = rule_summary(tr, r, t, H)
            pooled.update(boot_pooled(tr, r, t, H, args.n_boot, rng))
            pooled["per_traj_false"] = pooled["n_false"] / pooled["n_traj"]
            pooled["per_traj_correct"] = pooled["n_correct"] / pooled["n_traj"]
            shares = [v["false_share"] for v in pol.values() if v["n_certified"] > 0]
            pooled["policy_false_share_range"] = [float(min(shares)), float(max(shares))] if shares else None
            res["rules"][r] = {"pooled": pooled, "per_policy": pol}
        summary[run.name] = res
    finish_run(out, summary)
    for name, res in summary.items():
        print(f"== {name} ({res['n_cases']} cases)")
        for r, v in res["rules"].items():
            p = v["pooled"]
            print(f"  {r:12s} certified {p['n_certified']:4d}/{p['n_traj']} false {p['n_false']:3d} ({p['false_share']:.1%} "
                  f"[{p['false_share_ci95'][0]:.1%}, {p['false_share_ci95'][1]:.1%}]) correct {p['n_correct']:4d} "
                  f"policy range {p['policy_false_share_range']}  minimax: {v['per_policy'].get('minimax', {}).get('n_false')}/"
                  f"{v['per_policy'].get('minimax', {}).get('n_certified')} correct {v['per_policy'].get('minimax', {}).get('n_correct')} "
                  f"shots-to-correct {v['per_policy'].get('minimax', {}).get('mean_shots_to_correct', float('nan')):.2f}; fixed "
                  f"{v['per_policy'].get('fixed', {}).get('n_false')}/{v['per_policy'].get('fixed', {}).get('n_certified')} correct "
                  f"{v['per_policy'].get('fixed', {}).get('n_correct')}")


if __name__ == "__main__":
    main()
