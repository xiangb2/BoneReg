"""Stop-rule controls (exploratory; DECISIONS 2026-10-31 and 2026-11-01, after internal and outside reviews): is
the stable rule's reduction of false stops more than the effect of stopping later, and how do stop rules built
on the other run-time signals compare at the same acceptance?

On the common five-shot horizon (as experiments/m7_robustness.py), every trajectory's first certificate under:
  local       calibrated worst-fragment (case) bound <= t and no flagged fragment (pre-specified)
  local_from3 local, but no stop before shot 3 (pure delay control: the stable rule cannot stop at shot 1)
  local_twice local at this shot and at the previous shot of the same trajectory (repetition without the
              shift test)
  stable      local, and adding the newest view moved no fragment beyond its calibrated bound (pre-specified)
  matched_<signal>  local, and the largest value of a run-time signal over the fragments at most a threshold
              chosen so that as many trajectories certify (pooled over the setting's policies) as under the
              stable rule: shift (mm; no stop at shot 1, like the stable rule), ambiguity (minus the objective
              gap), prior distance, start disagreement, local misfit (minus the footprint gradient correlation).
              The threshold is set on these data to match acceptance, so these rules are descriptive.
Per policy and pooled over the policies of a setting (random views: every seed's trajectory): trajectories,
certified, false first certificates (true worst-fragment mTRE > t at the first certificate; split into
t-5 mm and > 5 mm), correct first certificates, no certificate within the horizon, mean shot of the first
certificate among certified trajectories, mean shots to a correct certificate (per case, random averaged over
seeds; a false or missing certificate counts as horizon + 1). Per policy: exact (Clopper-Pearson) 95% CI of
the false share. Pooled: false share with a case-bootstrap 95% CI (cases resampled; all trajectories of a case
move together, since policies share registrations), and the equal-weight mean of the per-policy false shares
(random counts once) with its case-bootstrap CI. Policies that share a registration are not independent; the
pool is descriptive.

Writes results/m7_stop_rules/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.m7_analysis import certify, load
from x1nbv.runlog import finish_run, start_run

RULES = ["local", "local_from3", "local_twice", "stable"]
SIGNALS = ["shift", "ambiguity", "prior_distance", "start_disagreement", "local_misfit"]


def _js(v):
    return json.loads(v) if isinstance(v, str) else v


def shot_signals(d: pd.DataFrame) -> pd.DataFrame:
    """Per shot, the largest value over the fragments of each run-time signal (higher = more suspicious)."""
    def mx(xs):
        xs = [x for x in (xs or []) if x is not None and np.isfinite(x)]
        return max(xs) if xs else np.nan

    out = pd.DataFrame(index=d.index)
    out["shift"] = [mx(s) if isinstance(s, list) and sh >= 2 else np.nan for s, sh in zip(d.shift_from_previous, d.shot)]
    out["ambiguity"] = [mx([-min(float(g), 1e6) for g in gap]) if isinstance(gap, list) else -1e6 for gap in d.ambiguity_gap]
    out["prior_distance"] = [mx(m) if isinstance(m, list) else np.nan for m in d.maha]
    sd = [_js(v) for v in d.start_dist]
    out["start_disagreement"] = [mx([max(col) for col in zip(*s)]) if s else 0.0 for s in sd]
    fp = [_js(v) for v in d.fp_corr]
    out["local_misfit"] = [mx([-float(x) for x in f]) if isinstance(f, list) else np.nan for f in fp]
    return out


def first_certificates(d: pd.DataFrame, t: float, H: int, thresholds: dict | None = None) -> pd.DataFrame:
    d = d[d.shot <= H].copy()
    d["c_local"] = certify(d, t, "local")
    d["c_stable"] = certify(d, t, "stable")
    sig = shot_signals(d)
    for s in SIGNALS:
        d[f"sig_{s}"] = sig[s]
    rows = []
    for (case, pol, seed), g in d.groupby(["case", "policy", "seed"]):
        g = g.sort_values("shot")
        loc = g.c_local.to_numpy()
        shots = g.shot.to_numpy()
        prev = np.concatenate([[False], loc[:-1]]) & (np.diff(np.concatenate([[0], shots])) == 1)
        masks = {"local": loc, "local_from3": loc & (shots >= 3), "local_twice": loc & prev, "stable": g.c_stable.to_numpy()}
        for s, thr in (thresholds or {}).items():
            v = g[f"sig_{s}"].to_numpy(dtype=float)
            masks[f"matched_{s}"] = loc & np.isfinite(v) & (v <= thr)
        row = {"case": case, "policy": pol, "seed": seed}
        for r, m in masks.items():
            if m.any():
                i = int(np.flatnonzero(m)[0])
                row[f"{r}_shot"], row[f"{r}_true"] = int(shots[i]), float(g.true_max.iloc[i])
            else:
                row[f"{r}_shot"], row[f"{r}_true"] = H + 1, np.nan
        rows.append(row)
    return pd.DataFrame(rows), d


def matched_thresholds(d: pd.DataFrame, t: float, H: int, target: int) -> dict:
    """Per signal, the threshold whose rule certifies the number of trajectories closest to `target`."""
    d = d[d.shot <= H]
    out = {}
    for s in SIGNALS:
        v = d.loc[d.c_local, f"sig_{s}"].to_numpy(dtype=float)
        v = np.unique(v[np.isfinite(v)])
        if len(v) == 0:
            continue
        cand = np.unique(np.quantile(v, np.linspace(0, 1, 400)))
        best, best_gap = None, None
        for thr in cand:
            ok = d.c_local & np.isfinite(d[f"sig_{s}"]) & (d[f"sig_{s}"] <= thr)
            n = int(d[ok].groupby(["case", "policy", "seed"]).ngroups)
            gap = abs(n - target)
            if best_gap is None or gap < best_gap:
                best, best_gap = float(thr), gap
        out[s] = best
    return out


def clopper_pearson(k: int, n: int) -> list:
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def rule_summary(tr: pd.DataFrame, r: str, t: float, H: int, gross: float) -> dict:
    cert = tr[f"{r}_shot"] <= H
    false = cert & (tr[f"{r}_true"] > t)
    correct = cert & ~false
    shots_correct = np.where(correct, tr[f"{r}_shot"], H + 1)
    pc = tr.assign(sc=shots_correct).groupby("case").sc.mean()
    return {"n_traj": int(len(tr)), "n_certified": int(cert.sum()), "n_false": int(false.sum()), "n_correct": int(correct.sum()),
            "n_none": int((~cert).sum()), "n_false_t_to_gross": int((false & (tr[f"{r}_true"] <= gross)).sum()),
            "n_false_gross": int((false & (tr[f"{r}_true"] > gross)).sum()),
            "false_share": float(false.sum() / max(cert.sum(), 1)), "false_share_cp95": clopper_pearson(int(false.sum()), int(cert.sum())),
            "mean_shot_of_certificate": float(tr.loc[cert, f"{r}_shot"].mean()) if cert.any() else None,
            "mean_shots_to_correct": float(pc.mean()),
            "mean_shots_to_cert": float(tr.assign(s=tr[f"{r}_shot"]).groupby("case").s.mean().mean())}


def _shares(g: pd.DataFrame, r: str, t: float, H: int) -> tuple[float, float]:
    cert = g[f"{r}_shot"] <= H
    false = cert & (g[f"{r}_true"] > t)
    pooled = false.sum() / max(cert.sum(), 1)
    per = []
    for _, gp in g.groupby("policy"):
        c = gp[f"{r}_shot"] <= H
        if c.any():
            per.append(float((c & (gp[f"{r}_true"] > t)).sum() / c.sum()))
    return float(pooled), float(np.mean(per)) if per else np.nan


def boot_pooled(tr: pd.DataFrame, r: str, t: float, H: int, n_boot: int, rng: np.random.Generator) -> dict:
    cases = tr.case.unique()
    by = {c: g for c, g in tr.groupby("case")}
    fs, fe, fr, cr = [], [], [], []
    for _ in range(n_boot):
        g = pd.concat([by[c] for c in rng.choice(cases, len(cases))])
        cert = g[f"{r}_shot"] <= H
        false = cert & (g[f"{r}_true"] > t)
        a, b = _shares(g, r, t, H)
        fs.append(a)
        fe.append(b)
        fr.append(false.mean())
        cr.append((cert & ~false).mean())
    q = lambda a: [float(np.nanquantile(a, 0.025)), float(np.nanquantile(a, 0.975))]  # noqa: E731
    return {"false_share_ci95": q(fs), "equal_weight_false_share_ci95": q(fe), "false_per_traj_ci95": q(fr), "correct_per_traj_ci95": q(cr)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/m7_s1", "results/m7_s3", "results/m7_s2", "results/m7_deepfluoro_planning"])
    ap.add_argument("--out", default="results/m7_stop_rules")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--gross-mm", type=float, default=5.0)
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
        tr, dd = first_certificates(d, t, H)
        target = int((tr["stable_shot"] <= H).sum())
        thr = matched_thresholds(dd, t, H, target)
        tr, _ = first_certificates(d, t, H, thr)
        res: dict = {"n_cases": int(tr.case.nunique()), "matched_thresholds": thr, "matched_target": target, "rules": {}}
        for r in RULES + [f"matched_{s}" for s in thr]:
            pol = {p: rule_summary(g, r, t, H, args.gross_mm) for p, g in tr.groupby("policy")}
            pooled = rule_summary(tr, r, t, H, args.gross_mm)
            pooled.update(boot_pooled(tr, r, t, H, args.n_boot, rng))
            pooled["equal_weight_false_share"] = _shares(tr, r, t, H)[1]
            pooled["per_traj_false"] = pooled["n_false"] / pooled["n_traj"]
            pooled["per_traj_correct"] = pooled["n_correct"] / pooled["n_traj"]
            sh = [v["false_share"] for v in pol.values() if v["n_certified"] > 0]
            pooled["policy_false_share_range"] = [float(min(sh)), float(max(sh))] if sh else None
            res["rules"][r] = {"pooled": pooled, "per_policy": pol}
        summary[run.name] = res
    finish_run(out, summary)
    for name, res in summary.items():
        print(f"== {name} ({res['n_cases']} cases), matched target {res['matched_target']}, thresholds "
              f"{ {k: round(v, 3) for k, v in res['matched_thresholds'].items()} }")
        for r, v in res["rules"].items():
            p, mm = v["pooled"], v["per_policy"].get("minimax", {})
            print(f"  {r:28s} cert {p['n_certified']:4d}/{p['n_traj']} false {p['n_false']:3d} ({p['false_share']:.1%}; 2-5 mm "
                  f"{p['n_false_t_to_gross']}, >5 {p['n_false_gross']}) eq-wt {p['equal_weight_false_share']:.1%} correct {p['n_correct']:4d} "
                  f"none {p['n_none']:4d} | minimax {mm.get('n_correct')}/{mm.get('n_false')}/{mm.get('n_none')} "
                  f"CP {[round(x, 3) if x is not None else None for x in mm.get('false_share_cp95', [None, None])]}")


if __name__ == "__main__":
    main()
