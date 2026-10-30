"""M7 analysis: endpoints per policy, paired comparisons, certification, coverage (DECISIONS: M7 protocol).

Input: one or more M7 run folders (experiments/m7_study.py or m7_deepfluoro_planning.py) with
per_shot.csv. No policy depends on the threshold or the certification rule (they run to the budget),
so both are evaluated offline from the logged shots, for each threshold t in --thresholds:
- primary (brief 8.1): shots until the true worst-body mTRE <= t (censored at budget + 1);
- certification: certified(shot) = calibrated worst-body 95% bound <= t AND no flagged body (implausible
  or ambiguous, logged per shot by the run with its calibrated alpha); shots to certification (censored),
  certified within budget, false certifications (certified while the true worst-body mTRE > t) per
  certified shot and per trajectory, the true worst-body mTRE at the first certified shot.
Random policies are averaged over their seeds within a case before any comparison. Paired comparison
of --reference against every other policy over cases: mean difference (reference - other; negative =
fewer shots for the reference) with a case-bootstrap 95% CI, Wilcoxon signed-rank p (Pratt; zero
differences kept for ranking), Holm-adjusted over the baselines, wins / ties / losses.
Curves: fraction of cases whose endpoint is reached by each shot (random: mean over seeds).
Per-body: shots until each body's true mTRE <= t by volume class (H2; per case the mean over its bodies in
the class, paired over cases); true mTRE by shot and volume class; coverage of the calibrated 95% bounds
(unflagged bodies and all bodies; split by volume and, as a diagnostic, by gross failure), over unique
registrations (case, acquired path).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from x1nbv.runlog import finish_run, start_run

VOLUME_BINS = [0, 15, 35, 100, np.inf]


def load(run: Path) -> pd.DataFrame:
    d = pd.read_csv(run / "per_shot.csv")
    for c in ("true_mtre", "bound", "bound_local", "maha", "flagged", "views", "ambiguity_gap", "shift_from_previous"):
        if c in d:
            d[c] = d[c].apply(lambda s: json.loads(s.replace("Infinity", "1e308")) if isinstance(s, str) else s)
    d["path"] = d.views.apply(json.dumps)
    d["n_flagged"] = d.flagged.apply(lambda f: len(f) if isinstance(f, list) else 0) if "flagged" in d else 0
    return d


def certify(d: pd.DataFrame, t: float, rule: str) -> pd.Series:
    """Certification rules: "local" = calibrated worst-body bound <= t and no flagged body; "stable" =
    local, and adding the newest view moved no body by more than its calibrated 95% bound (shot >= 2)."""
    c = (d.case_bound <= t) & (d.n_flagged == 0)
    if rule == "stable":
        st = d.apply(lambda r: isinstance(r.get("shift_from_previous"), list) and r.shot >= 2
                     and all(s <= b for s, b in zip(r.shift_from_previous, r.bound)), axis=1)
        c = c & st
    return c


def trajectories(d: pd.DataFrame, t: float, budget: int, rule: str = "local") -> pd.DataFrame:
    d = d.assign(cert=certify(d, t, rule), ok=d.true_max <= t)
    rows = []
    for (case, pol, seed), g in d.groupby(["case", "policy", "seed"]):
        g = g.sort_values("shot")

        def first(m):
            return int(g.shot[m].iloc[0]) if m.any() else budget + 1

        rows.append({"case": case, "policy": pol, "seed": seed, "shots_to_true": first(g.ok), "shots_to_cert": first(g.cert),
                     "false_cert_shots": int((g.cert & ~g.ok).sum()), "cert_shots": int(g.cert.sum()),
                     "false_cert_traj": bool((g.cert & ~g.ok).any()),
                     "true_at_cert": float(g.true_max[g.cert].iloc[0]) if g.cert.any() else np.nan,
                     "final_true": float(g.true_max.iloc[-1]), "n_shots": int(g.shot.max())})
    return pd.DataFrame(rows)


def false_cert_anatomy(d: pd.DataFrame, t: float) -> dict:
    """What the false certifications are (local rule at t), over unique registrations (case, acquired path)
    certified while the true worst-body mTRE > t: the violating bodies (true mTRE > t), how many are gross
    (> 5 mm), their true / bound ratio, and how many of these registrations the stable rule would not have
    certified."""
    u = d.drop_duplicates(["case", "path"]).copy()
    u["cert"] = certify(u, t, "local")
    u["stable"] = certify(u, t, "stable")
    f = u[u.cert & (u.true_max > t)]
    viol = [(tm, b) for _, r in f.iterrows() for tm, b in zip(r.true_mtre, r.bound) if tm > t]
    ratio = np.array([tm / b for tm, b in viol]) if viol else np.array([np.nan])
    return {"n_certified_registrations": int(u.cert.sum()), "n_false_registrations": int(len(f)),
            "n_violating_bodies": len(viol), "n_violating_gross_gt5mm": int(sum(tm > 5 for tm, _ in viol)),
            "violating_true_over_bound_median": float(np.nanmedian(ratio)),
            "false_registrations_not_stable": int((~f.stable).sum()) if len(f) else 0}


def body_endpoints(d: pd.DataFrame, t: float, budget: int, vols: dict) -> pd.DataFrame:
    """Per (case, policy, seed, body): shots until that body's true mTRE <= t (censored at budget + 1), with its volume."""
    rows = []
    for (case, pol, seed), g in d.groupby(["case", "policy", "seed"]):
        g = g.sort_values("shot")
        tm = np.array(g.true_mtre.tolist(), dtype=float)
        shots = g.shot.to_numpy()
        v = vols.get(case, [np.nan] * tm.shape[1])
        for k in range(tm.shape[1]):
            hit = tm[:, k] <= t
            rows.append({"case": case, "policy": pol, "seed": seed, "body": k, "volume_cm3": v[k],
                         "shots_to_true": int(shots[hit][0]) if hit.any() else budget + 1})
    return pd.DataFrame(rows)


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=lambda k: p[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def paired(per_case: pd.DataFrame, ref: str, col: str, n_boot: int, rng: np.random.Generator) -> dict:
    w = per_case.pivot(index="case", columns="policy", values=col)
    out, pv = {}, {}
    for p in w.columns:
        if p == ref:
            continue
        diff = (w[ref] - w[p]).dropna().to_numpy()
        if len(diff) == 0:
            continue
        boot = rng.choice(diff, (n_boot, len(diff))).mean(1)
        pval = float(stats.wilcoxon(diff, zero_method="pratt").pvalue) if np.any(diff != 0) else 1.0
        pv[p] = pval
        out[p] = {"mean_diff": float(diff.mean()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                  "wilcoxon_p": pval, "wins": int((diff < 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff > 0).sum()),
                  "n_cases": int(len(diff))}
    for p, a in holm(pv).items():
        out[p]["holm_p"] = a
    return out


def curve(tr: pd.DataFrame, col: str, budget: int) -> dict:
    out = {}
    for pol, g in tr.groupby("policy"):
        frac = []
        for s in range(1, budget + 1):
            frac.append(float(g.assign(hit=g[col] <= s).groupby("case").hit.mean().mean()))
        out[pol] = frac
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", type=float, nargs="*", default=[2.0, 1.0, 3.0])
    ap.add_argument("--reference", default="minimax")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    summary: dict = {}
    for run in map(Path, args.runs):
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        budget = int(cfg["budget"])
        d = load(run)
        res: dict = {"run_commit": meta.get("commit"), "n_cases": int(d.case.nunique()), "policies": sorted(d.policy.unique()),
                     "alpha": cfg.get("alpha"), "budget": budget}
        info = {}
        for p in sorted(run.glob("cases/*.json")):
            j = json.loads(p.read_text(encoding="utf-8"))
            if "volumes_cm3" in j:
                info[p.stem] = j["volumes_cm3"]
        for t in args.thresholds:
            for rule in ("stable",):  # the stability rule's certification endpoints (primary rule below)
                trs = trajectories(d, t, budget, rule)
                res[f"t={t}_{rule}"] = {p: {"mean_shots_to_cert": float(g.groupby("case").shots_to_cert.mean().mean()),
                                            "false_cert_shots": int(g.false_cert_shots.sum()), "cert_shots": int(g.cert_shots.sum()),
                                            "false_cert_trajectory_rate": float(g.groupby("case").false_cert_traj.mean().mean())}
                                        for p, g in trs.groupby("policy")}
            tr = trajectories(d, t, budget)
            tr.to_csv(out / f"{run.name}_trajectories_t{t}.csv", index=False)
            pc = tr.groupby(["case", "policy"]).agg(shots_to_true=("shots_to_true", "mean"), shots_to_cert=("shots_to_cert", "mean"),
                                                    false_cert=("false_cert_shots", "sum"), cert_shots=("cert_shots", "sum"),
                                                    false_traj=("false_cert_traj", "mean"),
                                                    reached=("shots_to_true", lambda x: float((x <= budget).mean())),
                                                    certified=("shots_to_cert", lambda x: float((x <= budget).mean()))).reset_index()
            res[f"t={t}"] = {
                "per_policy": {p: {"mean_shots_to_true": float(g.shots_to_true.mean()), "reached_within_budget": float(g.reached.mean()),
                                   "mean_shots_to_cert": float(g.shots_to_cert.mean()), "certified_within_budget": float(g.certified.mean()),
                                   "false_cert_per_cert_shot": float(g.false_cert.sum() / max(g.cert_shots.sum(), 1)),
                                   "false_cert_shots": int(g.false_cert.sum()), "cert_shots": int(g.cert_shots.sum()),
                                   "false_cert_trajectory_rate": float(g.false_traj.mean()),
                                   "median_true_at_cert": float(tr[(tr.policy == p)].true_at_cert.median())}
                               for p, g in pc.groupby("policy")},
                "paired_shots_to_true": paired(pc, args.reference, "shots_to_true", args.n_boot, rng),
                "paired_shots_to_cert": paired(pc, args.reference, "shots_to_cert", args.n_boot, rng),
                "curve_true": curve(tr, "shots_to_true", budget), "curve_cert": curve(tr, "shots_to_cert", budget),
                "false_cert_anatomy": false_cert_anatomy(d, t),
            }
            if info:
                # brief 8.1 / H2: per body, shots until that body's true mTRE <= t, by volume class; per case the mean over
                # its bodies in the class (and random's seeds), then paired over cases as above
                be = body_endpoints(d, t, budget, info)
                be["vbin"] = pd.cut(be.volume_cm3, VOLUME_BINS, right=False)
                byv = {}
                for vb, g in be.groupby("vbin", observed=True):
                    pcb = g.groupby(["case", "policy"]).shots_to_true.mean().reset_index()
                    byv[str(vb)] = {"n_bodies": int(g[["case", "body"]].drop_duplicates().shape[0]), "n_cases": int(g.case.nunique()),
                                    "mean_shots_to_true": {p: float(x.shots_to_true.mean()) for p, x in pcb.groupby("policy")},
                                    "paired_shots_to_true": paired(pcb, args.reference, "shots_to_true", args.n_boot, rng)}
                res[f"t={t}"]["body_shots_to_true_by_volume"] = byv
        # per body over unique registrations (case, acquired path)
        u = d.drop_duplicates(["case", "path"])
        rows = []
        for _, r in u.iterrows():
            vols = info.get(r.case, [np.nan] * len(r.true_mtre))
            fl = set(r.flagged) if isinstance(r.flagged, list) else set()
            for k in range(len(r.true_mtre)):
                rows.append({"case": r.case, "shot": r.shot, "body": k, "volume_cm3": vols[k], "true": r.true_mtre[k], "bound": r.bound[k],
                             "flagged": k in fl, "maha": r.maha[k]})
        b = pd.DataFrame(rows)
        b.to_csv(out / f"{run.name}_bodies.csv", index=False)
        b["vbin"] = pd.cut(b.volume_cm3, VOLUME_BINS, right=False)
        res["bodies"] = {
            "n_body_registrations": len(b),
            "coverage_unflagged": float((b.true[~b.flagged] <= b.bound[~b.flagged]).mean()) if (~b.flagged).any() else None,
            "coverage_all": float((b.true <= b.bound).mean()),
            "coverage_unflagged_by_shot": {int(s): float((g.true <= g.bound).mean()) for s, g in b[~b.flagged].groupby("shot")},
            # diagnostic split by the truth (not available at run time): gross = true mTRE > 5 mm (wrong basin)
            "coverage_unflagged_nongross": float((b.true <= b.bound)[~b.flagged & (b.true <= 5)].mean()) if (~b.flagged & (b.true <= 5)).any() else None,
            "gross_rate_unflagged": float((b.true > 5)[~b.flagged].mean()) if (~b.flagged).any() else None,
            "coverage_unflagged_by_volume": {str(k): {"n": int(len(g)), "coverage": float((g.true <= g.bound).mean()),
                                                      "coverage_nongross": float((g.true <= g.bound)[g.true <= 5].mean()) if (g.true <= 5).any() else None,
                                                      "gross_rate": float((g.true > 5).mean())}
                                             for k, g in b[~b.flagged].groupby("vbin", observed=True)},
            "flag_rate": float(b.flagged.mean()),
            "gross_gt5mm_rate": float((b.true > 5).mean()), "gross_flagged": int(((b.true > 5) & b.flagged).sum()), "n_gross": int((b.true > 5).sum()),
            "true_median_by_shot_and_volume": {str(k): {int(s): float(x.true.median()) for s, x in g.groupby("shot")}
                                               for k, g in b.groupby("vbin", observed=True)},
            "frac_gt2mm_by_shot_and_volume": {str(k): {int(s): float((x.true > 2).mean()) for s, x in g.groupby("shot")}
                                              for k, g in b.groupby("vbin", observed=True)},
        }
        summary[run.name] = res
    finish_run(out, summary)
    for name, res in summary.items():
        print(f"== {name} ({res['n_cases']} cases)")
        for t in args.thresholds:
            pp = res[f"t={t}"]["per_policy"]
            print(f"  t={t}: " + "; ".join(f"{p} true {v['mean_shots_to_true']:.2f} cert {v['mean_shots_to_cert']:.2f} false {v['false_cert_shots']}"
                                          for p, v in pp.items()))


if __name__ == "__main__":
    main()
