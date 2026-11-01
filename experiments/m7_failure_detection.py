"""Detecting wrong registrations (exploratory; DECISIONS 2026-10-31): how well does each signal available at run time
separate fragment registrations that ended in a wrong basin from correct ones?

Unit: a fragment in a unique registration (case, acquired views; shared by all policies that reached it), from the
second view on (with one view the depth comes from the prior alone, so a large error there is not a wrong basin).
Target: gross failure, true mTRE > 5 mm. Signals (higher = more suspicious), all logged by the planner run:
  prior distance      Mahalanobis distance of the estimate from the prior mean (implausibility flag: > 4.10)
  ambiguity           minus the calibrated objective gap to the nearest polished alternative >= 2 mm away
                      (ambiguity flag: gap < ln 20; no alternative = gap infinite)
  instability         shift of the fragment when the newest view was added, over its calibrated 95% bound
                      (stable rule: every ratio <= 1)
  local bound         the calibrated 95% bound itself (local uncertainty)
  start disagreement  largest distance between the selected registration start and the other start
  local misfit        minus the gradient correlation of render and measurement in the fragment's footprint
Reported per signal: AUC (Mann-Whitney) with a case-bootstrap 95% CI and ROC points; at the operating rules of the
run: sensitivity, specificity and positive predictive value of the flags, of instability (ratio > 1) and of either;
"confident" failures (gross with a calibrated bound <= the 2 mm threshold) and which rule catches them; the same at
registration level (any gross fragment); the stability check's alarms on correct fragments (specificity at shot 2 and
later, and the share whose previous estimate was off by more than the current bound, i.e. a correction). No
combination is fitted (this is the test split).

Writes results/m7_failure_detection/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.m7_analysis import load
from x1nbv.runlog import finish_run, start_run

SIGNALS = ["prior_distance", "ambiguity", "instability", "local_bound", "start_disagreement", "local_misfit"]


def _path_key(p) -> tuple:
    return tuple(tuple(v) for v in (json.loads(p) if isinstance(p, str) else p))


def fragment_table(d: pd.DataFrame) -> pd.DataFrame:
    u = d.drop_duplicates(["case", "path"])
    true_by_path = {(r.case, _path_key(r.path)): r.true_mtre for _, r in u.iterrows()}
    rows = []
    for _, r in u.iterrows():
        prev = true_by_path.get((r.case, _path_key(r.path)[:-1]))
        fl = set(r.flagged) if isinstance(r.flagged, list) else set()
        sd = json.loads(r.start_dist) if isinstance(r.start_dist, str) else None
        fp = json.loads(r.fp_corr) if isinstance(r.fp_corr, str) else r.fp_corr
        sh = r.shift_from_previous if isinstance(r.shift_from_previous, list) else [np.nan] * len(r.true_mtre)
        for k in range(len(r.true_mtre)):
            gap = r.ambiguity_gap[k] if isinstance(r.ambiguity_gap, list) and len(r.ambiguity_gap) > k else np.inf
            rows.append({"case": r.case, "path": r.path, "shot": int(r.shot), "frag": k, "true": r.true_mtre[k], "bound": r.bound[k],
                         "prev_true": prev[k] if prev is not None else np.nan,
                         "flagged": k in fl, "case_bound": r.case_bound, "true_max": r.true_max,
                         "prior_distance": r.maha[k], "ambiguity": -min(float(gap), 1e6),
                         "instability": sh[k] / r.bound[k] if r.shot >= 2 else np.nan, "local_bound": r.bound[k],
                         "start_disagreement": max((s[k] for s in sd), default=0.0) if sd else np.nan,
                         "local_misfit": -float(fp[k]) if fp is not None and np.isfinite(fp[k]) else np.nan})
    return pd.DataFrame(rows)


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc(score: np.ndarray, y: np.ndarray, n: int = 101) -> dict:
    th = np.unique(np.quantile(score, np.linspace(0, 1, n)))
    tpr = [float((score[y] >= t).mean()) for t in th] + [0.0]
    fpr = [float((score[~y] >= t).mean()) for t in th] + [0.0]
    return {"fpr": fpr, "tpr": tpr}


def rule_stats(pred: np.ndarray, y: np.ndarray) -> dict:
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    return {"sensitivity": float(tp / max(y.sum(), 1)), "specificity": float(1 - fp / max((~y).sum(), 1)),
            "ppv": float(tp / max(tp + fp, 1)), "n_detected": tp, "n_false_alarms": fp, "n_positive": int(y.sum()), "n": int(len(y))}


def analyse(F: pd.DataFrame, n_boot: int, rng: np.random.Generator, t: float, gross: float) -> dict:
    F = F[F.shot >= 2].copy()
    y = (F.true > gross).to_numpy()
    out: dict = {"n_fragments": int(len(F)), "n_gross": int(y.sum()), "gross_rate": float(y.mean()), "signals": {}}
    cases = F.case.unique()
    idx = {c: np.flatnonzero(F.case.to_numpy() == c) for c in cases}
    for s in SIGNALS:
        sc = F[s].to_numpy(dtype=float)
        ok = np.isfinite(sc)
        a = auc(sc[ok], y[ok])
        boots = []
        for _ in range(n_boot):
            ii = np.concatenate([idx[c] for c in rng.choice(cases, len(cases))])
            ii = ii[ok[ii]]
            boots.append(auc(sc[ii], y[ii]))
        out["signals"][s] = {"auc": a, "ci95": [float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))],
                             "n": int(ok.sum()), "roc": roc(sc[ok], y[ok])}
    flag, unstable = F.flagged.to_numpy(), (F.instability > 1).to_numpy()
    out["rules"] = {"flags": rule_stats(flag, y), "instability": rule_stats(unstable, y), "flags_or_instability": rule_stats(flag | unstable, y)}
    # alarms of the stability check on correct fragments: when they occur, and whether the previous estimate was off
    # by more than the current bound (the move was a correction, which delays certification by a shot)
    fa, shot2 = ~y & unstable, (F.shot == 2).to_numpy()
    prev_off = (F.prev_true > F.bound).to_numpy()
    out["instability_false_alarms"] = {
        "n": int(fa.sum()), "n_prev_known": int((fa & F.prev_true.notna().to_numpy()).sum()),
        "specificity_shot2": rule_stats(unstable[shot2], y[shot2])["specificity"],
        "specificity_later": rule_stats(unstable[~shot2], y[~shot2])["specificity"],
        "sensitivity_shot2": rule_stats(unstable[shot2], y[shot2])["sensitivity"],
        "sensitivity_later": rule_stats(unstable[~shot2], y[~shot2])["sensitivity"],
        "either_sensitivity_later": rule_stats((flag | unstable)[~shot2], y[~shot2])["sensitivity"],
        "either_specificity_later": rule_stats((flag | unstable)[~shot2], y[~shot2])["specificity"],
        "fraction_at_shot2": float((fa & shot2).sum() / max(fa.sum(), 1)),
        "fraction_previous_off": float((fa & prev_off).sum() / max(fa.sum(), 1))}
    conf = y & (F.bound <= t).to_numpy()
    out["confident_failures"] = {"n": int(conf.sum()), "fraction_of_gross": float(conf.sum() / max(y.sum(), 1)),
                                 "caught_by_flags": float((flag & conf).sum() / max(conf.sum(), 1)),
                                 "caught_by_instability": float((unstable & conf).sum() / max(conf.sum(), 1)),
                                 "caught_by_either": float(((flag | unstable) & conf).sum() / max(conf.sum(), 1))}
    # registration level: any gross fragment; detected if any fragment is flagged or unstable
    R = F.groupby(["case", "path"]).agg(gross=("true", lambda x: bool((x > gross).any())), flag=("flagged", "any"),
                                        unstable=("instability", lambda x: bool((x > 1).any())),
                                        passes_bound=("case_bound", lambda x: bool(x.iloc[0] <= t))).reset_index()
    yr = R.gross.to_numpy()
    out["registration_level"] = {"n": int(len(R)), "gross_rate": float(yr.mean()),
                                 "flags": rule_stats(R.flag.to_numpy(), yr), "instability": rule_stats(R.unstable.to_numpy(), yr),
                                 "flags_or_instability": rule_stats((R.flag | R.unstable).to_numpy(), yr)}
    pb = R[R.passes_bound]
    yb = pb.gross.to_numpy()
    out["registration_level"]["bound_passing"] = {"n": int(len(pb)), "gross_rate": float(yb.mean()) if len(pb) else None,
                                                  "flags_or_instability": rule_stats((pb.flag | pb.unstable).to_numpy(), yb)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/m7_s1", "results/m7_s3", "results/m7_s2"])
    ap.add_argument("--out", default="results/m7_failure_detection")
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--gross-mm", type=float, default=5.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    summary = {}
    for run in map(Path, args.runs):
        summary[run.name] = analyse(fragment_table(load(run)), args.n_boot, rng, args.t, args.gross_mm)
    finish_run(out, summary)
    for name, s in summary.items():
        print(f"== {name}: {s['n_fragments']} fragments (shot >= 2), gross {s['n_gross']} ({s['gross_rate']:.1%})")
        for k, v in s["signals"].items():
            print(f"   {k:20s} AUC {v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] (n {v['n']})")
        for k, v in s["rules"].items():
            print(f"   rule {k:22s} sens {v['sensitivity']:.2f} spec {v['specificity']:.3f} ppv {v['ppv']:.2f} ({v['n_detected']}/{v['n_positive']}, false alarms {v['n_false_alarms']})")
        print("   confident:", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in s["confident_failures"].items()})
        print("   instability false alarms:", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in s["instability_false_alarms"].items()})
        rl = s["registration_level"]
        print("   registrations:", rl["n"], "gross", round(rl["gross_rate"], 3), {k: (round(v["sensitivity"], 2), round(v["specificity"], 3)) for k, v in rl.items() if isinstance(v, dict) and "sensitivity" in v},
              "bound-passing", rl["bound_passing"]["n"], rl["bound_passing"]["gross_rate"], round(rl["bound_passing"]["flags_or_instability"]["sensitivity"], 2))


if __name__ == "__main__":
    main()
