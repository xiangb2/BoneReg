"""S5 against S1 on identical acquired views (post hoc, exploratory; DECISIONS 2026-11-01 "S5 result").

The pre-stated S5 comparison (experiments/m7_s5_compare.py) compares the settings over whole trajectories, so
view choice and model error are mixed. Here the effect of the persistent model error is isolated where both
settings acquired the same views (fixed protocol, max angle and random views do not depend on the
registrations; planner paths only where they coincide). Unit: fragment in a unique (case, acquired views)
registration from the second view on.
  - error in S1 and in S5 (median, share > 2 mm), coverage of the calibrated 95% bounds (fragments within 5 mm
    in both settings), gross rate (> 5 mm) and the transitions between basins, by fragment Dice (perturbed vs
    true segmentation) and volume;
  - every false first certificate under the stable and the local rule in S5 (five-shot horizon, 2 mm): the
    fragment, its Dice, error, bound and shift, and the same fragment's error in S1 on the same views when S1
    acquired them (classes: "present in S1" = > 2 mm in S1 too; "new, t-5 mm" = <= 2 mm in S1 and at most 5 mm
    in S5 (the model error's bias); "new, > 5 mm" = <= 2 mm in S1, gross in S5 (basin change); "path differs");
  - the difference in the pooled false share (S5 - S1) with a case-bootstrap 95% CI (cases resampled, both
    settings together).

Writes results/m7_s5_paired/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.m7_analysis import VOLUME_BINS, load
from experiments.m7_stop_rules import first_certificates
from x1nbv.runlog import finish_run, start_run


def _row(d: pd.DataFrame, case: str, policy: str, seed: int, shot: int):
    g = d[(d.case == case) & (d.policy == policy) & (d.seed == seed) & (d.shot == shot)]
    return g.iloc[0] if len(g) else None


def _same_views(a, b) -> bool:
    return a is not None and b is not None and len(a.views) == len(b.views) and np.allclose(np.asarray(a.views), np.asarray(b.views))


def paired_fragments(s5: pd.DataFrame, s1: pd.DataFrame, cases: dict) -> pd.DataFrame:
    idx1 = {(r.case, r.policy, r.seed, r.shot): r for r in s1.itertuples()}
    rows = []
    for x in s5.itertuples():
        r1 = idx1.get((x.case, x.policy, x.seed, x.shot))
        if not _same_views(x, r1):
            continue
        c = cases[x.case]
        for k, (e5, e1, b5, b1) in enumerate(zip(x.true_mtre, r1.true_mtre, x.bound, r1.bound)):
            rows.append((x.case, x.policy, x.shot, str(np.round(np.asarray(x.views), 6).tolist()), k, c["volumes_cm3"][k],
                         c["seg_error"].get(c["bodies"][k], {}).get("dice", np.nan), e5, e1, b5, b1))
    P = pd.DataFrame(rows, columns=["case", "policy", "shot", "views", "k", "vol", "dice", "e5", "e1", "b5", "b1"])
    return P.drop_duplicates(["case", "views", "k"])


def paired_summary(P: pd.DataFrame, gross: float, t: float) -> dict:
    P = P[P.shot >= 2]
    ok = P[(P.e5 <= gross) & (P.e1 <= gross)]

    def block(g: pd.DataFrame) -> dict:
        return {"n": int(len(g)), "median_s1": float(g.e1.median()), "median_s5": float(g.e5.median()),
                "median_diff": float((g.e5 - g.e1).median()), "beyond_t_s1": float((g.e1 > t).mean()),
                "beyond_t_s5": float((g.e5 > t).mean()), "coverage_s1": float((g.e1 <= g.b1).mean()),
                "coverage_s5": float((g.e5 <= g.b5).mean()), "median_dice": float(g.dice.median())}

    out = {"n_fragment_registrations": int(len(P)), "n_cases": int(P.case.nunique()),
           "policies": {k: int(v) for k, v in P.policy.value_counts().items()},
           "gross_s1": float((P.e1 > gross).mean()), "gross_s5": float((P.e5 > gross).mean()),
           "to_gross": int(((P.e1 <= gross) & (P.e5 > gross)).sum()), "from_gross": int(((P.e1 > gross) & (P.e5 <= gross)).sum()),
           "both_gross": int(((P.e1 > gross) & (P.e5 > gross)).sum()), "within_gross_both": block(ok)}
    dbins = [0, 0.8, 0.85, 0.9, 0.95, 1.0]
    vbins = VOLUME_BINS  # the paper's volume classes (experiments.m7_analysis)
    out["by_dice"] = {str(iv): block(g) for iv, g in ok.groupby(pd.cut(ok.dice, dbins), observed=True)}
    out["by_volume_cm3"] = {str(iv): block(g) for iv, g in ok.groupby(pd.cut(ok.vol, vbins, right=False), observed=True)}
    out["by_shot"] = {int(s): block(g) for s, g in ok.groupby("shot")}
    return out


def false_certificates(tr5, tr1, s5, s1, cases, rule: str, t: float, gross: float) -> list[dict]:
    out = []
    for x in tr5[tr5[f"{rule}_true"] > t].itertuples():
        sh = int(getattr(x, f"{rule}_shot"))
        r5 = _row(s5, x.case, x.policy, x.seed, sh)
        r1 = _row(s1, x.case, x.policy, x.seed, sh)
        k = int(np.argmax(r5.true_mtre))
        c = cases[x.case]
        same = _same_views(r5, r1)
        e1 = float(r1.true_mtre[k]) if same else None
        o1 = tr1[(tr1.case == x.case) & (tr1.policy == x.policy) & (tr1.seed == x.seed)].iloc[0]
        e5 = float(r5.true_mtre[k])
        cls = ("path differs" if not same else "present in S1" if e1 > t
               else "new, t-5 mm" if e5 <= gross else "new, > 5 mm")
        sh1 = getattr(o1, f"{rule}_shot")
        out.append({"case": x.case, "policy": x.policy, "seed": int(x.seed), "shot": sh, "fragment": c["bodies"][k],
                    "volume_cm3": c["volumes_cm3"][k], "dice": c["seg_error"].get(c["bodies"][k], {}).get("dice"),
                    "error_mm": float(r5.true_mtre[k]), "gross": bool(r5.true_mtre[k] > gross), "bound_mm": float(r5.bound[k]),
                    "case_bound_mm": float(r5.case_bound),
                    "shift_mm": float(r5.shift_from_previous[k]) if isinstance(r5.shift_from_previous, list) else None,
                    "same_views_in_s1": bool(same), "s1_error_same_fragment_mm": e1, "class": cls,
                    "s1_first_certificate_shot": None if pd.isna(sh1) else int(sh1),
                    "s1_first_certificate_true_mm": None if pd.isna(getattr(o1, f"{rule}_true")) else float(getattr(o1, f"{rule}_true"))})
    return out


def false_share(tr: pd.DataFrame, rule: str, t: float) -> tuple[int, int]:
    c = tr[f"{rule}_true"].notna()
    return int((tr[f"{rule}_true"][c] > t).sum()), int(c.sum())


def boot_diff(tr5, tr1, rule: str, t: float, n_boot: int, rng) -> dict:
    cases = np.array(sorted(tr5.case.unique()))
    g5 = {c: g for c, g in tr5.groupby("case")}
    g1 = {c: g for c, g in tr1.groupby("case")}
    diffs = []
    for _ in range(n_boot):
        s = rng.choice(cases, size=len(cases), replace=True)
        f5, n5 = false_share(pd.concat([g5[c] for c in s]), rule, t)
        f1, n1 = false_share(pd.concat([g1[c] for c in s]), rule, t)
        if n5 and n1:
            diffs.append(f5 / n5 - f1 / n1)
    f5, n5 = false_share(tr5, rule, t)
    f1, n1 = false_share(tr1, rule, t)
    return {"s5": [f5, n5], "s1": [f1, n1], "diff": f5 / n5 - f1 / n1,
            "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "n_boot_valid": len(diffs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5", default="results/m7_s5")
    ap.add_argument("--s1", default="results/m7_s1")
    ap.add_argument("--out", default="results/m7_s5_paired")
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
    cases = {c: json.loads((Path(args.s5) / "cases" / f"{c}.json").read_text()) for c in sorted(s5.case.unique())}
    dice = [v["dice"] for c in cases.values() for v in c["seg_error"].values()]
    res: dict = {"segmentation": {"n_moving_fragments": len(dice), "dice_median": float(np.median(dice)),
                                  "dice_p10": float(np.percentile(dice, 10)), "dice_min": float(np.min(dice))}}
    P = paired_fragments(s5, s1, cases)
    res["paired"] = paired_summary(P, args.gross_mm, args.t)
    tr5, _ = first_certificates(s5, args.t, args.horizon)
    tr1, _ = first_certificates(s1, args.t, args.horizon)
    res["false_certificates"] = {}
    res["false_share_difference"] = {}
    for r in ("stable", "local"):
        fc = false_certificates(tr5, tr1, s5, s1, cases, r, args.t, args.gross_mm)
        res["false_certificates"][r] = {"list": fc, "classes": pd.Series([f["class"] for f in fc]).value_counts().to_dict(),
                                        "n_t_to_gross": int(sum(not f["gross"] for f in fc)), "n_gross": int(sum(f["gross"] for f in fc))}
        res["false_share_difference"][r] = boot_diff(tr5, tr1, r, args.t, args.n_boot, rng)
    finish_run(out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "false_certificates"}, indent=1)[:4000])
    for r in ("stable", "local"):
        print(r, res["false_certificates"][r]["classes"])
        for f in res["false_certificates"][r]["list"]:
            print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()})


if __name__ == "__main__":
    main()
