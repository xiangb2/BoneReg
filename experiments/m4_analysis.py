"""M4 analysis of a logged registration run (no GPU): gate table, capture range, component ablation.

Reads <run>/per_body.csv and cases.json written by experiments/m4_registration.py.
- Gate (s = 1): per condition the median / mean / p90 / max of the per-body mTRE and success rates,
  with case-cluster bootstrap 95% intervals (cases resampled with replacement).
- Capture range: success rate versus the per-body initial mTRE (bins) and versus the init scale s.
- Component ablation from the same registrations: every start's final pose (before the polish) is
  logged with its loss, so the pipeline restricted to a subset of starts is "the start with the
  lowest loss within the subset". Subsets: {0} = initial pose, no search (single start, the brief's
  Adam); {0, 2} = no search, initial pose and +v1 (the brief's multi-start without search, 2 of its
  4 starts); {1} = initial pose with the translation search; {0, 1} = no search + search from the
  initial pose; {0, 1, 2, 3} = full pipeline (before the polish). Success uses the pre-polish mTRE of
  the selected start. The polish usually moves converged bodies by hundredths of a mm, but it can
  finish an incomplete rotation of a tiny piece (counted in `polish_rescues`), so the subset numbers
  slightly understate what each subset would reach with the polish.
- Stratification of the s = 1 DeepDRR results by body volume.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from x1nbv.runlog import finish_run, start_run

SUBSETS = {"no_search_single": [0], "no_search_2starts": [0, 2], "search_single": [1], "no_search_plus_search": [0, 1],
           "all_4_starts": [0, 1, 2, 3]}


def select(df: pd.DataFrame, starts: list[int]) -> pd.Series:
    """Per row, the mTRE of the lowest-loss start within `starts` (losses are shared by all bodies of a
    registration, so the choice is per registration)."""
    losses = df[[f"start{i}_loss" for i in starts]].to_numpy()
    mtres = df[[f"start{i}_mtre" for i in starts]].to_numpy()
    j = losses.argmin(1)
    return pd.Series(mtres[np.arange(len(df)), j], index=df.index)


def cluster_boot(df: pd.DataFrame, stat, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    cases = df.case.unique()
    groups = {c: g for c, g in df.groupby("case")}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(cases, size=len(cases), replace=True)
        vals.append(stat(pd.concat([groups[c] for c in pick])))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/m4_registration")
    ap.add_argument("--out", default="results/m4_analysis")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thresholds", type=float, nargs="*", default=[1.0, 2.0])
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    run = Path(args.run)
    df = pd.read_csv(run / "per_body.csv")
    run_meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    summary: dict = {"run": str(run), "run_commit": run_meta.get("commit"), "run_dirty": run_meta.get("dirty"),
                     "n_cases": int(df.case.nunique())}

    gate = {}
    for cond, g in df[df.init_scale == 1.0].groupby("condition"):
        d = {"n_bodies": len(g), "n_cases": int(g.case.nunique()),
             "median_mtre": float(g.final_mtre.median()), "median_mtre_ci": cluster_boot(g, lambda x: x.final_mtre.median(), args.n_boot, rng),
             "mean_mtre": float(g.final_mtre.mean()), "p90_mtre": float(g.final_mtre.quantile(0.9)), "max_mtre": float(g.final_mtre.max()),
             "median_maxtre": float(g.final_maxtre.median()), "median_init_mtre": float(g.init_mtre.median())}
        for t in args.thresholds:
            d[f"body_success_{t}mm"] = float((g.final_mtre < t).mean())
            d[f"body_success_{t}mm_ci"] = cluster_boot(g, lambda x, t=t: (x.final_mtre < t).mean(), args.n_boot, rng)
            d[f"case_success_{t}mm"] = float(g.groupby("case").final_mtre.max().lt(t).mean())
        gate[cond] = d
    summary["gate_s1"] = gate
    summary["gate_pass"] = {"noise_free_median_lt_1mm": gate.get("light_clean", {}).get("median_mtre", np.inf) < 1.0,
                            "deepdrr_median_lt_2mm": gate.get("deepdrr", {}).get("median_mtre", np.inf) < 2.0}

    lad = df[df.condition == "deepdrr"].copy()
    for name, st in SUBSETS.items():
        lad[name] = select(lad, st)
    by_scale = {}
    for s, g in lad.groupby("init_scale"):
        by_scale[str(s)] = {"n_bodies": len(g), "median_init_mtre": float(g.init_mtre.median()),
                            "final_success_2mm": float((g.final_mtre < 2).mean()),
                            **{f"{n}_success_2mm": float((g[n] < 2).mean()) for n in SUBSETS},
                            **{f"{n}_success_1mm": float((g[n] < 1).mean()) for n in SUBSETS}}
    summary["deepdrr_capture_by_init_scale"] = by_scale
    resc = lad[(lad.all_4_starts >= 2) & (lad.final_mtre < 2)]
    summary["polish_rescues"] = resc[["case", "init_scale", "body_name", "volume_cm3", "all_4_starts", "final_mtre"]].round(3).to_dict("records")
    ok = lad[lad.all_4_starts < 2]
    summary["polish_change_on_converged_mm"] = {"median": float((ok.all_4_starts - ok.final_mtre).abs().median()),
                                                "max": float((ok.all_4_starts - ok.final_mtre).abs().max())}
    edges = [0, 5, 10, 15, 20, 30, 40, 60, np.inf]
    lad["bin"] = pd.cut(lad.init_mtre, edges, right=False)
    by_bin = {}
    for b, g in lad.groupby("bin", observed=True):
        by_bin[f"[{b.left},{b.right})"] = {"n_bodies": len(g), "final_success_2mm": float((g.final_mtre < 2).mean()),
                                           **{f"{n}_success_2mm": float((g[n] < 2).mean()) for n in SUBSETS}}
    summary["deepdrr_capture_by_init_mtre_mm"] = by_bin

    g1 = lad[lad.init_scale == 1.0].copy()
    vbins = [0, 10, 30, 100, np.inf]
    g1["vbin"] = pd.cut(g1.volume_cm3, vbins, right=False)
    summary["deepdrr_s1_by_volume_cm3"] = {f"[{b.left},{b.right})": {"n_bodies": len(g), "median_mtre": float(g.final_mtre.median()),
                                                                     "p90_mtre": float(g.final_mtre.quantile(0.9)),
                                                                     "success_2mm": float((g.final_mtre < 2).mean())}
                                           for b, g in g1.groupby("vbin", observed=True)}
    conv = df[df.final_mtre < 2]
    summary["converged_bodies_mtre_by_condition"] = {c: {"n": len(g), "median": float(g.final_mtre.median()), "p90": float(g.final_mtre.quantile(0.9)),
                                                         "max": float(g.final_mtre.max())} for c, g in conv.groupby("condition")}
    summary["failures"] = df[df.final_mtre >= 2][["case", "condition", "init_scale", "body_name", "volume_cm3", "init_mtre", "final_mtre"]].round(3).to_dict("records")
    regs = df.drop_duplicates(["case", "condition", "init_scale"])
    summary["seconds_per_registration"] = {"median": float(regs.reg_seconds.median()), "p90": float(regs.reg_seconds.quantile(0.9)),
                                           "max": float(regs.reg_seconds.max())}
    lad.drop(columns=["bin"]).to_csv(Path(out) / "deepdrr_ablation_per_body.csv", index=False)
    finish_run(out, summary)
    print(json.dumps({k: summary[k] for k in ("gate_s1", "gate_pass", "deepdrr_capture_by_init_scale")}, indent=1, default=str))


if __name__ == "__main__":
    main()
