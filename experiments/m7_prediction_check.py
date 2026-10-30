"""M7: does a candidate view's predicted information materialise? (brief contribution 3; diagnostic.)

For every planned step of an information policy (minimax, aopt, dopt, eopt, eig_full, eig_diag) in an M7
run: the predicted worst-body RMS TRE if the chosen view is added (`sel_pred_minimax`, from the
candidate's rendered-derivative Hessian and the current calibrated posterior) is compared with (a) the
posterior worst-body RMS TRE after the view was acquired and everything re-registered (`pred_rms_max` of
the next shot: tests the prediction step itself) and (b) the true worst-body mTRE after that shot (tests
the model behind it: local linearisation, noise model, basin). Per policy, by shot, and for minimax by
whether the chosen view lies on the edge of the candidate grid (|orbital| or |angular| = 45 deg).
Ratios are summarised by medians and quantiles over planned steps (each step is one acquired view).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from x1nbv.runlog import finish_run, start_run

INFO = ("minimax", "aopt", "dopt", "eopt", "eig_full", "eig_diag")


def steps(run: Path, edge_deg: float) -> pd.DataFrame:
    d = pd.read_csv(run / "per_shot.csv").sort_values(["case", "policy", "seed", "shot"])
    g = d.groupby(["case", "policy", "seed"])
    d["post_next"] = g.pred_rms_max.shift(-1)
    d["true_next"] = g.true_max.shift(-1)
    d["view_next"] = g.view.shift(-1)
    x = d[d.policy.isin(INFO) & d.sel_pred_minimax.notna() & d.post_next.notna()].copy()
    v = x.view_next.apply(lambda s: json.loads(s) if isinstance(s, str) else s)
    x["edge"] = [isinstance(a, list) and (abs(a[0]) >= edge_deg or abs(a[1]) >= edge_deg) for a in v]
    x["ratio_post"] = x.post_next / x.sel_pred_minimax
    x["ratio_true"] = x.true_next / x.sel_pred_minimax
    return x


def summ(g: pd.DataFrame) -> dict:
    return {"n": int(len(g)), "posterior_over_predicted": {"median": float(g.ratio_post.median()), "q10": float(g.ratio_post.quantile(0.1)),
                                                           "q90": float(g.ratio_post.quantile(0.9))},
            "true_over_predicted": {"median": float(g.ratio_true.median()), "q90": float(g.ratio_true.quantile(0.9))},
            "edge_fraction": float(g.edge.mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--edge-deg", type=float, default=45.0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    summary = {}
    for run in map(Path, args.runs):
        x = steps(run, args.edge_deg)
        x[["case", "policy", "seed", "shot", "sel_pred_minimax", "post_next", "true_next", "edge", "ratio_post", "ratio_true"]].to_csv(
            out / f"{run.name}_steps.csv", index=False)
        summary[run.name] = {"per_policy": {p: summ(g) for p, g in x.groupby("policy")},
                             "minimax_by_edge": {str(bool(e)): summ(g) for e, g in x[x.policy == "minimax"].groupby("edge")},
                             "minimax_by_shot": {int(s): summ(g) for s, g in x[x.policy == "minimax"].groupby("shot")}}
    finish_run(out, summary)
    for name, r in summary.items():
        print(f"== {name}")
        for p, v in r["per_policy"].items():
            print(f"  {p:9s} n {v['n']:4d} posterior/predicted {v['posterior_over_predicted']['median']:.2f} "
                  f"(q90 {v['posterior_over_predicted']['q90']:.2f}), true/predicted {v['true_over_predicted']['median']:.2f}, edge {v['edge_fraction']:.2f}")
        for e, v in r["minimax_by_edge"].items():
            print(f"  minimax edge={e}: n {v['n']}, posterior/predicted {v['posterior_over_predicted']['median']:.2f}, true/predicted {v['true_over_predicted']['median']:.2f}")


if __name__ == "__main__":
    main()
