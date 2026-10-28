"""Derived statistics for an M2 gate run, computed from its logged per_check.csv.

The motion-relative error ||mb - ref|| / ||ref - unmoved|| is only meaningful where the moved bodies
are visible: when a body projects outside the detector the motion signal is at the numerical noise
floor and the ratio is ~1 by construction. The signal level is recovered from the log as
rel_l2 / rel_motion = ||ref - unmoved|| / ||ref||. Writes analysis.json next to the run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def q(s: pd.Series) -> dict:
    return {"n": int(s.size), "median": float(s.median()), "p90": float(s.quantile(0.9)), "max": float(s.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="results/m2_multibody")
    ap.add_argument("--min-signal", type=float, default=1e-3, help="min ||ref - unmoved|| / ||ref||")
    args = ap.parse_args()
    run = Path(args.run)
    df = pd.read_csv(run / "per_check.csv")
    b = df[df.check.str.startswith("b_motion")].copy()
    b["signal"] = b.rel_l2 / b.rel_motion
    vis = b[b.signal >= args.min_signal]
    out: dict = {"min_signal": args.min_signal}
    for kind in ("prior", "whole_voxel"):
        sub = b[b.check == f"b_motion_{kind}"]
        sv = vis[vis.check == f"b_motion_{kind}"]
        out[kind] = {
            "n_rows": int(len(sub)),
            "n_rows_below_signal": int((sub.signal < args.min_signal).sum()),
            "rows_below_signal": sub.loc[sub.signal < args.min_signal, ["case", "view", "draw"]].to_dict("records"),
            "nrmse_all": q(sub.nrmse),
            "rel_motion_visible": q(sv.rel_motion),
            "signal_visible": q(sv.signal),
        }
    r1 = df[df.check == "b_refine1"].set_index(["case", "view"]).rel_motion
    r2 = df[df.check == "b_refine2"].set_index(["case", "view"]).rel_motion
    both = pd.concat([r1.rename("r1"), r2.rename("r2")], axis=1).dropna()
    out["refine"] = {
        "n_pairs": int(len(both)),
        "rel_motion_refine1": q(both.r1),
        "rel_motion_refine2": q(both.r2),
        "ratio_refine1_over_refine2": q(both.r1 / both.r2),
        "cases_without_refine2": sorted(set(r1.index.get_level_values(0)) - set(r2.index.get_level_values(0))),
    }
    out = json.loads(json.dumps(out, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    (run / "analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
