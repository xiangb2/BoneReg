"""M7 hardware reproducibility: the same cases and protocol run on two machines (local GPU vs rented GPU).

The study runs on several GPUs (DECISIONS: "M7 scope restored"), so results could depend on the hardware
through floating-point differences (renderer, optimizer paths, wrong-basin decisions). Input: two run
folders (or merged folders) of experiments/m7_study.py with the same configuration; compared on their
common cases, per trajectory (case, policy, seed) and shot: identical acquired views, |difference| of the
true worst-body mTRE, agreement of certification, and of the trajectory endpoints at --threshold-mm
(shots until true worst-body mTRE <= t; shots to certification).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.m7_merge_runs import same_value
from x1nbv.runlog import finish_run, start_run

KEY = ["case", "policy", "seed", "shot"]


def load(run: Path) -> pd.DataFrame:
    d = pd.read_csv(run / "per_shot.csv") if (run / "per_shot.csv").exists() else pd.concat(
        [pd.read_csv(p) for p in sorted((run / "cases").glob("*_shots.csv")) if p.stat().st_size > 1], ignore_index=True)
    return d[KEY + ["views", "true_max", "certified", "case_bound"]]


def first(g: pd.DataFrame, col: str, budget: int) -> int:
    hit = g.sort_values("shot")[col]
    return int(g.sort_values("shot").shot[hit].iloc[0]) if hit.any() else budget + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold-mm", type=float, default=2.0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    A, B = Path(args.a), Path(args.b)
    ca = {k: v for k, v in yaml.safe_load((A / "config.yaml").read_text(encoding="utf-8")).items() if k not in ("out", "resume", "n_cases", "cases", "case_list", "parts")}
    cb = {k: v for k, v in yaml.safe_load((B / "config.yaml").read_text(encoding="utf-8")).items() if k not in ("out", "resume", "n_cases", "cases", "case_list", "parts")}
    # Floats to 1e-9 relative: the logged start-up noise calibration differs in the last bits across GPUs.
    if not same_value(ca, cb):
        raise SystemExit(f"configurations differ in {sorted(k for k in set(ca) | set(cb) if not same_value(ca.get(k), cb.get(k)))}")
    budget = int(ca["budget"])
    m = load(A).merge(load(B), on=KEY, suffixes=("_a", "_b"))
    if m.empty:
        raise SystemExit("no common shots")
    m["same_views"] = m.views_a == m.views_b
    m["d_true"] = (m.true_max_a - m.true_max_b).abs()
    m["same_cert"] = m.certified_a == m.certified_b
    t = args.threshold_mm
    tr = []
    for (c, p, s), g in m.groupby(["case", "policy", "seed"]):
        g = g.assign(ok_a=g.true_max_a <= t, ok_b=g.true_max_b <= t)
        tr.append({"case": c, "policy": p, "seed": s, "same_path": bool(g.same_views.all()),
                   "true_a": first(g, "ok_a", budget), "true_b": first(g, "ok_b", budget),
                   "cert_a": first(g, "certified_a", budget), "cert_b": first(g, "certified_b", budget)})
    tr = pd.DataFrame(tr)
    m.to_csv(out / "shots_compared.csv", index=False)
    tr.to_csv(out / "trajectories_compared.csv", index=False)
    summary = {
        "a": str(A), "b": str(B),
        "gpus": [json.loads((r / "meta.json").read_text(encoding="utf-8")).get("gpu") for r in (A, B)],
        "cases": sorted(m.case.unique()), "n_shots": len(m), "n_trajectories": len(tr),
        "same_views_fraction_by_shot": {int(k): float(g.same_views.mean()) for k, g in m.groupby("shot")},
        "same_path_fraction": float(tr.same_path.mean()),
        "abs_diff_true_max_mm": {"median": float(m.d_true.median()), "p95": float(np.quantile(m.d_true, 0.95)), "max": float(m.d_true.max())},
        "abs_diff_true_max_same_views_mm": {"median": float(m.d_true[m.same_views].median()), "max": float(m.d_true[m.same_views].max())}
        if m.same_views.any() else None,
        "same_certification_fraction": float(m.same_cert.mean()),
        f"same_shots_to_true_t{t}": float((tr.true_a == tr.true_b).mean()),
        f"same_shots_to_cert_t{t}": float((tr.cert_a == tr.cert_b).mean()),
        f"mean_shots_to_true_t{t}": {"a": float(tr.true_a.mean()), "b": float(tr.true_b.mean())},
    }
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
