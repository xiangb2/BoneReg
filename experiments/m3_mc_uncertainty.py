"""M3 check (c): sampling uncertainty of the logged Monte Carlo msTRE ratios.

The logged MC runs saved per-draw pose errors (replicates.csv) and per-body ratios (per_level.csv)
but no standard errors. This script rebuilds each case's surface targets and pivots exactly as
experiments/m3_monte_carlo.py did (same body plan, frozen bodies, target seed), recomputes the
per-draw mean squared TRE d2_i of every body, checks that their mean reproduces the logged
emp_rms_tre to rounding, and reports for every ratio emp / pred:
- se = std(d2) / sqrt(n) / pred and z = (ratio - 1) / se;
- a percentile bootstrap 95% interval (resampling draws).
The `loss` column of replicates.csv from these runs holds the final loss value (a dict-merge bug,
fixed afterwards), so rows are assigned to (loss, eta) blocks by their order, which the MC script
fixes: per case, for loss in --losses, for eta in --etas (gmncc) or --ncc-etas (ncc); n_rep draws at
the first eta, n_rep_sweep at the others. The eta and rep columns are checked against that order.
No GPU, no rendering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from x1nbv.fisher.tre import displacement
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.cases import pengwin_case
from x1nbv.scene.fragments import decompose, pengwin_body_plan, restrict_plan
from x1nbv.scene.targets import surface_points


def case_targets(cid: int, bodies: list[str], frozen: list[str], n_targets: int, seed: int):
    vol, lab = pengwin_case(cid)
    plan = pengwin_body_plan(lab, vol.voxel_volume, anchor="sacrum+hip")
    dec = decompose(vol, lab, plan)
    if frozen:
        keep = [k + 1 for k, f in enumerate(dec.fragments) if f.name not in frozen]
        dec = decompose(vol, lab, restrict_plan(plan, keep))
    names = [f.name for f in dec.fragments]
    if names != bodies:
        raise RuntimeError(f"pengwin{cid:03d}: rebuilt bodies {names} != logged {bodies}")
    q = [torch.from_numpy(surface_points(f.mask, n_targets, seed=seed)) for f in dec.fragments]
    c = torch.from_numpy(dec.pivots()).to(torch.float64)
    return q, c


def blocks(cfg: dict) -> list[tuple[str, float, int]]:
    out = []
    for lname in cfg["losses"]:
        for eta in cfg["etas"] if lname == "gmncc" else cfg["ncc_etas"]:
            out.append((lname, float(eta), cfg["n_rep"] if eta == cfg["etas"][0] else cfg["n_rep_sweep"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m3_mc_uncertainty")
    ap.add_argument("--runs", nargs="*", default=["results/m3_monte_carlo", "results/m3_monte_carlo_ext"])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=args.seed)
    rng = np.random.default_rng(args.seed)
    rows, max_rel = [], 0.0
    for run in args.runs:
        run = Path(run)
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        cases = json.loads((run / "cases.json").read_text(encoding="utf-8"))
        reps = pd.read_csv(run / "replicates.csv")
        lvl = pd.read_csv(run / "per_level.csv")
        tseed = cfg.get("target_seed", cfg["seed"])
        for name, info in cases.items():
            if "skipped" in info:
                continue
            q, c = case_targets(int(name[len("pengwin"):]), info["bodies"], info.get("frozen_bodies", []), cfg["n_targets"], tseed)
            K = len(q)
            r = reps[reps.case == name].reset_index(drop=True)
            start = 0
            for lname, eta, n in blocks(cfg):
                blk = r.iloc[start:start + n]
                start += n
                if len(blk) != n or not np.allclose(blk.eta.to_numpy(), eta) or not (blk.rep.to_numpy() == np.arange(n)).all():
                    raise RuntimeError(f"{run.name} {name}: replicate order does not match {lname} eta={eta} n={n}")
                X = torch.from_numpy(blk[[f"xi{j}" for j in range(6 * K)]].to_numpy()).to(torch.float64)
                lv = lvl[(lvl.case == name) & (lvl.loss == lname) & np.isclose(lvl.eta, eta)]
                for k in range(K):
                    d2 = (displacement(X[:, 6 * k:6 * k + 6], q[k], c[k]) ** 2).sum(-1).mean(-1).numpy()  # (n,)
                    emp = d2.mean()
                    boot = d2[rng.integers(0, n, size=(args.n_boot, n))].mean(1)
                    for _, row in lv.iterrows():
                        max_rel = max(max_rel, abs(emp**0.5 / row[f"emp_rms_tre_{k}"] - 1))
                        pred = row[f"pred_rms_tre_{k}"] ** 2
                        se = d2.std(ddof=1) / n**0.5 / pred
                        rows.append({"run": run.name, "case": name, "loss": lname, "eta": eta, "prediction": row.prediction,
                                     "body": k, "body_name": info["bodies"][k], "n": n,
                                     "ratio": emp / pred, "logged_ratio": row[f"mstre_ratio_{k}"], "se": se,
                                     "z": (emp / pred - 1) / se,
                                     "boot_lo": float(np.quantile(boot, 0.025)) / pred, "boot_hi": float(np.quantile(boot, 0.975)) / pred})
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "per_body.csv", index=False)

    def level(lname, eta, kind):
        g = df[(df.loss == lname) & np.isclose(df.eta, eta) & (df.prediction == kind)]
        return {"n_bodies": len(g), "z_min": float(g.z.min()), "z_max": float(g.z.max()), "se_median": float(g.se.median()),
                "bodies": g[["case", "body_name", "n", "ratio", "se", "z", "boot_lo", "boot_hi"]].round(4).to_dict("records")}

    # the predictions the paper uses: gmNCC noise-aware sandwich, NCC = CRB (all noise levels)
    used = df[((df.loss == "gmncc") & (df.prediction == "noise_aware")) | ((df.loss == "ncc") & (df.prediction == "crb"))]
    summary = {
        "reconstruction_max_rel_diff_emp_rms": max_rel,
        "logged_ratio_max_rel_diff": float((df.ratio / df.logged_ratio - 1).abs().max()),
        "gmncc_eta0.05_noise_aware": level("gmncc", 0.05, "noise_aware"),
        "ncc_eta0.05_crb": level("ncc", 0.05, "crb"),
        "used_predictions_n_rows": len(used),
        "used_predictions_abs_z_max": float(used.z.abs().max()),
        "used_predictions_rows_abs_z_gt_2": used[used.z.abs() > 2][["case", "loss", "eta", "prediction", "body_name", "ratio", "se", "z"]].round(4).to_dict("records"),
    }
    finish_run(out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
