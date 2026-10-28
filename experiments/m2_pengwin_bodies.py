"""Body plans for all PENGWIN cases under the main anchor rule and the all-bodies-move ablation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from x1nbv.io.pengwin import CASE_IDS, load_case
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.fragments import pengwin_body_plan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m2_pengwin_bodies")
    ap.add_argument("--min-volume-mm3", type=float, default=2000.0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args))
    rows = []
    for cid in CASE_IDS:
        lab = load_case(cid).labels()
        arr = lab.data[0].numpy().astype(np.int16)
        vox = float(np.prod(lab.spacing))
        main = pengwin_body_plan(arr, vox, args.min_volume_mm3, anchor="sacrum+hip")
        abl = pengwin_body_plan(arr, vox, args.min_volume_mm3, anchor="sacrum")
        rows.append(
            {
                "case": cid,
                "n_moving": main.n_moving,
                "n_moving_ablation": abl.n_moving,
                "least_injured_hip": main.info["least_injured_hip"],
                "hip_tie": main.info["hip_tie"],
                "anchor_labels": " ".join(map(str, main.anchor_labels)),
                "moving": " ".join(main.names),
                "n_small_merged": main.info["n_small_merged"],
                "n_small_static": main.info["n_small_static"],
                "main_not_annotated_main": " ".join(
                    g for g, ok in main.info["main_label_is_annotated_main"].items() if not ok
                ),
                "n_big_sacrum": main.info["n_big_per_group"]["sacrum"],
                "n_big_left_hip": main.info["n_big_per_group"]["left_hip"],
                "n_big_right_hip": main.info["n_big_per_group"]["right_hip"],
            }
        )
        print(cid, rows[-1]["n_moving"], rows[-1]["moving"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "cases.csv", index=False)
    summary = {
        "n_cases": len(df),
        "n_moving_hist": dict(sorted(Counter(df.n_moving).items())),
        "n_moving_total": int(df.n_moving.sum()),
        "n_moving_mean": float(df.n_moving.mean()),
        "n_moving_ablation_hist": dict(sorted(Counter(df.n_moving_ablation).items())),
        "n_moving_ablation_total": int(df.n_moving_ablation.sum()),
        "least_injured_hip": dict(Counter(df.least_injured_hip)),
        "hip_ties": int(df.hip_tie.sum()),
        "small_merged_total": int(df.n_small_merged.sum()),
        "small_static_total": int(df.n_small_static.sum()),
        "cases_main_label_not_annotated_main": int((df.main_not_annotated_main != "").sum()),
        "cases_without_moving_body": int((df.n_moving == 0).sum()),
    }
    summary = json.loads(json.dumps(summary, default=int))
    finish_run(out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
