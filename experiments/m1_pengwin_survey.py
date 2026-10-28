"""M1: survey PENGWIN Task 1 (geometry, intensities, fragment counts and volumes).

Usage (WSL, repo root):
    python experiments/m1_pengwin_survey.py --out results/m1_pengwin_survey
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from x1nbv.io.pengwin import CASE_IDS, fragment_volumes, group_of, load_case
from x1nbv.runlog import finish_run, start_run


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/m1_pengwin_survey")
    p.add_argument("--min-cm3", type=float, default=2.0, help="identifiability threshold from the brief (merge/ignore below)")
    args = p.parse_args()
    out = start_run(args.out, vars(args))

    case_rows, frag_rows = [], []
    for cid in CASE_IDS:
        c = load_case(cid)
        img, lab = c.image(), c.labels()
        same_grid = img.shape == lab.shape and np.allclose(img.affine, lab.affine, atol=1e-3)
        hu = img.data.float()
        vols = fragment_volumes(lab)
        row = dict(
            case=cid,
            shape=tuple(int(x) for x in img.shape[1:]),
            spacing=tuple(round(float(x), 4) for x in img.spacing),
            orientation="".join(img.orientation),
            same_grid=same_grid,
            hu_min=float(hu.min()),
            hu_p01=float(np.quantile(hu.flatten()[::97].numpy(), 0.01)),
            hu_max=float(hu.max()),
            n_labels=len(vols),
        )
        for g in ("sacrum", "left_hip", "right_hip"):
            gv = {k: v for k, v in vols.items() if group_of(k) == g}
            row[f"{g}_n"] = len(gv)
            row[f"{g}_n_ge_min"] = sum(v >= args.min_cm3 * 1000 for v in gv.values())
        row["n_fragments_ge_min"] = sum(v >= args.min_cm3 * 1000 for v in vols.values())
        row["n_moving_ge_min"] = row["n_fragments_ge_min"] - 1  # minus the anchor
        case_rows.append(row)
        for k, v in vols.items():
            frag_rows.append(dict(case=cid, label=k, group=group_of(k), volume_cm3=v / 1000))
        print(row, flush=True)

    cases = pd.DataFrame(case_rows)
    frags = pd.DataFrame(frag_rows)
    cases.to_csv(out / "cases.csv", index=False)
    frags.to_csv(out / "fragments.csv", index=False)
    minor = frags[~frags.label.isin([1, 11, 21])]
    summary = {
        "n_cases": int(len(cases)),
        "all_same_grid": bool(cases.same_grid.all()),
        "orientations": cases.orientation.value_counts().to_dict(),
        "spacing_xy_range_mm": [float(min(s[0] for s in cases.spacing)), float(max(s[0] for s in cases.spacing))],
        "spacing_z_range_mm": [float(min(s[2] for s in cases.spacing)), float(max(s[2] for s in cases.spacing))],
        "labels_per_case_median": float(cases.n_labels.median()),
        "fragments_ge_min_per_case_hist": cases.n_fragments_ge_min.value_counts().sort_index().to_dict(),
        "moving_fragments_ge_min_total": int(cases.n_moving_ge_min.clip(lower=0).sum()),
        "cases_with_ge1_moving_fragment": int((cases.n_moving_ge_min >= 1).sum()),
        "non_main_fragment_volume_cm3_quantiles": {str(q): float(minor.volume_cm3.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "n_non_main_fragments": int(len(minor)),
        "n_non_main_fragments_below_min": int((minor.volume_cm3 < args.min_cm3).sum()),
        "main_fragment_volume_cm3_median": {g: float(frags[(frags.label == l)].volume_cm3.median()) for g, l in (("sacrum", 1), ("left_hip", 11), ("right_hip", 21))},
    }
    finish_run(out, summary)
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
