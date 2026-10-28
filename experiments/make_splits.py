"""Fixed PENGWIN case split (written once, committed as configs/splits/pengwin.yaml).

dev (10): the cases already used for development in M2 and M3 (renderer checks, Fisher checks,
    Monte Carlo); all further pilots and tuning also use only these. Never reported as results.
calib (30): M4 registration gate (first 20 usable cases in split order) and M5 calibration.
test (60): untouched until the main study (M7).
calib and test are one seeded permutation of the remaining 90 case ids; split order = permutation
order. (The M1 survey and the M2 body-plan statistics read all 100 label maps; nothing was tuned on
them.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from x1nbv.io.pengwin import CASE_IDS

DEV = [2, 4, 8, 18, 26, 30, 48, 59, 78, 82]  # results/m2_multibody, m3_fisher_checks, m3_monte_carlo*


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--out", default="configs/splits/pengwin.yaml")
    ap.add_argument("--n-calib", type=int, default=30)
    args = ap.parse_args()
    rest = np.array([i for i in CASE_IDS if i not in DEV])
    perm = np.random.default_rng(args.seed).permutation(rest).tolist()
    split = {
        "description": "PENGWIN Task 1 case split by patient (one CT per patient). See experiments/make_splits.py.",
        "seed": args.seed,
        "dev": DEV,
        "calib": perm[: args.n_calib],
        "test": perm[args.n_calib :],
    }
    assert len(set(split["dev"]) | set(split["calib"]) | set(split["test"])) == len(CASE_IDS)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(split, sort_keys=False, default_flow_style=None), encoding="utf-8")
    print(split)


if __name__ == "__main__":
    main()
