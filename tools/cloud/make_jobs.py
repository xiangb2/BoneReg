"""Write the job list for the M7 PENGWIN studies on a rented machine (one study-driver run per case).

Each job runs experiments/m7_study.py for one test case into <study parts dir>/pengwinNNN (a complete
run folder: config, meta, cases/, summary.json); experiments/m7_merge_runs.py merges the parts (and the
local run's cases) into one study folder. The commands are the M7 protocol's (progress/DECISIONS.md,
"M7 protocol" and "M7 scope restored"); every option except --out, --cases and --resume is identical to
the local S1 run results/m7_main, so the parts merge with it.

Studies and case positions (1-based, in the test split order of configs/splits/pengwin.yaml):
    s1  tracked, A = 1, 10 policies, random x 5   (positions given by --s1, e.g. 4-60)
    s2  untracked, repositioning error 1 deg / 10 mm per axis, 5 policies, random x 3   (--s2, 1-15)
    s3  tracked, A = 0.5, 5 policies, random x 3   (--s3, 1-15)
    hw  the S1 command on cases already run locally (hardware reproducibility check)   (--hw, e.g. 1)
    s5  persistent model error (DECISIONS 2026-11-01): S1's noise, registration model from a segmentation with
        2 mm boundary error, 5 policies, random x 3   (--s5, 1-15)
    ob  oracle-basin ablation (DECISIONS 2026-10-31): the oracle-start run's options (results/m7_oracle:
        S1 policies, random x 3) with --oracle-basin instead of --oracle-start   (--ob, 1-30)
Estimated minutes order the queue (longest first); they are rough per-study averages.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REG = ("--alpha-from results/m7_calibration_analysis/summary.json --alpha-key chosen.alpha "
       "--calib-summary results/m7_calibration_analysis/summary.json "
       "--n-starts 2 --search-starts none --select map_polished --coarse-prior --body-hop --temper 4 --restart-from-prior")
S1 = "--policies minimax aopt dopt eopt eig_full eig_diag fixed max_angle gradient random --random-seeds 5 --budget 6 --noise-amplitude 1.0"
STUDIES = {
    "s1": ("results/m7_main_parts", S1, 95),
    "s2": ("results/m7_untracked_parts", "--policies minimax aopt fixed max_angle random --random-seeds 3 --budget 6 --noise-amplitude 1.0 "
           "--setting untracked --exec-sigma-rot-deg 1.0 --exec-sigma-trans-mm 10 --cam-sigma-rot-deg 1.0 --cam-sigma-trans-mm 10", 130),
    "s3": ("results/m7_noise05_parts", "--policies minimax aopt fixed max_angle random --random-seeds 3 --budget 6 --noise-amplitude 0.5", 55),
    "hw": ("results/m7_hwcheck_parts", S1, 95),
    "ob": ("results/m7_oracle_basin_parts", S1.replace("--random-seeds 5", "--random-seeds 3") + " --oracle-basin", 35),
    "s5": ("results/m7_segerror_parts", "--policies minimax aopt fixed max_angle random --random-seeds 3 --budget 6 --noise-amplitude 1.0 "
           "--seg-error-mm 2 --seg-corr-mm 10", 65),
}


def positions(spec: str | None) -> list[int]:
    """'4-60' or '1,3,5-7' -> 1-based positions."""
    if not spec:
        return []
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cloud_jobs.tsv")
    ap.add_argument("--python", default="~/miniforge3/envs/x1/bin/python")
    for s in STUDIES:
        ap.add_argument(f"--{s}", default=None, help="test-split positions, e.g. 4-60")
    args = ap.parse_args()
    test = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))["test"]
    lines = ["# job\test_min\tdone\tcommand"]
    for s, (parts, opts, est) in STUDIES.items():
        for p in positions(getattr(args, s)):
            cid = test[p - 1]
            out = f"{parts}/pengwin{cid:03d}"
            cmd = (f"mkdir -p {out} && PYTHONPATH=$PWD {args.python} -W ignore experiments/m7_study.py --out {out} --split test "
                   f"--cases {cid} {opts} {REG} --resume")
            lines.append(f"{s}_pengwin{cid:03d}\t{est}\t{out}/summary.json\t{cmd}")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines) - 1} jobs -> {args.out}")


if __name__ == "__main__":
    main()
