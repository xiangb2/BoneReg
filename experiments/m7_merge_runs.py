"""Merge M7 study runs that split one protocol's cases into one run folder (local run + cloud parts).

Each part is a run folder of experiments/m7_study.py (config.yaml, meta.json, cases/). A part counts
with the cases it finished (cases/<case>_traj.csv present; a stopped run's unfinished case is left out).
Checks (any failure stops the merge):
- configurations identical except the keys a resume may change (out, resume, n_cases, cases, case_list);
  floats to 1e-9 relative (logged start-up computations differ in the last bits across GPUs);
- the code identical: `git diff` of the study code (the driver's resume check paths) between every
  part's commit and the first part's commit is empty, and no part had uncommitted code changes;
- no case finished in two parts.
Writes <out>/cases (copies), per_shot.csv and trajectories.csv (cases in split order), config.yaml (the
common configuration with case_list = the merged cases and `parts`), meta.json (this merge's provenance
plus every part's commit, GPU, host and times) and summary.json (as the study driver writes it).
experiments/m7_analysis.py reads the merged folder like a single run.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from x1nbv.runlog import finish_run, start_run

REPO = Path(__file__).resolve().parents[1]
CODE = ["x1nbv", "experiments/m7_study.py", "experiments/m7_deepfluoro_planning.py", "experiments/m4_registration.py", "experiments/m5_deepfluoro.py"]
IGNORE = ("out", "resume", "n_cases", "cases", "case_list")


def finished_cases(part: Path) -> list[str]:
    return sorted(p.name[: -len("_traj.csv")] for p in (part / "cases").glob("*_traj.csv"))


def same_code(c1: str, c2: str) -> bool:
    return subprocess.run(["git", "diff", "--quiet", c1, c2, "--", *CODE], cwd=REPO).returncode == 0


def same_value(a, b, rel: float = 1e-9) -> bool:
    """Equality, with floats compared to a relative tolerance: the configuration also logs values the run
    computes at start (the noise generator's calibration), which differ in the last bits across GPUs."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k], rel) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return False
        return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)
    return a == b


def merge(parts: list[Path], out: Path) -> dict:
    cfgs = [yaml.safe_load((p / "config.yaml").read_text(encoding="utf-8")) for p in parts]
    metas = [json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in parts]
    common = {k: v for k, v in cfgs[0].items() if k not in IGNORE}
    for p, c in zip(parts[1:], cfgs[1:]):
        b = {k: v for k, v in c.items() if k not in IGNORE}
        if not same_value(b, common):
            raise SystemExit(f"{p}: configuration differs in {sorted(k for k in set(b) | set(common) if not same_value(b.get(k), common.get(k)))}")
    for p, m in zip(parts, metas):
        if m.get("code_dirty"):
            raise SystemExit(f"{p}: uncommitted code changes at launch")
        if not same_code(metas[0]["commit"], m["commit"]):
            raise SystemExit(f"{p}: study code differs between {metas[0]['commit'][:7]} and {m['commit'][:7]}")
    owner: dict[str, Path] = {}
    for p in parts:
        for c in finished_cases(p):
            if c in owner:
                raise SystemExit(f"{c} finished in both {owner[c]} and {p}")
            owner[c] = p
    split = yaml.safe_load((REPO / "configs/splits/pengwin.yaml").read_text(encoding="utf-8"))[common["split"]]
    order = [f"pengwin{i:03d}" for i in split]
    cases = sorted(owner, key=order.index)
    config = common | {"case_list": [int(c[len("pengwin"):]) for c in cases], "parts": [str(p) for p in parts]}
    out = start_run(out, config, seed=common.get("seed"))
    (out / "cases").mkdir(exist_ok=True)
    for c in cases:
        for f in owner[c].glob(f"cases/{c}*"):
            if f.name in (f"{c}.json", f"{c}_shots.csv", f"{c}_traj.csv"):
                shutil.copy2(f, out / "cases" / f.name)
    shots = [out / "cases" / f"{c}_shots.csv" for c in cases]
    trajs = [out / "cases" / f"{c}_traj.csv" for c in cases]
    shot_df = pd.concat([pd.read_csv(p) for p in shots if p.stat().st_size > 1], ignore_index=True)
    traj_df = pd.concat([pd.read_csv(p) for p in trajs if p.stat().st_size > 1], ignore_index=True)
    shot_df.to_csv(out / "per_shot.csv", index=False)
    traj_df.to_csv(out / "trajectories.csv", index=False)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta["parts"] = {str(p): {k: m.get(k) for k in ("commit", "gpu", "host", "torch", "cuda", "timestamp", "finished", "resumes")}
                     | {"cases": [c for c in cases if owner[c] == p]} for p, m in zip(parts, metas)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    from experiments.m7_study import summarize

    summary = summarize(traj_df, SimpleNamespace(budget=int(common["budget"]))) | {"n_parts": len(parts)}
    finish_run(out, summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True, help="run folders (globs allowed)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    parts: list[Path] = []
    for s in args.parts:
        hits = sorted(Path().glob(s)) if any(ch in s for ch in "*?[") else [Path(s)]
        parts += [h for h in hits if (h / "config.yaml").exists()]
    if not parts:
        raise SystemExit("no parts found")
    s = merge(parts, Path(args.out))
    print(f"{len(parts)} parts, {s['n_cases']} cases, {s['n_trajectories']} trajectories -> {args.out}")


if __name__ == "__main__":
    main()
