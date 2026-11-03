"""Protocol record for the supplement: when each study decision was fixed, and which data split every logged run used.

1. Decisions: for each DECISIONS.md entry listed in DECISIONS below, the commit that introduced its heading
   (git log -S, earliest) and that commit's time in UTC.
2. Split use: for every run folder with a meta.json under results/ and cache/ (pilots, stopped runs), its start time
   (UTC) and the PENGWIN cases it used, found as "pengwinNNN" in its config, CSV and JSON files plus the config's
   split / cases fields, classified by configs/splits/pengwin.yaml. Local runs (host "A") log local time (America/Chicago:
   UTC-5 until 2026-11-01 02:00, UTC-6 after); rented pods log UTC.
3. Checks: the first run on the calibration and on the test split, and every run that used test cases before the
   first test-split study run (results/m7_main).

Writes results/protocol_record/{summary.json, runs.csv}.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import pandas as pd
import yaml

from x1nbv.runlog import finish_run, start_run

# (short label for the table, heading text as in DECISIONS.md, relation to the test split as stated in the entry)
DECISIONS = [
    ("Case split: development, calibration, test", "PENGWIN case split (dev / calib / test)"),
    ("Realistic per-view uncertainty (redesign)", "M7 redesign around realistic per-view uncertainty"),
    ("Noise amplitude $\\eta=1$ ($\\eta=0.5$ sensitivity)", "M7 realistic-noise amplitude"),
    ("Registration for realistic noise (tempering, search)", "M7 registration and certification revised"),
    ("Study protocol: settings, policies, endpoints, statistics", "M7 protocol (fixed before the calib and test runs)"),
    ("Calibration rule amended", "M7 calibration rule amended"),
    ("Stable certification rule added", "Sequential stability rule for certification"),
    ("S1 reduced to 20 cases (compute)", "M7 scope reduced"),
    ("S1 restored to 60 cases (rented GPUs)", "M7 scope restored"),
    ("Gradient baseline fix; S4 re-run from scratch", "Gradient baseline on clustered"),
    ("Real-image start set: post hoc diagnostic", "Real images: the M7 registration loses"),
    ("S2 deviation found; re-run", "S2 (untracked) did not run"),
    ("Oracle-start ablation (pre-specified)", "Oracle-start ablation (brief 8.2)"),
    ("Oracle-basin ablation (post hoc)", "Oracle-basin ablation: designed"),
    ("Common five-shot horizon; false stops (post hoc)", "Reporting corrected after an internal review"),
    ("S5 persistent model error: design and readings", "S5: persistent model error (segmentation), fixed before running"),
]
CASE_RE = re.compile(r"pengwin(\d{3})")
LOCAL_TZ = ZoneInfo("America/Chicago")  # local runs (host A) log wall-clock time


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def decision_commits() -> list[dict]:
    rows = []
    for label, heading in DECISIONS:
        out = git("log", "--format=%h %H %aI", "-S", heading, "--", "progress/DECISIONS.md").splitlines()
        if not out:
            raise SystemExit(f"heading not found in git history: {heading}")
        short, full, iso = out[-1].split()  # earliest commit that added the heading
        t = datetime.fromisoformat(iso).astimezone(timezone.utc)
        rows.append({"label": label, "heading": heading, "commit": short, "commit_full": full, "utc": t.strftime("%Y-%m-%d %H:%M")})
    return rows


def run_start_utc(meta: dict) -> datetime | None:
    ts = meta.get("timestamp")
    if not ts:
        return None
    t = datetime.fromisoformat(ts)
    if meta.get("host") == "A":
        return t.replace(tzinfo=LOCAL_TZ).astimezone(timezone.utc)
    return t.replace(tzinfo=timezone.utc)


def cases_of(run: Path, max_bytes: int) -> set[int]:
    ids: set[int] = set()
    for p in [run / "config.yaml", *run.rglob("*.csv"), *run.rglob("*.json")]:
        if p.exists() and p.stat().st_size <= max_bytes:
            ids |= {int(m) for m in CASE_RE.findall(p.read_text(encoding="utf-8", errors="replace"))}
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/protocol_record")
    ap.add_argument("--roots", nargs="+", default=["results", "cache"])
    ap.add_argument("--max-mb", type=float, default=200.0)
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    split = yaml.safe_load(Path("configs/splits/pengwin.yaml").read_text(encoding="utf-8"))
    which = {c: s for s in ("dev", "calib", "test") for c in split[s]}
    rows = []
    for root in map(Path, args.roots):
        for meta_p in sorted(root.rglob("meta.json")):
            run = meta_p.parent
            if run.resolve() == out.resolve():
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) if (run / "config.yaml").exists() else {}
            cfg = cfg if isinstance(cfg, dict) else {}
            ids = cases_of(run, int(args.max_mb * 2**20))
            if isinstance(cfg.get("cases"), list) and all(isinstance(c, int) for c in cfg["cases"]):
                ids |= set(cfg["cases"])
            t = run_start_utc(meta)
            # the cases found decide; the config's split counts only when no case id is recorded (an explicit
            # case list overrides the split argument, e.g. a pilot on a dev case with the default split "calib")
            rows.append({"run": run.as_posix(), "start_utc": t.strftime("%Y-%m-%d %H:%M") if t else None, "host": meta.get("host"),
                         "commit": (meta.get("commit") or "")[:7], "config_split": None if ids else cfg.get("split"),
                         "n_dev": sum(which.get(c) == "dev" for c in ids), "n_calib": sum(which.get(c) == "calib" for c in ids),
                         "n_test": sum(which.get(c) == "test" for c in ids),
                         "test_cases": sorted(c for c in ids if which.get(c) == "test")})
    runs = pd.DataFrame(rows).sort_values("start_utc", na_position="last")
    runs.to_csv(out / "runs.csv", index=False)
    uses = lambda s: runs[(runs[f"n_{s}"] > 0) | (runs.config_split == s)].dropna(subset=["start_utc"])
    first_calib, first_test = uses("calib").iloc[0], uses("test").iloc[0]
    study_start = runs[runs.run == "results/m7_main"].start_utc.iloc[0]
    before = uses("test")[uses("test").start_utc < study_start]
    dec = decision_commits()
    summary = {
        "decisions": dec,
        "first_calib_run": {"run": first_calib.run, "start_utc": first_calib.start_utc, "commit": first_calib.commit},
        "first_test_run": {"run": first_test.run, "start_utc": first_test.start_utc, "commit": first_test.commit},
        "first_test_study_run": {"run": "results/m7_main", "start_utc": study_start},
        "test_use_before_study": before[["run", "start_utc", "test_cases"]].to_dict("records"),
        "test_use_runs": uses("test")[["run", "start_utc", "n_test"]].to_dict("records"),
        "n_runs_scanned": int(len(runs)),
    }
    finish_run(out, summary)
    for d in dec:
        print(f"{d['utc']}  {d['commit']}  {d['label']}")
    print("first calib run:", summary["first_calib_run"])
    print("first test run:", summary["first_test_run"])
    print("test use before the study:", summary["test_use_before_study"])


if __name__ == "__main__":
    main()
