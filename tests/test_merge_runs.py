"""experiments/m7_merge_runs.py: parts of one M7 protocol merge into one run; mismatches are refused."""

import json
import subprocess

import pandas as pd
import pytest
import yaml

from experiments.m7_merge_runs import REPO, merge

HEAD = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def make_part(root, name, cases, budget=6, extra=None):
    p = root / name
    (p / "cases").mkdir(parents=True)
    cfg = {"out": str(p), "split": "test", "budget": budget, "cases": cases, "n_cases": 60, "seed": 0, "alpha": 2.4} | (extra or {})
    (p / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (p / "meta.json").write_text(json.dumps({"commit": HEAD, "code_dirty": False, "gpu": "test"}), encoding="utf-8")
    for cid in cases:
        c = f"pengwin{cid:03d}"
        pd.DataFrame([{"case": c, "policy": "minimax", "seed": 0, "shot": s, "true_max": 1.0} for s in (1, 2)]).to_csv(p / "cases" / f"{c}_shots.csv", index=False)
        pd.DataFrame([{"case": c, "policy": "minimax", "seed": 0, "shots_to_certified": 2, "shots_to_true_below": 1,
                       "n_false_certified": 0}]).to_csv(p / "cases" / f"{c}_traj.csv", index=False)
        (p / "cases" / f"{c}.json").write_text("{}", encoding="utf-8")
    return p


def test_merge_orders_cases_by_split(tmp_path):
    # test split order starts 31, 70, 90, 74
    a = make_part(tmp_path, "a", [90, 31])
    b = make_part(tmp_path, "b", [74])
    (b / "cases" / "pengwin070_shots.csv").write_text("x\n", encoding="utf-8")  # unfinished case (no _traj.csv): ignored
    s = merge([a, b], tmp_path / "m")
    d = pd.read_csv(tmp_path / "m" / "per_shot.csv")
    assert list(dict.fromkeys(d.case)) == ["pengwin031", "pengwin090", "pengwin074"]
    cfg = yaml.safe_load((tmp_path / "m" / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["case_list"] == [31, 90, 74] and len(cfg["parts"]) == 2
    meta = json.loads((tmp_path / "m" / "meta.json").read_text(encoding="utf-8"))
    assert meta["parts"][str(b)]["cases"] == ["pengwin074"]
    assert s["n_cases"] == 3 and not (tmp_path / "m" / "cases" / "pengwin070_shots.csv").exists()


def test_merge_refuses_duplicates_and_config_changes(tmp_path):
    a = make_part(tmp_path, "a", [31])
    with pytest.raises(SystemExit, match="both"):
        merge([a, make_part(tmp_path, "b", [31])], tmp_path / "m1")
    with pytest.raises(SystemExit, match="budget"):
        merge([a, make_part(tmp_path, "c", [70], budget=5)], tmp_path / "m2")


def test_merge_tolerates_last_bit_float_differences(tmp_path):
    cal = {"var_factor": 0.8927472374640777, "errors": [0.09313838782471318, 0.0206616366365010]}
    a = make_part(tmp_path, "a", [31], extra={"noise_calibration": cal})
    b = make_part(tmp_path, "b", [70], extra={"noise_calibration": {"var_factor": 0.8927472374640768,
                                                                    "errors": [0.09313838782472, 0.02066163663650052]}})
    assert merge([a, b], tmp_path / "m")["n_cases"] == 2
    c = make_part(tmp_path, "c", [90], extra={"noise_calibration": {"var_factor": 0.8927, "errors": cal["errors"]}})
    with pytest.raises(SystemExit, match="noise_calibration"):
        merge([a, c], tmp_path / "m2")
