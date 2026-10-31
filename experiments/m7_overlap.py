"""Projected overlap of each fragment and the S1 endpoints stratified by it (brief 8.1: "stratify by fragment
volume and projected overlap"; the volume strata are in m7_analysis).

Overlap of fragment k in a view: the share of bone attenuation inside k's projected footprint that belongs to
other bone,
    o_k = sum_F b_k / sum_F (f_k + b_k),   F = {f_k > 0.05 max f_k},
with f_k the line integral of k's excess attenuation at its ground-truth pose, and b_k that of all other bone:
the other moving fragments at their ground-truth poses plus the static bone (anchor, static pieces), i.e.
max(f_B - f_soft, 0) on labelled voxels of the background. Soft tissue is excluded. o_k = 0: nothing else
projects onto the fragment; o_k -> 1: the fragment is buried under other bone. Computed for the clinical views
(AP, inlet, outlet) at 128 px; the analysis uses AP, the first shot of every trajectory. The scene is rebuilt
exactly as experiments/m7_study.py builds it (same seeds; volumes checked against the run's case files).

Analysis (S1, results/m7_s1): bodies split into overlap tertiles (over all S1 bodies); per tertile, per policy,
the shots until the body's own true mTRE <= t (per case the mean over its bodies in the tertile, random averaged
over seeds; minimax minus each baseline as in m7_analysis, Holm over the baselines within the tertile); over
unique registrations: gross rate (> 5 mm), flag rate and coverage of the unflagged bounds by tertile; Spearman
correlation of overlap with volume, and the gross rate by overlap within volume classes (< 35, >= 35 cm^3).

Writes results/m7_overlap/{overlap.csv, summary.json}.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

from experiments.m4_registration import load_hu_mu
from experiments.m7_analysis import load, paired
from x1nbv.render.multibody import MultiBodyRenderer
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.fragments import Decomposition
from x1nbv.scene.synth import PENGWIN_INTR, build_pengwin_scene
from x1nbv.scene.volume import Volume

DEV = "cuda"


def case_overlaps(cid: int, cfg: dict, res: int) -> list[dict]:
    hu, mu, lab = load_hu_mu(cid)
    del hu
    scene = build_pengwin_scene(cid, CLINICAL_VIEWS, cfg["sid"], np.random.default_rng([cfg["seed"], cid]),
                                n_targets=cfg["n_targets"], target_seed=cfg["seed"], volume_labels=(mu, lab))
    if scene is None:
        return []
    dec = scene.dec
    bg = dec.background
    if bg.shape != lab.shape:
        raise ValueError(f"case {cid}: background grid {bg.shape} != labels {lab.shape}")
    static = Volume(np.where(lab > 0, np.maximum(bg.data - dec.soft_value, 0.0), 0.0).astype(np.float32), bg.affine.copy())
    del mu, lab
    r = MultiBodyRenderer(Decomposition(dec.soft_value, static, dec.fragments, dec.stats), PENGWIN_INTR.resized(res),
                          device=DEV, backend="triton", supersample=2)
    rt = torch.from_numpy(scene.rt_inv).to(DEV, torch.float64)
    T = torch.from_numpy(scene.T_gt).to(DEV, torch.float64)
    with torch.no_grad():
        b_static = r.render_background(rt)[:, 0].double()  # (V, H, W)
        f = torch.stack([r.render_fragment(k, rt, T[k])[:, 0].double() for k in range(scene.n_bodies)])  # (K, V, H, W)
    rows = []
    for k in range(scene.n_bodies):
        other = b_static + f.sum(0) - f[k]
        for v, vname in enumerate(scene.view_names):
            fk = f[k, v]
            m = fk > 0.05 * fk.max().clamp(min=1e-12)
            num, den = float(other[v][m].sum()), float((fk + other[v])[m].sum())
            rows.append({"case": f"pengwin{cid:03d}", "body": k, "name": scene.names[k], "volume_cm3": scene.volumes_cm3[k],
                         "view": vname, "overlap": num / den if den > 0 else float("nan"), "footprint_px": int(m.sum())})
    del r
    torch.cuda.empty_cache()
    return rows


def analyse(ov: pd.DataFrame, run: Path, t_list: list[float], n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ap = ov[ov.view == "AP"].set_index(["case", "body"])
    edges = np.quantile(ap.overlap, [0, 1 / 3, 2 / 3, 1])
    labels = ["low", "middle", "high"]
    tert = pd.cut(ap.overlap, edges, labels=labels, include_lowest=True)
    out: dict = {"tertile_edges": [float(e) for e in edges], "n_bodies": int(len(ap)),
                 "spearman_overlap_volume": float(stats.spearmanr(ap.overlap, ap.volume_cm3).statistic),
                 "overlap_by_view_median": {v: float(g.overlap.median()) for v, g in ov.groupby("view")}}
    d = load(run)
    budget = int(yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["budget"])
    for t in t_list:
        rows = []
        for (case, pol, sd), g in d.groupby(["case", "policy", "seed"]):
            g = g.sort_values("shot")
            tm = np.array(g.true_mtre.tolist(), dtype=float)
            shots = g.shot.to_numpy()
            for k in range(tm.shape[1]):
                hit = tm[:, k] <= t
                rows.append({"case": case, "policy": pol, "seed": sd, "body": k,
                             "shots_to_true": int(shots[hit][0]) if hit.any() else budget + 1})
        be = pd.DataFrame(rows)
        be["tertile"] = [tert.get((c, b)) for c, b in zip(be.case, be.body)]
        res = {}
        for lab_, g in be.groupby("tertile", observed=True):
            pcb = g.groupby(["case", "policy"]).shots_to_true.mean().reset_index()
            res[str(lab_)] = {"n_bodies": int(g[["case", "body"]].drop_duplicates().shape[0]), "n_cases": int(g.case.nunique()),
                              "mean_shots_to_true": {p: float(x.shots_to_true.mean()) for p, x in pcb.groupby("policy")},
                              "paired_shots_to_true": paired(pcb, "minimax", "shots_to_true", n_boot, rng)}
        out[f"t={t}"] = res
    u = d.drop_duplicates(["case", "path"])
    rows = []
    for _, r in u.iterrows():
        fl = set(r.flagged) if isinstance(r.flagged, list) else set()
        for k in range(len(r.true_mtre)):
            rows.append({"case": r.case, "body": k, "shot": r.shot, "true": r.true_mtre[k], "bound": r.bound[k], "flagged": k in fl})
    b = pd.DataFrame(rows)
    b["tertile"] = [tert.get((c, k)) for c, k in zip(b.case, b.body)]
    b["volume_cm3"] = [ap.volume_cm3.get((c, k)) for c, k in zip(b.case, b.body)]
    reg = {}
    for lab_, g in b.groupby("tertile", observed=True):
        ug = g[~g.flagged]
        reg[str(lab_)] = {"n": int(len(g)), "gross_rate": float((g.true > 5).mean()), "flag_rate": float(g.flagged.mean()),
                          "coverage_unflagged": float((ug.true <= ug.bound).mean()),
                          "coverage_unflagged_nongross": float((ug.true <= ug.bound)[ug.true <= 5].mean()),
                          "median_true_shot2plus": float(g[g.shot >= 2].true.median())}
    out["registrations_by_tertile"] = reg
    out["gross_rate_by_volume_and_tertile"] = {
        vc: {str(lab_): float((x.true > 5).mean()) for lab_, x in g.groupby("tertile", observed=True)}
        for vc, g in (("lt35", b[b.volume_cm3 < 35]), ("ge35", b[b.volume_cm3 >= 35]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/m7_s1")
    ap.add_argument("--out", default="results/m7_overlap")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--thresholds", type=float, nargs="*", default=[2.0, 1.0])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--analysis-only", action="store_true", help="reuse overlap.csv in --out")
    ap.add_argument("--cases", type=int, nargs="*", help="smoke test on these cases (skips the analysis)")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    ov_path = Path(args.out) / "overlap.csv"
    prev = pd.read_csv(ov_path) if args.analysis_only else None
    out = start_run(args.out, vars(args), seed=args.seed)
    torch.cuda.set_per_process_memory_fraction(0.85)
    if prev is None:
        cases = args.cases or sorted(int(p.stem[7:10]) for p in (run / "cases").glob("pengwin???.json"))
        rows = []
        for cid in cases:
            rows += case_overlaps(cid, cfg, args.res)
            j = json.loads((run / "cases" / f"pengwin{cid:03d}.json").read_text(encoding="utf-8"))
            got = [r["volume_cm3"] for r in rows if r["case"] == f"pengwin{cid:03d}" and r["view"] == "AP"]
            if got != j["volumes_cm3"]:
                raise SystemExit(f"case {cid}: rebuilt scene volumes {got} differ from the run's {j['volumes_cm3']}")
            print(f"pengwin{cid:03d}: AP overlap " + ", ".join(f"{r['overlap']:.2f}" for r in rows
                                                              if r["case"] == f"pengwin{cid:03d}" and r["view"] == "AP"), flush=True)
        prev = pd.DataFrame(rows)
    prev.to_csv(out / "overlap.csv", index=False)
    if args.cases:
        print(prev.to_string())
        return
    summary = analyse(prev, run, args.thresholds, args.n_boot, args.seed)
    finish_run(out, summary)
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("t=")}, indent=1))
    for lab, v in summary["t=2.0"].items():
        pp = v["paired_shots_to_true"]
        print(lab, v["n_bodies"], {p: round(x, 2) for p, x in v["mean_shots_to_true"].items()},
              {p: (round(x["mean_diff"], 2), round(x["holm_p"], 3)) for p, x in pp.items() if p in ("fixed", "dopt", "aopt")})


if __name__ == "__main__":
    main()
