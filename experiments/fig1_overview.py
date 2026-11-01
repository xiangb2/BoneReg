"""Data for paper figure 1 (overview): surface meshes of one S1 test case's segmented CT (the case of figure 2).

Rebuilds the case's scene as experiments/m7_study.py does (same body plan: moving fragments, anchor and static
pieces) and extracts marching-cubes surfaces in world coordinates (mm) of every moving fragment and of the static
bone (anchor and static pieces), at the CT pose. The meshes are derived from patient CT and go to cache/ only;
results/fig1_overview/summary.json records the case, the fragments (name, volume, label ids) and mesh sizes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from skimage.measure import marching_cubes

from experiments.m4_registration import load_hu_mu
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import CLINICAL_VIEWS
from x1nbv.scene.synth import build_pengwin_scene


def mesh(mask: np.ndarray, affine: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Marching cubes of a binary (I, J, K) mask at level 0.5 -> (vertices in world mm, faces)."""
    m = np.pad(mask.astype(np.float32), 1)
    v, f, _, _ = marching_cubes(m, level=0.5, step_size=step)
    v = v - 1.0  # undo the padding
    vw = (affine[:3, :3] @ v.T).T + affine[:3, 3]
    return vw.astype(np.float32), f.astype(np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig2", default="results/fig2_identifiability")
    ap.add_argument("--run", default="results/m7_s1")
    ap.add_argument("--out", default="results/fig1_overview")
    ap.add_argument("--cache", default="cache/fig1_overview")
    ap.add_argument("--step", type=int, default=2, help="marching-cubes step (voxels)")
    args = ap.parse_args()
    out = start_run(args.out, vars(args), seed=0)
    case = json.loads((Path(args.fig2) / "summary.json").read_text(encoding="utf-8"))["case"]
    cid = int(case[7:10])
    cfg = yaml.safe_load((Path(args.run) / "config.yaml").read_text(encoding="utf-8"))
    hu, mu, lab = load_hu_mu(cid)
    del hu
    scene = build_pengwin_scene(cid, CLINICAL_VIEWS, cfg["sid"], np.random.default_rng([cfg["seed"], cid]), n_targets=cfg["n_targets"],
                                target_seed=cfg["seed"], volume_labels=(mu, lab))
    A = mu.affine
    arrays, frags = {}, []
    moving = set()
    for k, f in enumerate(scene.dec.fragments):
        v, fc = mesh(f.mask.data > 0, f.mask.affine, args.step)
        arrays[f"frag{k}_v"], arrays[f"frag{k}_f"] = v, fc
        moving |= set(int(x) for x in f.labels)
        frags.append({"name": f.name, "volume_cm3": scene.volumes_cm3[k], "labels": [int(x) for x in f.labels], "n_faces": int(len(fc))})
    static = (lab > 0) & ~np.isin(lab, sorted(moving))
    v, fc = mesh(static, A, args.step + 1)
    arrays["static_v"], arrays["static_f"] = v, fc
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / f"{case}_meshes.npz", **arrays)
    summary = {"case": case, "fragments": frags, "static_faces": int(len(fc)), "isocenter": [float(x) for x in scene.isocenter],
               "cache_file": str(cache / f"{case}_meshes.npz")}
    finish_run(out, summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
