"""File-based bridge to DeepDRR, which renders the "measured" fluoroscopy images (no inverse crime).

DeepDRR is GPLv3: it is never imported here. `tools/deepdrr_render.py` is a separate program that runs
in its own env (deepdrr-env) and exchanges only files with this module:

    write_scene(dir, volume_hu, views, ...)  ->  dir/scene.json + dir/volume_hu.nii.gz
    run_deepdrr(dir)                         ->  subprocess: <deepdrr python> tools/deepdrr_render.py dir
    read_outputs(dir)                        <-  intensity.npy, intensity_clean.npy, photon_prob.npy,
                                                 [intensity_expected.npy, photon_prob_expected.npy],
                                                 flat_field.npy, meta.json

Conventions are ours throughout (the tool converts): the volume is HU with `Volume.affine` mapping voxel
index (i, j, k, 1) to world RAS mm (voxel centres at integer indices); each view is (Intrinsics,
rt_inv) with rt_inv the 4x4 camera-to-world matrix of a nanodrr camera (source at the origin, detector
at z = +sdd) and K = Intrinsics.K() in pixels, pixel [r, c] centred at (c + 0.5, r + 0.5). Output
images are indexed [view, r, c]. -log(intensity / flat_field) is the line-integral-like image
(`neglog`); DeepDRR is polychromatic with thresholded materials, so it is monotone in, but not equal
to, nanodrr's mu line integral.

DeepDRR's `step` is in mm (the tool's docstring cites the kernel). DeepDRR gives -1000 HU air a density
of 0.001 g/cm^3 and attenuates it inside the CT box only (nanodrr's mu is 0 there), so the box
silhouette shows as a faint step in -log(I/I0) (0.0013-0.0065 for PENGWIN case 2, M4 views). Geometry verified in
experiments/m4_deepdrr_geometry.py. Scene directories must live under the gitignored `scenes/` or
`cache/` folders: they hold patient-derived images.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry import Intrinsics
from ..scene.volume import Volume

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "deepdrr_render.py"
SCENE_ROOTS = (REPO / "scenes", REPO / "cache")
DEFAULT_PYTHON = "~/miniforge3/envs/deepdrr-env/bin/python"
VOLUME_FILE = "volume_hu.nii.gz"
DEFAULT_DEEPDRR: dict[str, Any] = {"spectrum": "90KV_AL40", "step": 0.1, "mode": "linear", "use_thresholding": True}
OUTPUT_ARRAYS = (
    "intensity",
    "intensity_clean",
    "photon_prob",
    "intensity_expected",
    "photon_prob_expected",
    "flat_field",
)
BONE_MASK_FILE = "bone_mask.nii.gz"


def deepdrr_python() -> str:
    """Interpreter of deepdrr-env; override with the X1_DEEPDRR_PYTHON environment variable."""
    return os.path.expanduser(os.environ.get("X1_DEEPDRR_PYTHON", DEFAULT_PYTHON))


def check_scene_dir(scene_dir: str | Path) -> Path:
    """Resolved scene dir; must be inside scenes/ or cache/ of the repo (both gitignored)."""
    p = Path(scene_dir).resolve()
    if not any(p == r or r in p.parents for r in SCENE_ROOTS):
        raise ValueError(f"scene dir {p} must be under {SCENE_ROOTS[0]} or {SCENE_ROOTS[1]}")
    return p


def view_to_json(intr: Intrinsics, rt_inv: np.ndarray) -> dict[str, Any]:
    """One view as JSON: K (3x3 px), rt_inv (4x4 camera->world), sdd (mm), height, width."""
    T = np.asarray(rt_inv, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"rt_inv must be 4x4, got {T.shape}")
    return {
        "K": intr.K().numpy().tolist(),
        "rt_inv": T.tolist(),
        "sdd": float(intr.sdd),
        "height": int(intr.height),
        "width": int(intr.width),
    }


def view_from_json(d: dict[str, Any]) -> tuple[Intrinsics, np.ndarray]:
    """Inverse of `view_to_json` (K must be a pinhole K with zero skew, as Intrinsics.K() builds)."""
    K = np.asarray(d["K"], dtype=np.float64)
    sdd, H, W = float(d["sdd"]), int(d["height"]), int(d["width"])
    if K[0, 1] != 0.0 or K[1, 0] != 0.0 or K[2].tolist() != [0.0, 0.0, 1.0]:
        raise ValueError("K is not a zero-skew pinhole matrix")
    delx, dely = sdd / K[0, 0], sdd / K[1, 1]
    intr = Intrinsics(sdd=sdd, delx=delx, dely=dely, x0=(K[0, 2] - W / 2.0) * delx, y0=(K[1, 2] - H / 2.0) * dely, height=H, width=W)
    return intr, np.asarray(d["rt_inv"], dtype=np.float64)


def scene_dict(
    affine: np.ndarray,
    views: list[tuple[Intrinsics, np.ndarray]],
    deepdrr: dict[str, Any] | None = None,
    scatter: dict[str, float] | None = None,
    noise: dict[str, float] | None = None,
    seed: int = 0,
    volume_file: str = VOLUME_FILE,
) -> dict[str, Any]:
    """The scene.json content (pure Python; see tools/deepdrr_render.py for the schema)."""
    if not views:
        raise ValueError("at least one view is required")
    if scatter is not None and set(scatter) != {"spr", "sigma_px"}:
        raise ValueError("scatter must be {'spr', 'sigma_px'}")
    if noise is not None and set(noise) != {"photon_count"}:
        raise ValueError("noise must be {'photon_count'}")
    return {
        "volume": volume_file,
        "affine": np.asarray(affine, dtype=np.float64).tolist(),
        "views": [view_to_json(i, T) for i, T in views],
        "deepdrr": {**DEFAULT_DEEPDRR, **(deepdrr or {})},
        "scatter": None if scatter is None else {k: float(v) for k, v in scatter.items()},
        "noise": None if noise is None else {k: float(v) for k, v in noise.items()},
        "seed": int(seed),
    }


def write_nifti(path: Path, volume: Volume) -> None:
    """float32 NIfTI of volume.data[i, j, k] with sform = qform = volume.affine (stored as float32)."""
    import nibabel as nib

    img = nib.Nifti1Image(np.asarray(volume.data, dtype=np.float32), np.asarray(volume.affine, dtype=np.float64))
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))


def write_scene(
    scene_dir: str | Path,
    volume_hu: Volume,
    views: list[tuple[Intrinsics, np.ndarray]],
    deepdrr: dict[str, Any] | None = None,
    scatter: dict[str, float] | None = None,
    noise: dict[str, float] | None = None,
    seed: int = 0,
    check_root: bool = True,
    bone_mask: Volume | None = None,
    batch: dict[str, Any] | None = None,
) -> Path:
    """Write volume_hu.nii.gz and scene.json; returns the scene dir. Old outputs there are removed.

    deepdrr: overrides of DEFAULT_DEEPDRR, plus the tool's options `index_offset_fix` (default True) and
    `egl` ("auto"). scatter: {"spr", "sigma_px"} or None. noise: {"photon_count"} or None.
    check_root=False skips the scenes/ | cache/ location rule (unit tests in tmp dirs only).
    """
    d = check_scene_dir(scene_dir) if check_root else Path(scene_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    for name in (*OUTPUT_ARRAYS, "meta", "pyramid_*"):
        for f in d.glob(f"{name}.*"):
            f.unlink()
    scene = scene_dict(volume_hu.affine, views, deepdrr, scatter, noise, seed)
    if bone_mask is not None:
        if bone_mask.shape != volume_hu.shape or not np.allclose(bone_mask.affine, volume_hu.affine):
            raise ValueError("bone_mask must be on the volume grid")
        write_nifti(d / BONE_MASK_FILE, Volume(bone_mask.data.astype(np.uint8), bone_mask.affine))
        scene["bone_mask"] = BONE_MASK_FILE
        scene["deepdrr"]["materials"] = "labels+threshold"
    if batch is not None:
        scene["batch"] = batch
    write_nifti(d / VOLUME_FILE, volume_hu)
    (d / "scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8", newline="\n")
    return d


def run_deepdrr(scene_dir: str | Path, timeout_s: float = 1800.0) -> dict[str, Any]:
    """Run the tool on a written scene in deepdrr-env; returns its meta.json. Raises with stderr on failure."""
    d = Path(scene_dir).resolve()
    cmd = [deepdrr_python(), str(TOOL), str(d)]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}  # no cross-env imports
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=str(REPO), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"DeepDRR tool failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-6000:]}")
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def read_outputs(scene_dir: str | Path) -> dict[str, Any]:
    """Arrays written by the tool ([view, r, c] float32; flat_field 0-d float64) plus 'meta' and 'scene'."""
    d = Path(scene_dir).resolve()
    out: dict[str, Any] = {}
    for name in OUTPUT_ARRAYS:
        f = d / f"{name}.npy"
        if f.exists():
            out[name] = np.load(f)
    for f in sorted(d.glob("pyramid_*.npy")):
        out[f.stem] = np.load(f)
    out["meta"] = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    out["scene"] = json.loads((d / "scene.json").read_text(encoding="utf-8"))
    return out


def neglog(intensity: np.ndarray, flat_field: np.ndarray | float, floor: float = 1e-12) -> np.ndarray:
    """-log(intensity / I0): the line-integral-like image (intensity clipped below at floor * I0)."""
    I0 = np.asarray(flat_field, dtype=np.float64)
    return -np.log(np.maximum(np.asarray(intensity, dtype=np.float64) / I0, floor))
