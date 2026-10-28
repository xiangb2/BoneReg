"""DeepDRR file bridge: pure-Python parts (no DeepDRR, no GPU)."""

import json
import re

import nibabel as nib
import numpy as np
import pytest
import torch

from x1nbv.geometry import Intrinsics, project
from x1nbv.render import deepdrr_bridge as br
from x1nbv.scene.volume import Volume

INTR = Intrinsics(sdd=1020.0, delx=0.194, dely=0.21, x0=0.3, y0=-0.7, height=96, width=128)


def rigid(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    T = np.eye(4)
    T[:3, :3] = q
    T[:3, 3] = rng.normal(scale=300.0, size=3)
    return T


def small_volume() -> Volume:
    rng = np.random.default_rng(1)
    A = np.diag([-0.7, -0.9, 1.3, 1.0])
    A[:3, 3] = [12.25, -3.5, 101.75]
    return Volume(rng.uniform(-1000, 2000, size=(5, 4, 3)).astype(np.float32), A)


def test_view_json_round_trip():
    T = rigid(0)
    d = json.loads(json.dumps(br.view_to_json(INTR, T)))
    intr, T2 = br.view_from_json(d)
    assert np.array_equal(T2, T)  # JSON floats round-trip exactly
    for f in ("sdd", "delx", "dely", "x0", "y0"):
        assert getattr(intr, f) == pytest.approx(getattr(INTR, f), rel=1e-12, abs=1e-12)
    assert (intr.height, intr.width) == (INTR.height, INTR.width)


def test_view_K_is_ours():
    """K in the JSON is Intrinsics.K(): projecting with it equals x1nbv.geometry.project."""
    T = rigid(2)
    d = br.view_to_json(INTR, T)
    K = np.asarray(d["K"])
    assert np.allclose(K, INTR.K().numpy(), rtol=0, atol=0)
    assert K[0, 2] == INTR.x0 / INTR.delx + INTR.width / 2
    pts = T[:3, 3] + 700.0 * T[:3, 2] + np.random.default_rng(3).normal(scale=20.0, size=(10, 3))
    cam = (pts - T[:3, 3]) @ T[:3, :3]  # world -> camera with rt_inv = camera -> world
    h = cam @ K.T
    uv_json = h[:, :2] / h[:, 2:]
    uv, _ = project(torch.from_numpy(pts), torch.from_numpy(T), INTR)
    assert np.allclose(uv_json, uv.numpy(), atol=1e-9)


def test_view_rejects_bad_input():
    with pytest.raises(ValueError):
        br.view_to_json(INTR, np.eye(3))
    d = br.view_to_json(INTR, np.eye(4))
    d["K"][0][1] = 1.0
    with pytest.raises(ValueError):
        br.view_from_json(d)


def test_scene_dict_schema():
    vol = small_volume()
    s = br.scene_dict(vol.affine, [(INTR, rigid(4)), (INTR, rigid(5))], {"step": 0.5}, {"spr": 0.5, "sigma_px": 40}, None, seed=7)
    s = json.loads(json.dumps(s))
    assert s["volume"] == br.VOLUME_FILE
    assert np.array_equal(np.asarray(s["affine"]), vol.affine)
    assert len(s["views"]) == 2
    assert s["deepdrr"] == {**br.DEFAULT_DEEPDRR, "step": 0.5}
    assert s["scatter"] == {"spr": 0.5, "sigma_px": 40.0}
    assert s["noise"] is None and s["seed"] == 7
    with pytest.raises(ValueError):
        br.scene_dict(vol.affine, [], None, None, None)
    with pytest.raises(ValueError):
        br.scene_dict(vol.affine, [(INTR, np.eye(4))], None, {"spr": 0.5}, None)
    with pytest.raises(ValueError):
        br.scene_dict(vol.affine, [(INTR, np.eye(4))], None, None, {"photons": 1e4})


def test_write_scene_and_read_outputs(tmp_path):
    vol = small_volume()
    views = [(INTR, rigid(6))]
    d = tmp_path / "scene"
    d.mkdir()
    (d / "intensity.npy").write_bytes(b"stale")
    out_dir = br.write_scene(d, vol, views, noise={"photon_count": 1e4}, seed=3, check_root=False)
    assert not (out_dir / "intensity.npy").exists()  # stale outputs removed
    img = nib.load(str(out_dir / br.VOLUME_FILE))
    assert np.array_equal(np.asarray(img.dataobj), vol.data)  # data[i, j, k] layout kept
    assert np.allclose(img.affine, vol.affine, atol=1e-4)  # header affine is float32
    scene = json.loads((out_dir / "scene.json").read_text(encoding="utf-8"))
    assert np.array_equal(np.asarray(scene["affine"]), vol.affine)  # authoritative float64 copy
    intr, T = br.view_from_json(scene["views"][0])
    assert np.array_equal(T, views[0][1]) and intr.width == INTR.width
    # what the tool would write
    V, H, W = 1, INTR.height, INTR.width
    np.save(out_dir / "intensity.npy", np.full((V, H, W), 20.0, dtype=np.float32))
    np.save(out_dir / "flat_field.npy", np.asarray(40.0))
    (out_dir / "meta.json").write_text(json.dumps({"n_views": 1}), encoding="utf-8")
    out = br.read_outputs(out_dir)
    assert out["intensity"].shape == (V, H, W) and out["meta"]["n_views"] == 1
    assert "photon_prob" not in out and out["scene"]["seed"] == 3
    assert np.allclose(br.neglog(out["intensity"], out["flat_field"]), np.log(2.0))


def test_scene_dir_must_be_ignored_location(tmp_path):
    with pytest.raises(ValueError):
        br.check_scene_dir(tmp_path / "x")
    assert br.check_scene_dir(br.REPO / "cache" / "a" / "b") == (br.REPO / "cache" / "a" / "b").resolve()
    assert br.check_scene_dir(br.REPO / "scenes") == (br.REPO / "scenes").resolve()


def test_deepdrr_python_override(monkeypatch):
    monkeypatch.setenv("X1_DEEPDRR_PYTHON", "/opt/x/bin/python")
    assert br.deepdrr_python() == "/opt/x/bin/python"
    monkeypatch.delenv("X1_DEEPDRR_PYTHON")
    assert br.deepdrr_python().endswith("envs/deepdrr-env/bin/python")


def test_main_package_never_imports_deepdrr():
    """GPLv3 boundary: DeepDRR is only used by tools/deepdrr_render.py in its own env."""
    pat = re.compile(r"^\s*(import\s+deepdrr|from\s+deepdrr)", re.MULTILINE)
    offenders = [p for p in (br.REPO / "x1nbv").rglob("*.py") if pat.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
    tool = (br.REPO / "tools" / "deepdrr_render.py").read_text(encoding="utf-8")
    assert tool.startswith("# SPDX-License-Identifier: GPL-3.0-or-later\n")
