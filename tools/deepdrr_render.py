# SPDX-License-Identifier: GPL-3.0-or-later
# A separate program that links DeepDRR (GPLv3); it exchanges data with x1nbv only through files.
"""Render a scene with DeepDRR 1.2.2 in our (x1nbv / nanodrr) geometric conventions.

Runs ONLY in deepdrr-env:  python tools/deepdrr_render.py <scene_dir>
The main package talks to it through files written by `x1nbv.render.deepdrr_bridge`.

Input  <scene_dir>/scene.json
    volume   NIfTI file (HU), relative to scene_dir; data[i, j, k]
    affine   4x4 voxel index (i, j, k, 1) -> world RAS mm, voxel centres at integer indices (our Volume
             convention). Authoritative: the NIfTI header stores the affine in float32 only.
    views    [{K: 3x3 pixels, rt_inv: 4x4 camera->world (source at the camera origin, detector plane
             at z = +sdd, pixel [r, c] centred at (u, v) = (c + 0.5, r + 0.5)), sdd, height, width}]
    deepdrr  {spectrum, step (mm, see below), mode, use_thresholding, index_offset_fix (default true),
             egl ("auto" | "off" | "on", default "auto")}
    scatter  null | {spr, sigma_px}
    noise    null | {photon_count}
    seed     int
    bone_mask   (optional) NIfTI uint8 on the volume grid: with deepdrr.materials = "labels+threshold"
             bone material = (HU > 350) OR mask (DeepDRR's thresholds alone make cancellous bone,
             150-350 HU, "soft tissue" material); air / soft tissue as DeepDRR's thresholds elsewhere
    batch    (optional) {output_sizes: [s, ...], scatter_decimate: d (default 1), view_seeds: [int per view]}
             processes the views one at a time (memory) and writes only
             pyramid_<s>.npy (V, s, s) float64 = -log(area mean of intensity / I0) at each size;
             with view_seeds, numpy is re-seeded before each view's noise (a view's image then does not
             depend on the other views in the call); scatter blur on a d-times decimated image
Output (same dir; image index [view, row r = v, column c = u], our layout)
    intensity.npy          (V, H, W) float32  final detector intensity (primary [+ scatter] [+ noise])
    intensity_clean.npy    (V, H, W) float32  primary only, noise free  [keV per incident photon]
    photon_prob.npy        (V, H, W) float32  primary transmitted photon fraction, noise free
    intensity_expected.npy (V, H, W) float32  primary + scatter, noise free (only with scatter or noise)
    photon_prob_expected.npy (V, H, W) float32  same for the photon fraction: N times it is the expected
                                              photon count the noise is drawn around
    flat_field.npy         0-d float64        I0 [keV]: unattenuated intensity, uniform over the detector,
                                              so -log(intensity / I0) is the line-integral-like image
    meta.json              versions, settings, timings, GPU, applied convention transforms, checks

DeepDRR 1.2.2 conventions (file:line under site-packages/deepdrr, killeengeo 0.0.5; verified
numerically by experiments/m4_deepdrr_geometry.py):
- Volume frame. `Volume.from_nifti` uses the NIfTI affine unchanged as anatomical_from_IJK and labels it
  RAS (vol/volume.py:639, 691); world_from_anatomical defaults to identity (vol/renderable.py:47-51).
  No LPS conversion: DeepDRR's world is our RAS world. We build the Volume with the same calls
  (`_convert_hounsfield_to_density`, `_segment_materials`) but with the affine from scene.json.
- HU -> density [g/cm^3] = max(min(0.001029 HU + 1.030, 0.0005886 HU + 1.03), 0) (vol/volume.py:339-351).
  Materials by thresholds: air HU <= -800 < soft tissue <= 350 < bone (load_dicom.py:132-143).
- Voxel centres / sampling. The ray box is IJK in [-0.5, n - 0.5] (projector/projector.py:1626-1637),
  i.e. voxel centres at integer IJK, but the kernel samples the textures at IJK - 1
  (projector/project_kernel.cu:402-404 subtracts 1.0; the density fetch at +0.5 on a CUDA texture,
  line 542, and the nearest-neighbour material fetches with manual trilinear weights, lines 411-455,
  both evaluate the array at index IJK - 1). Without a fix the volume is rendered displaced by +1 voxel
  along each index axis (world shift A[:3, :3] @ (1, 1, 1)); the texture clamp addressing would also
  repeat the edge voxels outside the array. FIX (`index_offset_fix`): pad the array with zero-density
  voxels (HU PAD_HU -> density 0, material air), 1 before and 2 after along every axis, and pass
  anatomical_from_IJK = A @ T(-2, -2, -2). DeepDRR then evaluates data[A^-1 x] at world x (trilinear,
  zero outside the array) over the box [-2.5, n + 0.5] in our index, which contains the whole support
  [-1, n] of that interpolant. nanodrr integrates the same zero-padded trilinear interpolant over the
  same support (grid_sample align_corners=False, rays clipped to index [-1, n]: nanodrr drr/backends.py
  `_clip_rays`, hi = 1 + 1/S in grid units), so edge voxels where the body touches the CT box agree too.
- Camera. CameraProjection(K, extrinsic = camera3d_from_world = inv(rt_inv)); the ray through pixel
  (udx, vdx) uses (u, v) = (udx + 0.5, vdx + 0.5) (project_kernel.cu:220-227), direction
  world_from_index = R^T K^-1 (killeengeo core.py:2140, 2274-2277; projector.py:803), from the camera
  centre (core.py:2313-2332; projector.py:812-816). This is our convention: no flip, no offset.
  killeengeo stores K and world_from_index in float32 (checked in meta.json["checks"]).
- Image layout. The kernel writes img_dx = udx * H + vdx (project_kernel.cu:208); the projector
  reshapes to sensor_size = (W, H) and swaps axes (projector.py:786-792; core.py:2102-2104) -> (H, W)
  with row = v, column = u. Our layout: no transpose.
- `step` is in world mm, not voxels as the docstring says (projector.py:440): the ray is a unit vector
  in world (project_kernel.cu:229-234), alpha is the world distance (285-322), alpha += step (552),
  and the area density is sum(density * step) / 10 [g/cm^2] (565-584). The march starts near the
  source (alpha ~ |K^-1 (u, v, 1)| ~ 1 mm, lines 242, 321) and ends where the ray leaves the volume or
  at max_ray_length = 4 * source_to_detector_distance (projector.py:650, kernel 285). First and last
  samples get weight 1/2 (kernel 537). `mode` is stored but unused (projector.py:513); interpolation
  is always trilinear (the density through CUDA hardware filtering, 8-bit fractional weights).
- Outputs. Per pixel, photon_prob = sum_E pdf(E) exp(-sum_m (mu/rho)_m(E) A_m) (transmitted photon
  fraction) and intensity = sum_E E pdf(E) exp(...) [keV per incident photon] (project_kernel.cu:637-646).
  No inverse-square or obliquity factor (only with collected_energy) and no attenuation outside the
  volume (ATTENUATE_OUTSIDE_VOLUME = 0 by default): I0 = sum_E E pdf(E), uniform; computed here exactly as
  the kernel does (float32). Spectra: energies in eV in spectral_data.py, converted to keV
  (projector.py:1661); the pdf is normalised (projector.py:1668).
- Noise. analytic_generators.add_noise (projector/analytic_generators.py:10-17):
  I + conv3x3((Poisson(p N) - p N) * I / (p N)) (+ electronic noise with factor 0), clipped at 0, with
  the correlated-noise kernel of Wang et al. 2014 (sum 1.42, sum of squares 0.9944). N = photon_count
  = expected photons per pixel without attenuation (projector.py:446); p = photon_prob.
- Scatter. `Projector` raises DeprecationError("Scatter is deprecated.") for scatter_num > 0
  (projector.py:530-531). Ours: S = spr * G_sigma * primary with G a normalised Gaussian (std sigma_px
  pixels of the rendered detector, reflect padding), applied to intensity and photon_prob alike before
  the noise (so the noise sees N p (primary + scatter) expected photons).
- EGL. `Projector.initialize` always opens an EGL context (projector.py:1410-1416); it is used only by
  the OpenGL mesh renderer (projector.py:715-716 and 1038-1323). Scenes here have no meshes; with
  egl="auto" a failing EGL init falls back to a no-op platform. Mesh buffers scale with
  mesh_layers * H * W * max_mesh_hits (projector.py:1696-1705): we pass the minimum (1, 4).
- Toolchain. Kernels are compiled at runtime by nvcc (projector.py:319, 391); nvcc 12.8 lives in this
  env (conda-forge cuda-nvcc-impl). CuPy also needs libnvrtc.so.12, which the pip wheel installs off
  the loader path: we preload it.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import sys
import time
import types
from importlib.metadata import version
from pathlib import Path


def setup_cuda_toolchain() -> dict:
    """Point CuPy at this env's nvcc and make libnvrtc.so.12 loadable. Call before importing cupy."""
    os.environ.setdefault("CUDA_PATH", sys.prefix)
    os.environ.setdefault("NVCC", os.path.join(os.environ["CUDA_PATH"], "bin", "nvcc"))
    info = {"CUDA_PATH": os.environ["CUDA_PATH"], "NVCC": os.environ["NVCC"], "nvrtc": "libnvrtc.so.12"}
    try:
        ctypes.CDLL("libnvrtc.so.12", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        import nvidia.cuda_nvrtc as pkg

        libs = [p for d in pkg.__path__ for p in glob.glob(os.path.join(d, "lib", "libnvrtc.so.12"))]
        if not libs:
            raise
        ctypes.CDLL(libs[0], mode=ctypes.RTLD_GLOBAL)
        info["nvrtc"] = libs[0]
    return info


TOOLCHAIN = setup_cuda_toolchain()

import cupy as cp  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import scipy.ndimage  # noqa: E402
from deepdrr import geo  # noqa: E402
from deepdrr.projector import Projector, analytic_generators  # noqa: E402
from deepdrr.projector import projector as projector_module  # noqa: E402
from deepdrr.projector.projector import _get_spectrum  # noqa: E402
from deepdrr.vol import Volume  # noqa: E402

PAD_HU = -1024.0  # density max(min(...), 0) = 0 g/cm^3, material air
INDEX_OFFSET = 1.0  # DeepDRR samples the arrays at IJK - 1 (see module docstring)
PAD_BEFORE, PAD_AFTER = 1, 2  # zero-density voxels per axis; DeepDRR's box then covers our index [-2.5, n + 0.5]
MESH_LAYERS = 1
MAX_MESH_HITS = 4
DEFAULT_DEEPDRR = {
    "spectrum": "90KV_AL40",
    "step": 0.1,
    "mode": "linear",
    "use_thresholding": True,
    "index_offset_fix": True,
    "egl": "auto",
}


def load_scene(scene_dir: Path) -> dict:
    scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    scene["deepdrr"] = {**DEFAULT_DEEPDRR, **(scene.get("deepdrr") or {})}
    return scene


def load_hu(scene_dir: Path, scene: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """HU array [i, j, k] and the authoritative float64 affine; also the NIfTI-vs-JSON affine gap (mm)."""
    img = nib.load(str(scene_dir / scene["volume"]))
    hu = np.asarray(img.dataobj, dtype=np.float32)
    A = np.asarray(scene["affine"], dtype=np.float64)
    gap = float(np.abs(np.asarray(img.affine, dtype=np.float64) - A).max())
    if gap > 1e-2:
        raise ValueError(f"NIfTI affine differs from scene.json affine by {gap} mm")
    return hu, A, gap


def deepdrr_volume(hu: np.ndarray, affine: np.ndarray, use_thresholding: bool, index_offset_fix: bool,
                   bone_mask: np.ndarray | None = None) -> tuple[Volume, dict]:
    """DeepDRR Volume whose rendering puts data[i, j, k] at world affine @ (i, j, k, 1).

    With `bone_mask` (same grid), bone material = DeepDRR's threshold bone OR the mask."""
    if not use_thresholding:
        raise NotImplementedError("use_thresholding=False runs DeepDRR's V-Net (downloads weights); not supported")
    info: dict = {"index_offset_fix": bool(index_offset_fix), "materials": "threshold" if bone_mask is None else "labels+threshold"}
    if index_offset_fix:
        hu = np.pad(hu, [(PAD_BEFORE, PAD_AFTER)] * 3, mode="constant", constant_values=PAD_HU)
        if bone_mask is not None:
            bone_mask = np.pad(bone_mask, [(PAD_BEFORE, PAD_AFTER)] * 3, mode="constant", constant_values=0)
        shift = np.eye(4)
        shift[:3, 3] = -(PAD_BEFORE + INDEX_OFFSET)  # leading pad + DeepDRR's sampling offset
        affine = affine @ shift
        info.update(
            pad_voxels_before_after=[PAD_BEFORE, PAD_AFTER],
            pad_hu=PAD_HU,
            anatomical_from_IJK="A @ T(-2, -2, -2) on the padded array",
            deepdrr_box_in_our_index=[-PAD_BEFORE - INDEX_OFFSET - 0.5, "n + 0.5"],
        )
    density = Volume._convert_hounsfield_to_density(hu)
    materials = Volume._segment_materials(hu, use_thresholding=True)
    if bone_mask is not None:
        m = bone_mask > 0
        info["bone_voxels_threshold"] = int(materials["bone"].sum())
        materials["bone"] = materials["bone"] | m
        materials["soft tissue"] = materials["soft tissue"] & ~m
        materials["air"] = materials["air"] & ~m
        info["bone_voxels_with_labels"] = int(materials["bone"].sum())
    vol = Volume(
        density,
        materials,
        anatomical_from_IJK=geo.FrameTransform(affine),
        world_from_anatomical=None,
        anatomical_coordinate_system="RAS",
    )
    info["shape_rendered"] = [int(s) for s in vol.shape]
    return vol, info


def camera_projection(view: dict) -> geo.CameraProjection:
    K = np.asarray(view["K"], dtype=np.float64)
    rt_inv = np.asarray(view["rt_inv"], dtype=np.float64)
    intr = geo.CameraIntrinsicTransform(K, sensor_height=int(view["height"]), sensor_width=int(view["width"]))
    return geo.CameraProjection(intr, geo.FrameTransform(np.linalg.inv(rt_inv)))


def projection_check(proj: geo.CameraProjection, view: dict) -> dict:
    """Worst ray-direction angle (rad) at the detector corners/centre and source offset (mm) vs our camera."""
    K = np.asarray(view["K"], dtype=np.float64)
    rt_inv = np.asarray(view["rt_inv"], dtype=np.float64)
    H, W = int(view["height"]), int(view["width"])
    uv1 = np.array([[0.5, 0.5, 1], [W - 0.5, 0.5, 1], [0.5, H - 0.5, 1], [W - 0.5, H - 0.5, 1], [W / 2, H / 2, 1]]).T
    ours = rt_inv[:3, :3] @ np.linalg.inv(K) @ uv1
    theirs = np.asarray(proj.world_from_index[:-1, :], dtype=np.float64) @ uv1
    cosang = (ours * theirs).sum(0) / np.linalg.norm(ours, axis=0) / np.linalg.norm(theirs, axis=0)
    src = np.asarray(proj.center_in_world, dtype=np.float64)
    return {
        "max_ray_angle_rad": float(np.arccos(np.clip(cosang, -1.0, 1.0)).max()),
        "source_offset_mm": float(np.linalg.norm(src - rt_inv[:3, 3])),
        "sensor_size_wh": [int(s) for s in proj.intrinsic.sensor_size],
    }


def flat_field(spectrum: str) -> float:
    """I0 exactly as the kernel accumulates it for an unattenuated ray (float32, bin order)."""
    arr = _get_spectrum(spectrum)
    energies = np.ascontiguousarray(arr[:, 0].copy() / 1000, dtype=np.float32)
    pdf = np.ascontiguousarray(arr[:, 1] / np.sum(arr[:, 1]), dtype=np.float32)
    acc = np.float32(0.0)
    for e, p in zip(energies, pdf):
        acc = np.float32(acc + np.float32(e * p))
    return float(acc)


class _NoEGLPlatform:
    """Stand-in for pyrender's EGLPlatform when no meshes are rendered (no GL calls are made then)."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def init_context(self) -> None:
        pass

    def make_current(self) -> None:
        pass

    def delete_context(self) -> None:
        pass


def disable_egl() -> None:
    projector_module.egl = types.SimpleNamespace(get_device_by_index=lambda i: None, EGLPlatform=_NoEGLPlatform)


def open_projector(volume: Volume, views: list[dict], settings: dict) -> tuple[Projector, str]:
    v0 = views[0]
    intr0 = geo.CameraIntrinsicTransform(
        np.asarray(v0["K"], dtype=np.float64), sensor_height=int(v0["height"]), sensor_width=int(v0["width"])
    )

    def make() -> Projector:
        return Projector(
            volume,
            camera_intrinsics=intr0,
            step=float(settings["step"]),
            mode=settings["mode"],
            spectrum=settings["spectrum"],
            add_noise=False,
            neglog=False,
            source_to_detector_distance=max(float(v["sdd"]) for v in views),
            max_mesh_hits=MAX_MESH_HITS,
            mesh_layers=MESH_LAYERS,
        )

    mode = settings["egl"]
    if mode == "off":
        disable_egl()
        p = make()
        p.initialize()
        return p, "disabled (no-op platform)"
    p = make()
    try:
        p.initialize()
        return p, "pyrender EGL"
    except Exception as e:  # noqa: BLE001
        if mode != "auto":
            raise
        disable_egl()
        p = make()
        p.initialize()
        return p, f"disabled after EGL failure: {type(e).__name__}: {e}"


def attenuation_table(projector: Projector) -> dict:
    """The spectrum and mass attenuation table exactly as uploaded for the kernel (projector.py:1659-1686)."""
    n_bins = int(projector.spectrum_arr.shape[0])
    table = cp.asnumpy(projector.absorption_coef_table_gpu).reshape(n_bins, len(projector.all_materials))
    return {
        "energies_keV": cp.asnumpy(projector.energies_gpu).astype(float).tolist(),
        "pdf": cp.asnumpy(projector.pdf_gpu).astype(float).tolist(),
        "mu_over_rho_cm2_per_g": {m: table[:, i].astype(float).tolist() for i, m in enumerate(projector.all_materials)},
    }


def add_scatter(img: np.ndarray, spr: float, sigma_px: float) -> np.ndarray:
    """img + spr * G_sigma * img per view; G normalised (sum 1), reflect padding, truncated at 4 sigma."""
    out = np.empty_like(img, dtype=np.float64)
    for i in range(img.shape[0]):
        x = img[i].astype(np.float64)
        out[i] = x + spr * scipy.ndimage.gaussian_filter(x, sigma_px, mode="reflect", truncate=4.0)
    return out


def blur(x: np.ndarray, sigma_px: float, decimate: int = 1) -> np.ndarray:
    """Gaussian blur (reflect, 4 sigma); with decimate d > 1 on a d x d block-averaged image, then
    linear upsampling (the scatter field is smooth on the scale of sigma, hundreds of pixels)."""
    if decimate <= 1:
        return scipy.ndimage.gaussian_filter(x, sigma_px, mode="reflect", truncate=4.0)
    H, W = x.shape
    if H % decimate or W % decimate:
        raise ValueError(f"image {x.shape} not divisible by {decimate}")
    xs = x.reshape(H // decimate, decimate, W // decimate, decimate).mean((1, 3))
    bs = scipy.ndimage.gaussian_filter(xs, sigma_px / decimate, mode="reflect", truncate=4.0)
    return scipy.ndimage.zoom(bs, decimate, order=1, grid_mode=True, mode="nearest")


def area_weights(n_in: int, n_out: int) -> np.ndarray:
    """(n_out, n_in) exact area-averaging weights (as x1nbv.render.measure_sim.area_weights)."""
    s = n_in / n_out
    edges = np.arange(n_out + 1) * s
    j = np.arange(n_in)[None]
    return np.clip(np.minimum(edges[1:, None], j + 1) - np.maximum(edges[:-1, None], j), 0, None) / s


def gpu_used_bytes() -> int:
    free, total = cp.cuda.runtime.memGetInfo()
    return int(total - free)


def main(scene_dir: Path) -> None:
    t_start = time.perf_counter()
    scene = load_scene(scene_dir)
    settings = scene["deepdrr"]
    views = scene["views"]
    seed = int(scene.get("seed", 0))
    np.random.seed(seed)
    cp.random.seed(seed)

    t0 = time.perf_counter()
    hu, A, affine_gap = load_hu(scene_dir, scene)
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    mask = None
    if scene.get("bone_mask"):
        mask = np.asarray(nib.load(str(scene_dir / scene["bone_mask"])).dataobj, dtype=np.uint8)
        if mask.shape != hu.shape:
            raise ValueError(f"bone_mask {mask.shape} vs volume {hu.shape}")
    volume, vol_info = deepdrr_volume(hu, A, settings["use_thresholding"], settings["index_offset_fix"], mask)
    del hu, mask
    t_volume = time.perf_counter() - t0

    mem0 = gpu_used_bytes()
    t0 = time.perf_counter()
    projector, egl_used = open_projector(volume, views, settings)
    cp.cuda.Device().synchronize()
    t_init = time.perf_counter() - t0
    mem_init = gpu_used_bytes()

    projs = list(projector._prepare_project(tuple(camera_projection(v) for v in views)))  # sets max_ray_length
    if scene.get("batch"):
        run_batch(scene_dir, scene, views, projs, projector, settings, vol_info, t_start, egl_used, mem0, mem_init)
        return
    intens, probs, per_view = [], [], []
    mem_peak = mem_init
    for v, proj in zip(views, projs):
        check = projection_check(proj, v)
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        inten, prob = projector._render_single(proj)  # project() would drop photon_prob
        dt = time.perf_counter() - t0
        mem_peak = max(mem_peak, gpu_used_bytes())
        if inten.shape != (int(v["height"]), int(v["width"])):
            raise RuntimeError(f"unexpected DeepDRR image shape {inten.shape}")
        intens.append(inten.astype(np.float32))
        probs.append(prob.astype(np.float32))
        per_view.append({"render_s": dt, **check})
    max_ray_length = float(projector.max_ray_length)
    attenuation = attenuation_table(projector)
    projector.free()

    I_clean = np.stack(intens)
    p_clean = np.stack(probs)
    I0 = flat_field(settings["spectrum"])
    I_exp, p_exp = I_clean.astype(np.float64), p_clean.astype(np.float64)
    scatter, noise = scene.get("scatter"), scene.get("noise")
    t0 = time.perf_counter()
    if scatter:
        I_exp = add_scatter(I_clean, float(scatter["spr"]), float(scatter["sigma_px"]))
        p_exp = add_scatter(p_clean, float(scatter["spr"]), float(scatter["sigma_px"]))
    I_final = I_exp
    if noise:
        I_final = analytic_generators.add_noise(I_exp, p_exp, float(noise["photon_count"]))
    t_post = time.perf_counter() - t0

    np.save(scene_dir / "intensity.npy", I_final.astype(np.float32))
    np.save(scene_dir / "intensity_clean.npy", I_clean)
    np.save(scene_dir / "photon_prob.npy", p_clean)
    if scatter or noise:
        np.save(scene_dir / "intensity_expected.npy", I_exp.astype(np.float32))
        np.save(scene_dir / "photon_prob_expected.npy", p_exp.astype(np.float32))
    np.save(scene_dir / "flat_field.npy", np.asarray(I0, dtype=np.float64))

    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    meta = {
        "versions": {
            "deepdrr": version("deepdrr"),
            "killeengeo": version("killeengeo"),
            "cupy": version("cupy-cuda12x"),
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        },
        "toolchain": TOOLCHAIN,
        "gpu": props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"]),
        "settings": settings,
        "scatter": scatter,
        "noise": noise,
        "seed": seed,
        "n_views": len(views),
        "egl": egl_used,
        "max_ray_length_mm": max_ray_length,
        "flat_field_I0_keV": I0,
        "attenuation": attenuation,
        "noise_model": {
            "function": "deepdrr.projector.analytic_generators.add_noise",
            "kernel_shot_noise": np.asarray(analytic_generators.kernel_shot_noise).tolist(),
            "factor_electronic_noise": float(analytic_generators.factor_electronic_noise),
        },
        "layout": "image[v, r, c]: row r = pixel v, column c = pixel u, pixel [r, c] centred at (c + 0.5, r + 0.5); "
        "DeepDRR's own layout, no flip or transpose applied",
        "convention_transforms": {
            **vol_info,
            "camera": "extrinsic = inv(rt_inv), K as given (pixels); no other transform",
            "affine_nifti_vs_json_max_abs_mm": affine_gap,
        },
        "checks": {"per_view": per_view},
        "timing_s": {
            "read_nifti": t_read,
            "build_volume_density_materials": t_volume,
            "projector_initialize": t_init,
            "render_per_view": [p["render_s"] for p in per_view],
            "scatter_noise": t_post,
            "total": time.perf_counter() - t_start,
        },
        "gpu_memory_bytes": {
            "before_initialize": mem0,
            "after_initialize": mem_init,
            "peak_during_render": mem_peak,
            "note": "device-wide used memory (cudaMemGetInfo), includes other processes",
        },
    }
    (scene_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")


def run_batch(scene_dir: Path, scene: dict, views: list, projs: list, projector, settings: dict, vol_info: dict,
              t_start: float, egl_used, mem0: int, mem_init: int) -> None:
    """One view at a time: render, scatter, noise (per-view seed), area-downsample, -log."""
    batch = scene["batch"]
    sizes = [int(x) for x in batch["output_sizes"]]
    dec = int(batch.get("scatter_decimate", 1))
    seeds = batch.get("view_seeds")
    scatter, noise = scene.get("scatter"), scene.get("noise")
    I0 = flat_field(settings["spectrum"])
    H, W = int(views[0]["height"]), int(views[0]["width"])
    Wr = {s: area_weights(H, s) for s in sizes}
    Wc = {s: area_weights(W, s) for s in sizes}
    out = {s: np.empty((len(views), s, s)) for s in sizes}
    t_render, t_post = [], []
    for i, proj in enumerate(projs):
        t0 = time.perf_counter()
        inten, prob = projector._render_single(proj)
        t_render.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        I, pr = inten.astype(np.float64), prob.astype(np.float64)
        if scatter:
            spr, sig = float(scatter["spr"]), float(scatter["sigma_px"])
            I, pr = I + spr * blur(I, sig, dec), pr + spr * blur(pr, sig, dec)
        if noise:
            if seeds is not None:
                np.random.seed(int(seeds[i]))
            I = analytic_generators.add_noise(I[None], pr[None], float(noise["photon_count"]))[0]
        for s in sizes:
            out[s][i] = -np.log(np.maximum((Wr[s] @ I @ Wc[s].T) / I0, 1e-6))
        t_post.append(time.perf_counter() - t0)
    projector.free()
    for s in sizes:
        np.save(scene_dir / f"pyramid_{s}.npy", out[s])
    meta = {"versions": {"deepdrr": version("deepdrr"), "numpy": np.__version__}, "toolchain": TOOLCHAIN,
            "settings": settings, "scatter": scatter, "noise": noise, "batch": batch, "n_views": len(views), "egl": egl_used,
            "flat_field_I0_keV": I0, "convention_transforms": vol_info,
            "timing_s": {"render_per_view_median": float(np.median(t_render)), "post_per_view_median": float(np.median(t_post)),
                         "total": time.perf_counter() - t_start},
            "gpu_memory_bytes": {"before_initialize": mem0, "after_initialize": mem_init}}
    (scene_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python tools/deepdrr_render.py <scene_dir>")
    main(Path(sys.argv[1]).resolve())
