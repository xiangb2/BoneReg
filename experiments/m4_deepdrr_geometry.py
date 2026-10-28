"""M4: DeepDRR (through the file bridge) against our renderer (nanodrr) and the analytic projection.

DeepDRR renders the "measured" images of the registration experiments, so any geometric offset between
it and nanodrr would show up as registration error. Checks:

(a) Phantom: a synthetic HU volume with a non-trivial affine (spacing 0.7 x 0.9 x 1.3 mm, x and y axes
    negated as in an LPS-ordered NIfTI, 5 deg oblique, non-zero origin) holding air (-1000 HU) and
    binary spheres of radius 3 mm: "dense" (2000 HU, DeepDRR's bone) and "light" (-810 HU, still
    DeepDRR's air material, so DeepDRR's density and nanodrr's mu are the same affine function of HU and
    both renderers see exactly the same shape; dense spheres add DeepDRR's material mixing at bone/air
    voxel boundaries). Rendered at 1436 px from 4 views: C-arm (0, 0), (30, 0), (-20, 25), and (15, -10)
    with the isocenter 40 mm off the volume centre. Per sphere and view: background-subtracted
    intensity-weighted centroid in a disk around the analytic projection of the sphere's voxel
    centroid (DeepDRR's empty-box render is subtracted first; then a plane fitted on an annulus).
    DeepDRR is run with the tool's index-offset fix and without it ("raw"; predicted offset = the
    projection of a +1 voxel shift along every index axis).
    Photometric check on rays that meet only air-material voxels: DeepDRR's photon_prob against the
    polychromatic Beer-Lambert law built from nanodrr's line integral (density = 0.001 + 53.59375 mu on
    HU in [-1000, 0]), the in-box path length and the spectrum / attenuation table reported by the tool.
    This also checks that DeepDRR's `step` is in mm.
(b) PENGWIN case 2 at 512 px, same views: NCC between -log(I/I0) and nanodrr's line integral, and the
    residual shift (NCC-maximizing sub-pixel shift fit; upsampled cross-correlation), for the realistic
    DeepDRR render (thresholded materials, polychromatic), the raw render (no index fix), and a
    single-material version of the same CT (HU mapped affinely into DeepDRR's air class, where both
    renderers integrate the same field up to an affine map, so only geometry can differ). The empty CT
    box's -log(I/I0) is subtracted from the fixed renders (DeepDRR attenuates -1000 HU air, nanodrr not).
(c) Timing at 1436 px (DeepDRR step 0.1 and 0.5 mm), GPU memory, volume upload; nanodrr for reference.
(d) Noise + scatter chain (photon_count 1e4, spr 0.5, sigma 40 px) on the CT at 1436 px, AP view.
Scene folders (images) go to cache/m4_deepdrr_geometry (gitignored); only numbers go to results/.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage, optimize
from skimage.registration import phase_cross_correlation

from x1nbv.geometry import Intrinsics, project
from x1nbv.io import pengwin
from x1nbv.render import deepdrr_bridge as br
from x1nbv.render.multibody import render_volume
from x1nbv.runlog import finish_run, start_run
from x1nbv.scene.carm import carm_rt_inv
from x1nbv.scene.cases import hu_volume_to_mu
from x1nbv.scene.volume import Volume

FULL = Intrinsics(sdd=1020.0, delx=0.194, dely=0.194, x0=0.0, y0=0.0, height=1436, width=1436)
SID = 769.0
VIEWS = [  # name, orbital deg, angular deg, isocenter offset from the volume centre (mm)
    ("ap", 0.0, 0.0, (0.0, 0.0, 0.0)),
    ("lao30", 30.0, 0.0, (0.0, 0.0, 0.0)),
    ("rao20_cran25", -20.0, 25.0, (0.0, 0.0, 0.0)),
    ("iso_shift40", 15.0, -10.0, (24.0, 0.0, 32.0)),
]
SPHERES = [  # kind, HU, offset of the centre from the volume centre (mm)
    ("dense", 2000.0, (18.0, -12.0, 22.0)),
    ("dense", 2000.0, (-25.0, 8.0, -14.0)),
    ("dense", 2000.0, (6.0, 27.0, -30.0)),
    ("dense", 2000.0, (-12.0, -28.0, 9.0)),
    ("light", -810.0, (30.0, 20.0, 5.0)),
    ("light", -810.0, (-30.0, -5.0, 28.0)),
    ("light", -810.0, (2.0, -6.0, -2.0)),
]
RADIUS_MM = 3.0
WINDOW_MARGIN_PX = 6.0
RING_PX = (2.0, 10.0)  # annulus for the background plane: R + 2 .. R + 10
AIR_DENSITY_SLOPE = 0.001029 / (0.0192 / 1000.0)  # d density / d mu on HU <= 0 (DeepDRR vs nanodrr), g/cm^3 per 1/mm
AIR_DENSITY_AT_MINUS_1000 = 0.001029 * -1000.0 + 1.030
SCENES = br.REPO / "cache" / "m4_deepdrr_geometry"


# ---------------------------------------------------------------- geometry helpers


def axis_rotation(deg: float, axis: tuple[float, float, float]) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def view_poses(center: np.ndarray) -> list[np.ndarray]:
    return [carm_rt_inv(o, a, center + np.asarray(off), SID) for _, o, a, off in VIEWS]


def project_np(pts: np.ndarray, rt_inv: np.ndarray, intr: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    uv, z = project(torch.from_numpy(np.asarray(pts, dtype=np.float64)), torch.from_numpy(rt_inv), intr)
    return uv.numpy(), z.numpy()


def phantom() -> tuple[Volume, list[dict]]:
    """HU phantom (air + binary spheres) and per-sphere info (centre, voxel centroid, HU, kind)."""
    spacing = np.array([0.7, 0.9, 1.3])
    shape = (143, 111, 77)
    D = axis_rotation(5.0, (1.0, 2.0, 0.5)) @ np.diag([-1.0, -1.0, 1.0])
    A = np.eye(4)
    A[:3, :3] = D * spacing[None, :]
    A[:3, 3] = [83.1, 47.3, -352.6]
    hu = np.full(shape, -1000.0, dtype=np.float32)
    vol = Volume(hu, A)
    c = vol.center()
    idx = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    world = idx @ A[:3, :3].T + A[:3, 3]
    spheres = []
    for kind, h, off in SPHERES:
        p = c + np.asarray(off)
        inside = np.linalg.norm(world - p, axis=1) <= RADIUS_MM
        hu.reshape(-1)[inside] = h
        spheres.append({"kind": kind, "hu": h, "centre": p, "voxel_centroid": world[inside].mean(0), "n_voxels": int(inside.sum())})
    return vol, spheres


def ray_box_length(
    vol: Volume, rt_inv: np.ndarray, intr: Intrinsics, lo_index: float = -0.5, hi_offset: float = -0.5
) -> np.ndarray:
    """(H, W) length (mm) of each pixel ray (source to detector) inside the index box [lo_index, n + hi_offset]
    ((-0.5, -0.5): the voxel-edge box; (-2.5, +0.5): DeepDRR's box after the tool's padding)."""
    H, W = intr.height, intr.width
    v, u = np.mgrid[0:H, 0:W] + 0.5
    uv1 = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
    d = uv1 @ (rt_inv[:3, :3] @ np.linalg.inv(intr.K().numpy())).T * intr.sdd  # source -> detector pixel
    inv = np.linalg.inv(vol.affine)
    s_i = inv[:3, :3] @ rt_inv[:3, 3] + inv[:3, 3]
    d_i = d @ inv[:3, :3].T
    lo, hi = lo_index, np.asarray(vol.shape, dtype=np.float64) + hi_offset
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (lo - s_i) / d_i
        t1 = (hi - s_i) / d_i
    tmin = np.clip(np.nanmax(np.minimum(t0, t1), axis=1), 0.0, 1.0)
    tmax = np.clip(np.nanmin(np.maximum(t0, t1), axis=1), 0.0, 1.0)
    return (np.maximum(tmax - tmin, 0.0) * np.linalg.norm(d, axis=1)).reshape(H, W)


# ---------------------------------------------------------------- measurements


def centroid(img: np.ndarray, uv0: np.ndarray, R: float) -> dict:
    """Intensity-weighted centroid (u, v) in a disk of radius R around uv0, after a plane background fit
    on the annulus R + RING_PX. Pixel [r, c] is centred at (c + 0.5, r + 0.5)."""
    H, W = img.shape
    m = int(math.ceil(R + RING_PX[1])) + 2
    c0, r0 = int(uv0[0]), int(uv0[1])
    if r0 - m < 0 or c0 - m < 0 or r0 + m + 1 > H or c0 + m + 1 > W:
        raise ValueError(f"window around {uv0} leaves the image")
    sub = img[r0 - m : r0 + m + 1, c0 - m : c0 + m + 1].astype(np.float64)
    vv, uu = np.mgrid[r0 - m : r0 + m + 1, c0 - m : c0 + m + 1] + 0.5
    du, dv = uu - uv0[0], vv - uv0[1]
    r = np.hypot(du, dv)
    ann = (r >= R + RING_PX[0]) & (r <= R + RING_PX[1])
    disk = r <= R
    X = np.stack([np.ones_like(du), du, dv], -1)
    coef, *_ = np.linalg.lstsq(X[ann], sub[ann], rcond=None)
    resid = sub - X @ coef
    w = resid[disk]
    return {
        "uv": np.array([(w * uu[disk]).sum() / w.sum(), (w * vv[disk]).sum() / w.sum()]),
        "mass": float(w.sum()),
        "annulus_rms_over_peak": float(np.sqrt(np.mean(resid[ann] ** 2)) / max(w.max(), 1e-30)),
    }


def offset_stats(vecs: list[np.ndarray]) -> dict:
    a = np.asarray(vecs, dtype=np.float64).reshape(-1, 2)
    n = np.linalg.norm(a, axis=1)
    return {
        "max_norm": float(n.max()),
        "median_norm": float(np.median(n)),
        "mean_du": float(a[:, 0].mean()),
        "mean_dv": float(a[:, 1].mean()),
        "max_abs_component": float(np.abs(a).max()),
        "n": int(len(a)),
    }


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel() - a.mean()
    b = b.astype(np.float64).ravel() - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def fit_shift(ref: np.ndarray, mov: np.ndarray, border: int = 16) -> np.ndarray:
    """(du, dv) maximizing NCC(mov, ref(u - d)): positive = mov's content sits at larger u, v than ref's."""
    coeffs = ndimage.spline_filter(ref.astype(np.float64), order=3, mode="nearest")
    crop = (slice(border, -border), slice(border, -border))
    m = mov[crop]

    def loss(d: np.ndarray) -> float:
        sh = ndimage.shift(coeffs, (d[1], d[0]), order=3, mode="nearest", prefilter=False)
        return 1.0 - ncc(sh[crop], m)

    res = optimize.minimize(loss, x0=np.zeros(2), method="Powell", options={"xtol": 1e-4, "ftol": 1e-12})
    return np.asarray(res.x)


def pc_shift(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    """(du, dv) by upsampled phase correlation of Hann-windowed images; same sign as `fit_shift`."""
    win = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    a = (ref - ref.mean()) * win
    b = (mov - mov.mean()) * win
    # plain (not phase-normalised) cross-correlation: the phase-only version is biased on smooth images
    s, _, _ = phase_cross_correlation(a, b, upsample_factor=200, normalization=None)  # registers mov onto ref, (row, col)
    return -np.array([s[1], s[0]])


# ---------------------------------------------------------------- renderers


def deepdrr_run(name: str, vol_hu: Volume, intr: Intrinsics, rts: list[np.ndarray], deepdrr: dict, **kw) -> dict:
    d = br.write_scene(SCENES / name, vol_hu, [(intr, T) for T in rts], deepdrr=deepdrr, **kw)
    t = time.perf_counter()
    meta = br.run_deepdrr(d, timeout_s=1200)
    out = br.read_outputs(d)
    out["wall_s"] = time.perf_counter() - t
    out["meta"] = meta
    return out


def nanodrr_run(mu: Volume, intr: Intrinsics, rts: list[np.ndarray], step_mm: float) -> np.ndarray:
    subj = mu.to_subject("cuda")
    imgs = []
    for T in rts:
        img = render_volume(mu, intr, torch.from_numpy(T)[None], step_mm=step_mm, subject=subj)
        imgs.append(img[0, 0].double().cpu().numpy())
    del subj
    torch.cuda.empty_cache()
    return np.stack(imgs)


def poly_transmission(A: np.ndarray, pdf: np.ndarray, mu_rho: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """sum_E pdf(E) exp(-mu_rho(E) A) for area densities A (g/cm^2), any shape; chunked over pixels."""
    a = A.reshape(-1)
    out = np.empty_like(a, dtype=np.float64)
    for i in range(0, a.size, chunk):
        out[i : i + chunk] = (pdf[None, :] * np.exp(-a[i : i + chunk, None] * mu_rho[None, :])).sum(1)
    return out.reshape(A.shape)


def dd_neglog(out: dict, key: str = "intensity_clean") -> np.ndarray:
    return br.neglog(out[key], out["flat_field"])


# ---------------------------------------------------------------- (a) phantom


def check_phantom(seed: int) -> dict:
    vol_hu, spheres = phantom()
    mu = Volume(hu_volume_to_mu(torch.from_numpy(vol_hu.data)), vol_hu.affine)
    empty = Volume(np.full(vol_hu.shape, -1000.0, dtype=np.float32), vol_hu.affine)
    rts = view_poses(vol_hu.center())
    intr = FULL
    cents = np.array([s["voxel_centroid"] for s in spheres])
    shift_world = cents + vol_hu.affine[:3, :3] @ np.ones(3)  # where raw DeepDRR should put them

    dd = deepdrr_run("phantom", vol_hu, intr, rts, {"step": 0.1}, seed=seed)
    dd0 = deepdrr_run("phantom_empty", empty, intr, rts, {"step": 0.1}, seed=seed)
    raw = deepdrr_run("phantom_raw", vol_hu, intr, rts, {"step": 0.1, "index_offset_fix": False}, seed=seed)
    raw0 = deepdrr_run("phantom_empty_raw", empty, intr, rts, {"step": 0.1, "index_offset_fix": False}, seed=seed)
    nano = nanodrr_run(mu, intr, rts, step_mm=0.1)
    img_dd = dd_neglog(dd) - dd_neglog(dd0)
    img_raw = dd_neglog(raw) - dd_neglog(raw0)

    rows, groups = [], {}
    photometric = []
    I0 = float(dd["flat_field"])
    att = dd["meta"]["attenuation"]
    E_pdf = np.asarray(att["pdf"])
    mu_rho_air = np.asarray(att["mu_over_rho_cm2_per_g"]["air"])
    for v, (vname, orb, ang, off) in enumerate(VIEWS):
        uv_an, z = project_np(cents, rts[v], intr)
        uv_raw_pred, _ = project_np(shift_world, rts[v], intr)
        Rw = RADIUS_MM * intr.fx / z + WINDOW_MARGIN_PX
        sep = np.linalg.norm(uv_an[:, None] - uv_an[None], axis=-1) + np.eye(len(cents)) * 1e9
        need = Rw[:, None] + Rw[None] + 2 * RING_PX[1] + 2
        if (sep < need).any():
            raise RuntimeError(f"view {vname}: sphere windows overlap")
        for k, s in enumerate(spheres):
            c_dd = centroid(img_dd[v], uv_an[k], Rw[k])
            c_nn = centroid(nano[v], uv_an[k], Rw[k])
            c_raw = centroid(img_raw[v], uv_raw_pred[k], Rw[k] + 4)
            row = {
                "view": vname,
                "sphere": k,
                "kind": s["kind"],
                "uv_analytic": uv_an[k].tolist(),
                "window_radius_px": float(Rw[k]),
                "deepdrr_minus_analytic": (c_dd["uv"] - uv_an[k]).tolist(),
                "nanodrr_minus_analytic": (c_nn["uv"] - uv_an[k]).tolist(),
                "deepdrr_minus_nanodrr": (c_dd["uv"] - c_nn["uv"]).tolist(),
                "raw_minus_nanodrr": (c_raw["uv"] - c_nn["uv"]).tolist(),
                "raw_predicted_offset": (uv_raw_pred[k] - uv_an[k]).tolist(),
                "annulus_rms_over_peak": {"deepdrr": c_dd["annulus_rms_over_peak"], "nanodrr": c_nn["annulus_rms_over_peak"]},
            }
            rows.append(row)
            for kind in (s["kind"], "all"):
                g = groups.setdefault(kind, {key: [] for key in ("dd_an", "nn_an", "dd_nn", "raw_nn", "raw_resid")})
                g["dd_an"].append(row["deepdrr_minus_analytic"])
                g["nn_an"].append(row["nanodrr_minus_analytic"])
                g["dd_nn"].append(row["deepdrr_minus_nanodrr"])
                g["raw_nn"].append(row["raw_minus_nanodrr"])
                g["raw_resid"].append(np.subtract(row["raw_minus_nanodrr"], row["raw_predicted_offset"]))

        # photometric check on air-material rays: exclude the dense spheres' windows
        L = ray_box_length(vol_hu, rts[v], intr)
        dens_int = AIR_DENSITY_AT_MINUS_1000 * L + AIR_DENSITY_SLOPE * nano[v]  # g/cm^3 * mm
        A_air = dens_int / 10.0  # g/cm^2
        p_pred = poly_transmission(A_air, E_pdf, mu_rho_air)
        H, W = L.shape
        vv, uu = np.mgrid[0:H, 0:W] + 0.5
        keep = np.ones_like(L, dtype=bool)
        for k, s in enumerate(spheres):
            if s["kind"] == "dense":
                keep &= np.hypot(uu - uv_an[k, 0], vv - uv_an[k, 1]) > Rw[k] + RING_PX[1]
        lp_dd = -np.log(dd["photon_prob"][v].astype(np.float64))
        lp_pred = -np.log(p_pred)
        sph = keep & (nano[v] > 0.005)  # light-sphere peak line integral is about 0.022
        air = keep & (nano[v] == 0) & (L > 1.0)
        rel = np.abs(lp_dd[sph] / lp_pred[sph] - 1)
        ab = np.abs(lp_dd[air] - lp_pred[air])
        miss = ray_box_length(vol_hu, rts[v], intr, lo_index=-2.5, hi_offset=0.5) == 0
        photometric.append(
            {
                "view": vname,
                "light_sphere_rays (line integral > 0.005)": {
                    "n": int(sph.sum()),
                    "median_rel_err": float(np.median(rel)),
                    "p99_rel_err": float(np.percentile(rel, 99)),
                    "max_rel_err": float(rel.max()),
                    "max_neglog_p": float(lp_pred[sph].max()),
                },
                "air_only_rays": {
                    "n": int(air.sum()),
                    "median_abs_err": float(np.median(ab)),
                    "p99_abs_err": float(np.percentile(ab, 99)),
                    "max_abs_err (grazing rays in the half-voxel face layers)": float(ab.max()),
                    "median_neglog_p": float(np.median(lp_pred[air])),
                },
                "rays_missing_deepdrr_box": {
                    "n": int(miss.sum()),
                    "max_abs_intensity_over_I0_minus_1": float(np.abs(dd["intensity_clean"][v][miss] / I0 - 1).max())
                    if miss.any()
                    else None,
                },
            }
        )

    scale = FULL.width / intr.width
    summary = {
        "detector_px": intr.width,
        "px_scale_to_full_detector": scale,
        "volume": {"shape": list(vol_hu.shape), "affine": vol_hu.affine.tolist(), "spacing": vol_hu.spacing.tolist()},
        "spheres": [
            {"kind": s["kind"], "hu": s["hu"], "centre": s["centre"].tolist(), "voxel_centroid": s["voxel_centroid"].tolist(), "n_voxels": s["n_voxels"]}
            for s in spheres
        ],
        "views": [{"name": n, "orbital": o, "angular": a, "iso_offset_mm": list(off)} for n, o, a, off in VIEWS],
        "offsets_px": {
            kind: {
                "deepdrr_minus_analytic": offset_stats(g["dd_an"]),
                "nanodrr_minus_analytic": offset_stats(g["nn_an"]),
                "deepdrr_minus_nanodrr": offset_stats(g["dd_nn"]),
                "raw_deepdrr_minus_nanodrr": offset_stats(g["raw_nn"]),
                "raw_minus_predicted_plus1voxel": offset_stats(g["raw_resid"]),
            }
            for kind, g in groups.items()
        },
        "target_deepdrr_minus_nanodrr_lt_0.05px_light": bool(offset_stats(groups["light"]["dd_nn"])["max_norm"] * scale < 0.05),
        "target_deepdrr_minus_nanodrr_lt_0.05px_all": bool(offset_stats(groups["all"]["dd_nn"])["max_norm"] * scale < 0.05),
        "photometric_air_material": photometric,
        "flat_field_I0_keV": I0,
        "deepdrr_render_s_per_view": dd["meta"]["timing_s"]["render_per_view"],
        "deepdrr_checks": dd["meta"]["checks"]["per_view"],
        "rows": rows,
    }
    return summary


# ---------------------------------------------------------------- (b)-(d) CT


def single_material_hu(hu: np.ndarray) -> np.ndarray:
    """Map HU in [-1000, 3000] affinely into [-1000, -801]: every voxel is then DeepDRR's air material, whose
    density 0.001029 HU + 1.030 and nanodrr's mu 0.0192 (1 + HU / 1000) are the same affine function of HU,
    so the two renderers integrate the same field (up to an affine map) and only geometry can differ."""
    h = np.clip(np.asarray(hu, dtype=np.float32), -1000.0, 3000.0)
    return (-1000.0 + (h + 1000.0) * np.float32(199.0 / 4000.0)).astype(np.float32)


def load_ct(case_id: int) -> tuple[Volume, Volume]:
    img = pengwin.load_case(case_id).image()
    A = np.asarray(img.affine, dtype=np.float64)
    hu = img.data[0].to(torch.float32)
    return Volume(hu.numpy(), A), Volume(hu_volume_to_mu(hu), A)


def check_ct(case_id: int, seed: int) -> tuple[dict, dict, dict]:
    hu, mu = load_ct(case_id)
    rts = view_poses(hu.center())
    intr = FULL.resized(512)
    scale = FULL.width / intr.width

    # (b) geometry at 512 px: realistic DeepDRR (thresholded materials), raw (no index fix), and a
    # single-material version of the same CT (exact affine relation between the two renderers)
    dd = deepdrr_run("ct512", hu, intr, rts, {"step": 0.1}, seed=seed)
    raw = deepdrr_run("ct512_raw", hu, intr, rts, {"step": 0.1, "index_offset_fix": False}, seed=seed)
    nano = nanodrr_run(mu, intr, rts, step_mm=0.2)
    hu1 = Volume(single_material_hu(hu.data), hu.affine)
    mu1 = Volume(hu_volume_to_mu(torch.from_numpy(hu1.data)), hu.affine)
    dd1 = deepdrr_run("ct512_single_material", hu1, intr, rts, {"step": 0.1}, seed=seed)
    nano1 = nanodrr_run(mu1, intr, rts, step_mm=0.2)
    # DeepDRR attenuates the CT's air (-1000 HU -> 0.001 g/cm^3) inside the CT box only, which nanodrr's
    # mu (0 at -1000 HU) does not: subtract the empty box's -log(I/I0) (box silhouette, path-length ramp)
    empty = Volume(np.full(hu.shape, -1000.0, dtype=np.float32), hu.affine)
    dd0 = deepdrr_run("ct512_empty_box", empty, intr, rts, {"step": 0.1}, seed=seed)
    img_box = dd_neglog(dd0)
    img_dd_nb, img_raw, img_dd1_nb = dd_neglog(dd), dd_neglog(raw), dd_neglog(dd1)
    img_dd, img_dd1 = img_dd_nb - img_box, img_dd1_nb - img_box
    att = dd1["meta"]["attenuation"]
    c = hu.center()
    selftest_d = np.array([-0.37, 0.61])
    synth = ndimage.shift(nano[0], (selftest_d[1], selftest_d[0]), order=3, mode="nearest")
    selftest = {
        "applied": selftest_d.tolist(),
        "fit_shift_error": (fit_shift(nano[0], synth) - selftest_d).tolist(),
        "phase_corr_error": (pc_shift(nano[0], synth) - selftest_d).tolist(),
    }
    per_view = []
    for v, (vname, *_r) in enumerate(VIEWS):
        pred = project_np(np.stack([c + hu.affine[:3, :3] @ np.ones(3), c]), rts[v], intr)[0]
        f_fix, f_raw, f_one = fit_shift(nano[v], img_dd[v]), fit_shift(nano[v], img_raw[v]), fit_shift(nano1[v], img_dd1[v])
        p_fix, p_raw, p_one = pc_shift(nano[v], img_dd[v]), pc_shift(nano[v], img_raw[v]), pc_shift(nano1[v], img_dd1[v])
        f_nb, f_one_nb = fit_shift(nano[v], img_dd_nb[v]), fit_shift(nano1[v], img_dd1_nb[v])
        # single material: DeepDRR photon_prob vs Beer-Lambert from nanodrr's line integral + in-box path
        L = ray_box_length(hu1, rts[v], intr)
        A_air = (AIR_DENSITY_AT_MINUS_1000 * L + AIR_DENSITY_SLOPE * nano1[v]) / 10.0
        lp_pred = -np.log(poly_transmission(A_air, np.asarray(att["pdf"]), np.asarray(att["mu_over_rho_cm2_per_g"]["air"])))
        lp_dd = -np.log(dd1["photon_prob"][v].astype(np.float64))
        m = lp_pred > 0.1 * lp_pred.max()
        rel = np.abs(lp_dd[m] / lp_pred[m] - 1)
        per_view.append(
            {
                "view": vname,
                "frac_pixels_line_integral_gt_0.05": float((nano[v] > 0.05).mean()),
                "box_air_neglog_min_max": [float(img_box[v].min()), float(img_box[v].max())],
                "ncc": ncc(img_dd[v], nano[v]),
                "ncc_no_box_subtraction": ncc(img_dd_nb[v], nano[v]),
                "ncc_raw": ncc(img_raw[v], nano[v]),
                "ncc_single_material": ncc(img_dd1[v], nano1[v]),
                "ncc_single_material_no_box_subtraction": ncc(img_dd1_nb[v], nano1[v]),
                "shift_fit_no_box_subtraction_px": f_nb.tolist(),
                "single_material_shift_fit_no_box_subtraction_px": f_one_nb.tolist(),
                "shift_fit_px": f_fix.tolist(),
                "shift_phasecorr_px": p_fix.tolist(),
                "shift_fit_full_px": (f_fix * scale).tolist(),
                "shift_phasecorr_full_px": (p_fix * scale).tolist(),
                "single_material_shift_fit_px": f_one.tolist(),
                "single_material_shift_phasecorr_px": p_one.tolist(),
                "single_material_shift_fit_full_px": (f_one * scale).tolist(),
                "single_material_neglog_photon_prob_rel_err_median_p99_max": [
                    float(np.median(rel)),
                    float(np.percentile(rel, 99)),
                    float(rel.max()),
                ],
                "raw_shift_fit_px": f_raw.tolist(),
                "raw_shift_phasecorr_px": p_raw.tolist(),
                "raw_predicted_plus1voxel_px_at_volume_centre": (pred[0] - pred[1]).tolist(),
            }
        )

    def max_abs(key: str) -> float:
        return float(np.abs(np.array([p[key] for p in per_view])).max() * scale)

    geometry = {
        "case": case_id,
        "detector_px": intr.width,
        "px_scale_to_full_detector": scale,
        "volume_shape": list(hu.shape),
        "spacing": hu.spacing.tolist(),
        "nanodrr_step_mm": 0.2,
        "deepdrr_step_mm": 0.1,
        "single_material_map": "HU' = -1000 + (clip(HU, -1000, 3000) + 1000) * 199 / 4000 (all DeepDRR air)",
        "deepdrr_images": "-log(I/I0) minus the empty CT box's -log(I/I0) unless a key says no_box_subtraction; "
        "raw (no index fix) not box-subtracted",
        "shift_estimator_selftest_px": selftest,
        "per_view": per_view,
        "max_abs_shift_fit_full_px": max_abs("shift_fit_px"),
        "max_abs_shift_phasecorr_full_px": max_abs("shift_phasecorr_px"),
        "single_material_max_abs_shift_fit_full_px": max_abs("single_material_shift_fit_px"),
        "single_material_max_abs_shift_phasecorr_full_px": max_abs("single_material_shift_phasecorr_px"),
        "min_ncc": float(min(p["ncc"] for p in per_view)),
        "min_ncc_single_material": float(min(p["ncc_single_material"] for p in per_view)),
    }

    # (c) timing at 1436 px
    timing = {"case": case_id, "detector_px": FULL.width, "n_views": len(rts), "deepdrr": {}}
    full_imgs = {}
    for step in (0.1, 0.5):
        out = deepdrr_run(f"ct1436_step{step}", hu, FULL, rts, {"step": step}, seed=seed)
        m = out["meta"]
        full_imgs[step] = dd_neglog(out)
        timing["deepdrr"][f"step_{step}mm"] = {
            "step_in_voxels_min_max": [step / float(hu.spacing.max()), step / float(hu.spacing.min())],
            "render_s_per_view": m["timing_s"]["render_per_view"],
            "projector_initialize_s (upload + setup; kernel from CuPy cache)": m["timing_s"]["projector_initialize"],
            "read_nifti_s": m["timing_s"]["read_nifti"],
            "build_volume_density_materials_s": m["timing_s"]["build_volume_density_materials"],
            "tool_total_s (excl. Python imports)": m["timing_s"]["total"],
            "subprocess_wall_s (incl. imports)": out["wall_s"],
            "gpu_used_MiB": {k: v / 2**20 for k, v in m["gpu_memory_bytes"].items() if k != "note"},
            "gpu_increase_MiB_peak": (m["gpu_memory_bytes"]["peak_during_render"] - m["gpu_memory_bytes"]["before_initialize"]) / 2**20,
            "gpu": m["gpu"],
        }
    d = full_imgs[0.5] - full_imgs[0.1]
    timing["step0.5_vs_step0.1"] = {
        "max_abs_diff_neglog": float(np.abs(d).max()),
        "rms_diff_neglog": float(np.sqrt(np.mean(d**2))),
        "max_neglog_step0.1": float(full_imgs[0.1].max()),
        "ncc": ncc(full_imgs[0.5], full_imgs[0.1]),
    }
    subj = mu.to_subject("cuda")
    T = torch.from_numpy(rts[0])[None]
    render_volume(mu, FULL, T, subject=subj)  # warm-up
    times = []
    for Tv in rts:
        torch.cuda.synchronize()
        t = time.perf_counter()
        render_volume(mu, FULL, torch.from_numpy(Tv)[None], subject=subj)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    del subj
    torch.cuda.empty_cache()
    timing["nanodrr_reference"] = {"step_mm": float(mu.spacing.min()), "render_s_per_view": times, "backend": "auto (triton)"}

    # (d) noise + scatter
    noise_cfg, scatter_cfg = {"photon_count": 1e4}, {"spr": 0.5, "sigma_px": 40.0}
    out = deepdrr_run("ct1436_noise", hu, FULL, rts[:1], {"step": 0.1}, scatter=scatter_cfg, noise=noise_cfg, seed=seed)
    noise = noise_summary(out, noise_cfg["photon_count"], scatter_cfg)
    return geometry, timing, noise


def noise_summary(out: dict, N: float, scatter: dict) -> dict:
    """Noise of -log(I/I0) = exact noise field noisy - expected (same expected image the noise was drawn
    around), in the flattest 165 px body window, at full resolution and after 11 x 11 area averaging.
    Predictions: DeepDRR's model is relative Poisson noise 1/sqrt(N p) convolved with its 3x3 kernel k,
    so var = sum(k^2) / (N p) per pixel and var(block mean) = sum(c^2) / 121^2 / (N p) with
    c = ones(11, 11) (full-)convolved with k (p = expected photon fraction incl. scatter)."""
    from scipy.signal import convolve2d

    k = np.asarray(out["meta"]["noise_model"]["kernel_shot_noise"], dtype=np.float64)
    k_sq = float((k**2).sum())
    I0 = float(out["flat_field"])
    noisy = br.neglog(out["intensity"][0], I0)
    expect = br.neglog(out["intensity_expected"][0], I0)
    clean = br.neglog(out["intensity_clean"][0], I0)
    p_tot = out["photon_prob_expected"][0].astype(np.float64)
    n = noisy - expect
    b = 11
    win = 15 * b  # 165 px window = 15 x 15 blocks of 11 x 11
    best = None
    for r in range(0, noisy.shape[0] - win + 1, 55):
        for c in range(0, noisy.shape[1] - win + 1, 55):
            e = expect[r : r + win, c : c + win]
            if e.min() < 0.3:  # stay inside the body
                continue
            s = float(e.std())
            if best is None or s < best[0]:
                best = (s, r, c)
    _, r, c = best
    sl = (slice(r, r + win), slice(c, c + win))
    nw = n[sl]
    blocks = nw.reshape(15, b, 15, b).mean(axis=(1, 3))
    pbar = float(p_tot[sl].mean())
    inv_p = float((1.0 / p_tot[sl]).mean())
    c_blk = convolve2d(np.ones((b, b)), k, mode="full")
    # whole image, noise normalised by its predicted std per pixel and per 11 x 11 block
    z = n * np.sqrt(N * p_tot / k_sq)
    nb = noisy.shape[0] // b
    crop = (slice(0, nb * b), slice(0, nb * b))
    blk_n = n[crop].reshape(nb, b, nb, b).mean(axis=(1, 3))
    blk_inv_p = (1.0 / p_tot[crop]).reshape(nb, b, nb, b).mean(axis=(1, 3))
    z11 = blk_n / (np.sqrt(float((c_blk**2).sum()) * blk_inv_p / N) / b**2)
    z11 = z11[1:-1, 1:-1]  # DeepDRR's convolution zero-pads at the image border
    return {
        "photon_count": N,
        "scatter": scatter,
        "flat_window": {"row0": r, "col0": c, "size_px": win},
        "window_mean_neglog_expected": float(expect[sl].mean()),
        "window_std_neglog_expected (anatomy)": float(expect[sl].std()),
        "window_mean_transmission_primary": float(np.exp(-clean[sl]).mean()),
        "window_mean_scatter_to_primary": float((out["intensity_expected"][0][sl] / out["intensity_clean"][0][sl] - 1).mean()),
        "window_mean_expected_photons": pbar * N,
        "noise_std_full_res": float(nw.std()),
        "noise_std_full_res_predicted": math.sqrt(k_sq * inv_p / N),
        "noisy_image_std_full_res (noise + anatomy)": float(noisy[sl].std()),
        "noise_std_11x11_area_avg": float(blocks.std()),
        "noise_std_11x11_area_avg_predicted": math.sqrt(float((c_blk**2).sum()) * inv_p / N) / b**2,
        "noisy_image_std_11x11_area_avg (noise + anatomy)": float(noisy[sl].reshape(15, b, 15, b).mean(axis=(1, 3)).std()),
        "n_blocks": int(blocks.size),
        "kernel_sum": float(k.sum()),
        "kernel_sum_sq": k_sq,
        "whole_image_normalised_noise_std (expect 1)": float(z[1:-1, 1:-1].std()),
        "whole_image_normalised_11x11_block_noise_std (expect 1)": float(z11.std()),
        "n_blocks_whole_image": int(z11.size),
        "whole_image_mean_noise_neglog": float(n.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/m4_deepdrr_geometry")
    ap.add_argument("--case", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=["all", "phantom", "ct"], default="all", help="development: run one part")
    args = ap.parse_args()
    config = {
        **vars(args),
        "detector_full": {"sdd": FULL.sdd, "delx": FULL.delx, "height": FULL.height, "width": FULL.width},
        "sid": SID,
        "views": [list(v[:3]) + [list(v[3])] for v in VIEWS],
        "spheres": [[k, h, list(o)] for k, h, o in SPHERES],
        "radius_mm": RADIUS_MM,
        "deepdrr": br.DEFAULT_DEEPDRR,
        "deepdrr_python": br.deepdrr_python(),
        "scenes": str(SCENES),
    }
    out = start_run(args.out, config, seed=args.seed)
    torch.manual_seed(args.seed)
    t = time.perf_counter()
    phantom_summary = check_phantom(args.seed) if args.only in ("all", "phantom") else None
    geometry, timing, noise = check_ct(args.case, args.seed) if args.only in ("all", "ct") else (None, None, None)
    finish_run(
        out,
        {
            "phantom": phantom_summary,
            "ct_geometry": geometry,
            "timing": timing,
            "noise_scatter": noise,
            "wall_s": time.perf_counter() - t,
        },
    )


if __name__ == "__main__":
    main()
