"""Exact additive multi-body decomposition of a CT (brief Section 4.1) and body assignment (4.2).

For a scalar volume f (attenuation mu, or HU) and moving bodies k = 1..K with masks M_k:
- E_k = M_k grown by one voxel (26-neighbourhood) into unlabelled voxels, so partial-volume voxels at
  the bone surface move with the bone. A ring voxel next to several bodies goes to the body with the
  most neighbours in its 3x3x3 block (ties: lowest k). Labelled voxels of other pieces are never taken.
- f_soft = median of f over unlabelled voxels 3-5 mm from any labelled bone.
- background f_B = f with every E_k voxel set to f_soft (static bones, including the anchor, stay).
- excess f_k = (f - f_soft) * E_k, cropped to bbox(E_k) + margin (default 10 mm), affine shifted.
Voxelwise, f_B + sum_k f_k = f exactly (up to float rounding), so at the identity pose the multi-body
render equals the full render up to ray-sampling error. Moving body k by T_k gives the volume
f_B(x) + sum_k f_k(T_k^{-1} x); `resample_moved` builds that volume on the background grid (the
"physically moved" CT used as an independent reference and as DeepDRR input).

PENGWIN body plan (DECISIONS.md, 2026-10-28, human sign-off): anchor = main sacral piece + main piece
of the least-injured hip; every other piece >= 2 cm^3 is a moving body; smaller pieces merge into the
piece they touch most (face neighbours) or stay static if isolated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..io.pengwin import GROUPS
from .volume import Volume

_CUBE = np.ones((3, 3, 3), dtype=bool)
_FACES = ndimage.generate_binary_structure(3, 1)


@dataclass
class BodyPlan:
    """Which labels form which rigid body. Body 0 is static (anchor and anything that does not move)."""

    body_of_label: dict[int, int]
    names: list[str]  # names[k - 1] is the name of moving body k
    anchor_labels: list[int]
    merged_small: dict[int, int | None] = field(default_factory=dict)  # small label -> host (None: static)
    info: dict = field(default_factory=dict)

    @property
    def n_moving(self) -> int:
        return len(self.names)

    def labels_of(self, body: int) -> list[int]:
        return sorted(lab for lab, b in self.body_of_label.items() if b == body)


@dataclass
class Fragment:
    name: str
    body: int  # 1..K
    labels: list[int]
    excess: Volume  # (f - f_soft) on E_k, cropped with margin
    mask: Volume  # uint8 M_k (without the ring) on the same crop grid
    centroid: np.ndarray  # (3,) world mm, mean of M_k voxel centres
    volume_mm3: float
    n_ring_voxels: int
    touches_edge: bool  # body reaches the CT grid boundary (cut by the field of view)


@dataclass
class Decomposition:
    soft_value: float
    background: Volume
    fragments: list[Fragment]
    stats: dict

    @property
    def n_moving(self) -> int:
        return len(self.fragments)

    def pivots(self) -> np.ndarray:
        return np.stack([f.centroid for f in self.fragments]) if self.fragments else np.zeros((0, 3))


# ----------------------------------------------------------------------------------------------
# Body plans
# ----------------------------------------------------------------------------------------------


def label_volumes(labels: np.ndarray, voxel_volume: float) -> dict[int, float]:
    ids, counts = np.unique(labels, return_counts=True)
    return {int(i): float(c) * voxel_volume for i, c in zip(ids, counts) if i != 0}


def _bbox(mask: np.ndarray, pad: int | np.ndarray = 0) -> tuple[np.ndarray, np.ndarray]:
    idx = np.nonzero(mask)
    lo = np.array([i.min() for i in idx]) - pad
    hi = np.array([i.max() for i in idx]) + 1 + pad
    return np.maximum(lo, 0), np.minimum(hi, mask.shape)


def contact_counts(labels: np.ndarray, label: int) -> dict[int, int]:
    """Number of voxels of each other label face-adjacent to `label`."""
    lo, hi = _bbox(labels == label, pad=1)
    sub = labels[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    m = sub == label
    ring = ndimage.binary_dilation(m, _FACES) & ~m
    ids, counts = np.unique(sub[ring], return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts) if i != 0}


def merge_small_pieces(
    labels: np.ndarray, voxel_volume: float, min_volume_mm3: float
) -> tuple[dict[int, int | None], dict[int, float]]:
    """Host label for every piece below `min_volume_mm3` (None if it touches no large piece).

    A small piece touching only other small pieces follows them to their host (resolved transitively).
    """
    vols = label_volumes(labels, voxel_volume)
    small = sorted(lab for lab, v in vols.items() if v < min_volume_mm3)
    direct: dict[int, int | None] = {}
    for lab in small:
        cc = contact_counts(labels, lab)
        direct[lab] = max(cc, key=lambda k: (cc[k], -k)) if cc else None
    host: dict[int, int | None] = {}
    for lab in small:
        seen, cur = {lab}, direct[lab]
        while cur is not None and cur in direct and cur not in seen:  # host is itself small
            seen.add(cur)
            cur = direct[cur]
        host[lab] = None if (cur is None or cur in direct) else cur
    return host, vols


def pengwin_body_plan(
    labels: np.ndarray, voxel_volume: float, min_volume_mm3: float = 2000.0, anchor: str = "sacrum+hip"
) -> BodyPlan:
    """PENGWIN rigid bodies. `anchor`: "sacrum+hip" (main setting) or "sacrum" (all-bodies-move ablation)."""
    if anchor not in ("sacrum+hip", "sacrum"):
        raise ValueError(anchor)
    host, vols = merge_small_pieces(labels, voxel_volume, min_volume_mm3)
    big = sorted(lab for lab in vols if lab not in host)

    groups = {g: [lab for lab in big if lab in r] for g, r in GROUPS.items()}
    group_vol = {g: sum(vols[lab] for lab in vols if lab in r) for g, r in GROUPS.items()}
    main = {g: max(labs, key=lambda lab: vols[lab]) for g, labs in groups.items() if labs}
    info: dict = {
        "main_label": main,
        "main_label_is_annotated_main": {g: main[g] == min(GROUPS[g]) for g in main},
        "n_big_per_group": {g: len(labs) for g, labs in groups.items()},
    }
    if "sacrum" not in main:
        raise ValueError("case has no sacral piece >= min volume; anchor undefined")

    anchor_labels = [main["sacrum"]]
    if anchor == "sacrum+hip":
        hips = [g for g in ("left_hip", "right_hip") if g in main]
        if not hips:
            raise ValueError("case has no hip piece >= min volume")

        def injury(g: str) -> tuple[int, float]:  # fewer pieces, then larger main fraction
            return (len(groups[g]), -vols[main[g]] / group_vol[g])

        least = min(hips, key=injury)  # min() keeps the first (left) on ties
        info["least_injured_hip"] = least
        info["hip_tie"] = len(hips) == 2 and injury(hips[0]) == injury(hips[1])
        anchor_labels.append(main[least])

    body_of_label: dict[int, int] = {lab: 0 for lab in anchor_labels}
    names: list[str] = []
    for lab in big:
        if lab in body_of_label:
            continue
        names.append(f"{_group_name(lab)}:{lab}")
        body_of_label[lab] = len(names)
    for lab, h in host.items():
        body_of_label[lab] = 0 if h is None else body_of_label[h]
    info["n_small_merged"] = sum(h is not None for h in host.values())
    info["n_small_static"] = sum(h is None for h in host.values())
    return BodyPlan(body_of_label, names, sorted(anchor_labels), host, info)


def _group_name(label: int) -> str:
    for g, r in GROUPS.items():
        if label in r:
            return g
    return "label"


def explicit_body_plan(bodies: dict[str, list[int]], static_labels: list[int]) -> BodyPlan:
    """Body plan from explicit label lists (e.g. DeepFluoro protocols)."""
    body_of_label = {lab: 0 for lab in static_labels}
    names = []
    for name, labs in bodies.items():
        names.append(name)
        for lab in labs:
            if lab in body_of_label:
                raise ValueError(f"label {lab} assigned twice")
            body_of_label[lab] = len(names)
    return BodyPlan(body_of_label, names, sorted(static_labels))


def restrict_plan(plan: BodyPlan, moving: list[int]) -> BodyPlan:
    """The same plan with only bodies `moving` (ids 1..K) still moving; the others become static.

    Used to hold bodies that no view shows well at their true pose. Kept bodies are renumbered
    1..K' in their original order. The anchor is unchanged; frozen body names go to info.
    """
    keep = sorted(set(moving))
    if any(k < 1 or k > plan.n_moving for k in keep):
        raise ValueError(f"moving bodies {keep} not in 1..{plan.n_moving}")
    new_id = {k: i + 1 for i, k in enumerate(keep)}
    body_of_label = {lab: new_id.get(b, 0) for lab, b in plan.body_of_label.items()}
    info = dict(plan.info)
    info["frozen_bodies"] = [plan.names[k - 1] for k in range(1, plan.n_moving + 1) if k not in new_id]
    return BodyPlan(body_of_label, [plan.names[k - 1] for k in keep], list(plan.anchor_labels), dict(plan.merged_small), info)


# ----------------------------------------------------------------------------------------------
# Decomposition
# ----------------------------------------------------------------------------------------------


def soft_tissue_value(values: np.ndarray, bone: np.ndarray, spacing: np.ndarray, shell_mm=(3.0, 5.0)) -> dict:
    """Median of `values` over unlabelled voxels at distance [lo, hi] mm from labelled bone."""
    pad = np.ceil(shell_mm[1] / spacing).astype(int) + 2
    lo, hi = _bbox(bone, pad)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    dist = ndimage.distance_transform_edt(~bone[sl], sampling=spacing)
    shell = (dist >= shell_mm[0]) & (dist <= shell_mm[1])
    v = values[sl][shell]
    return {
        "value": float(np.median(v)),
        "p25": float(np.percentile(v, 25)),
        "p75": float(np.percentile(v, 75)),
        "n_voxels": int(v.size),
    }


def expand_bodies(bodymap: np.ndarray, labelled: np.ndarray, n_bodies: int) -> np.ndarray:
    """Grow each moving body (ids 1..n) by one voxel (26-neighbourhood) into unlabelled voxels."""
    out = bodymap.copy()
    moving = bodymap > 0
    if n_bodies == 0 or not moving.any():
        return out
    lo, hi = _bbox(moving, pad=2)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub = bodymap[sl]
    cand = ndimage.binary_dilation(sub > 0, _CUBE) & ~labelled[sl]
    best = np.zeros(sub.shape, dtype=np.float32)
    owner = np.zeros(sub.shape, dtype=bodymap.dtype)
    for k in range(1, n_bodies + 1):
        cnt = ndimage.uniform_filter((sub == k).astype(np.float32), size=3, mode="constant")
        take = cand & (cnt > best + 1e-6)  # strict: ties keep the lower k
        owner[take] = k
        best = np.where(take, cnt, best)
    view = out[sl]
    view[cand] = owner[cand]
    return out


def decompose(
    volume: Volume,
    labels: np.ndarray,
    plan: BodyPlan,
    margin_mm: float = 10.0,
    shell_mm: tuple[float, float] = (3.0, 5.0),
    soft_value: float | None = None,
) -> Decomposition:
    """Split `volume` (mu or HU) into a static background and per-body excess volumes."""
    if labels.shape != volume.shape:
        raise ValueError(f"labels {labels.shape} vs volume {volume.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        labels = np.rint(labels).astype(np.int32)
    values = volume.data.astype(np.float32, copy=False)
    spacing = volume.spacing
    labelled = labels > 0
    unknown = set(np.unique(labels[labelled]).tolist()) - set(plan.body_of_label)
    if unknown:
        raise ValueError(f"labels without a body: {sorted(unknown)}")

    soft = soft_tissue_value(values, labelled, spacing, shell_mm)
    f_soft = soft["value"] if soft_value is None else float(soft_value)

    lut = np.zeros(int(labels.max()) + 1, dtype=np.int16)
    for lab, b in plan.body_of_label.items():
        if lab <= labels.max():
            lut[lab] = b
    bodymap = lut[labels]
    expanded = expand_bodies(bodymap, labelled, plan.n_moving)

    background = values.copy()
    background[expanded > 0] = f_soft
    margin = np.ceil(margin_mm / spacing).astype(int)
    frags = []
    for k in range(1, plan.n_moving + 1):
        ek = expanded == k
        mk = bodymap == k
        if not mk.any():
            raise ValueError(f"body {k} ({plan.names[k - 1]}) is empty")
        lo, hi = _bbox(ek, margin)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        excess = np.where(ek[sl], values[sl] - np.float32(f_soft), np.float32(0.0)).astype(np.float32)
        crop_affine = volume.affine.copy()
        crop_affine[:3, 3] = volume.affine[:3, :3] @ lo + volume.affine[:3, 3]
        idx = np.argwhere(mk)
        centroid = idx.mean(0) @ volume.affine[:3, :3].T + volume.affine[:3, 3]
        frags.append(
            Fragment(
                name=plan.names[k - 1],
                body=k,
                labels=plan.labels_of(k),
                excess=Volume(excess, crop_affine),
                mask=Volume(mk[sl].astype(np.uint8), crop_affine.copy()),
                centroid=centroid,
                volume_mm3=float(mk.sum()) * volume.voxel_volume,
                n_ring_voxels=int(ek.sum() - mk.sum()),
                touches_edge=bool(np.any(idx.min(0) == 0) or np.any(idx.max(0) == np.asarray(labels.shape) - 1)),
            )
        )
    stats = {"soft": soft, "soft_value_used": f_soft, "margin_vox": margin.tolist()}
    return Decomposition(f_soft, Volume(background, volume.affine.copy()), frags, stats)


def embed(fragment_volume: Volume, grid: Volume) -> np.ndarray:
    """Place a crop back on the full grid it was cut from (identity pose; affines must align)."""
    rel = np.linalg.inv(grid.affine) @ fragment_volume.affine
    if not np.allclose(rel[:3, :3], np.eye(3), atol=1e-6):
        raise ValueError("crop is not axis-aligned with the grid")
    lo = np.rint(rel[:3, 3]).astype(int)
    out = np.zeros(grid.shape, dtype=np.float32)
    s = fragment_volume.shape
    out[lo[0] : lo[0] + s[0], lo[1] : lo[1] + s[1], lo[2] : lo[2] + s[2]] = fragment_volume.data
    return out


def resample_moved(
    background: Volume,
    fragments: list[Volume],
    poses: list[np.ndarray],
    order: int = 1,
    pad_mm: float = 0.0,
    pad_value: float = 0.0,
) -> Volume:
    """Physically moved volume on the background grid: f_B(x) + sum_k f_k(T_k^{-1} x).

    Each crop is resampled (spline `order`, zero outside) onto the background voxels covered by its
    moved bounding box. Independent of the renderer; used as the M2 reference and for DeepDRR input.
    Parts moved outside the grid are lost unless the grid is padded by `pad_mm` (filled with
    `pad_value`: 0 for mu, -1000 for HU); bones cut by the CT field of view need this.
    """
    if pad_mm > 0:
        background = background.pad(np.ceil(pad_mm / background.spacing).astype(int), pad_value)
    out = background.data.astype(np.float32, copy=True)
    inv_bg = np.linalg.inv(background.affine)
    for vol, T in zip(fragments, poses):
        corners = vol.corners() @ T[:3, :3].T + T[:3, 3]
        idx = corners @ inv_bg[:3, :3].T + inv_bg[:3, 3]
        lo = np.maximum(np.floor(idx.min(0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(idx.max(0)).astype(int) + 2, background.shape)
        if np.any(hi <= lo):
            continue
        out[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] += sample_moved(vol, T, background.affine, lo, hi - lo, order)
    return Volume(out, background.affine.copy())


def sample_moved(
    vol: Volume, T: np.ndarray, grid_affine: np.ndarray, lo: np.ndarray, shape: np.ndarray, order: int = 1,
    chunk_voxels: int = 4_000_000,
) -> np.ndarray:
    """Values of vol(T^{-1} x) at the grid voxels lo + [0, shape) of `grid_affine` (zero outside vol).

    Works in slabs along the first axis so memory stays bounded (~100 bytes per voxel per slab).
    """
    shape = np.asarray(shape, dtype=int)
    out = np.zeros(tuple(shape), dtype=np.float32)
    # voxel index on the grid -> index in vol, composed once: inv(A_vol) T^{-1} A_grid
    M = np.linalg.inv(vol.affine) @ np.linalg.inv(T) @ grid_affine
    coeffs = ndimage.spline_filter(vol.data, order=order) if order > 1 else vol.data
    jk = np.stack(np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij"), -1).reshape(-1, 2) + lo[1:]
    rows = max(1, chunk_voxels // max(1, jk.shape[0]))
    for i0 in range(0, shape[0], rows):
        i = np.arange(i0, min(i0 + rows, shape[0])) + lo[0]
        ijk = np.concatenate(
            [np.repeat(i, jk.shape[0])[:, None], np.tile(jk, (i.size, 1))], 1
        ).astype(np.float64)
        src = ijk @ M[:3, :3].T + M[:3, 3]
        vals = ndimage.map_coordinates(coeffs, src.T, order=order, mode="constant", cval=0.0, prefilter=False)
        out[i0 : i0 + i.size] = vals.reshape(i.size, shape[1], shape[2])
    return out
