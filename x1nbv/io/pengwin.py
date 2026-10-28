"""PENGWIN Task 1 (Zenodo 10927452): 100 pelvic fracture CTs (MHA) with fragment labels.

Labels: 0 background; 1-10 sacrum fragments; 11-20 left hipbone fragments; 21-30 right hipbone
fragments (within each group, 1/11/21 is the main fragment as annotated). Fragments < 500 mm^3 were
omitted by the annotators.

Frames: images are read with torchio (RAS+ world, mm), the same convention as everything else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchio import LabelMap, ScalarImage

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "pengwin"
CASE_IDS = tuple(range(1, 101))
GROUPS = {"sacrum": range(1, 11), "left_hip": range(11, 21), "right_hip": range(21, 31)}


def group_of(label: int) -> str:
    for g, r in GROUPS.items():
        if label in r:
            return g
    raise ValueError(label)


@dataclass
class PengwinCase:
    case_id: int
    image_path: Path
    label_path: Path

    def image(self) -> ScalarImage:
        return ScalarImage(self.image_path)

    def labels(self) -> LabelMap:
        return LabelMap(self.label_path)


def load_case(case_id: int, root: Path | str = DEFAULT_ROOT) -> PengwinCase:
    root = Path(root)
    return PengwinCase(case_id, root / "images" / f"{case_id:03d}.mha", root / "labels" / f"{case_id:03d}.mha")


def fragment_volumes(labels: LabelMap) -> dict[int, float]:
    """Volume (mm^3) of each nonzero label."""
    data = labels.data[0]
    vox = float(np.prod(labels.spacing))
    ids, counts = torch.unique(data, return_counts=True)
    return {int(i): float(c) * vox for i, c in zip(ids, counts) if int(i) != 0}
