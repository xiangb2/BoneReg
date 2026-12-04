"""Figures for the repository README (docs/figures/), regenerated from results/ only.

None of them holds an image derived from the datasets (CT renders, DRRs, simulated or real fluoroscopy, overlays),
which data/README.md forbids redistributing: the overview is the graphical abstract with a C-arm schematic in place of
the case's CT and shot (experiments.figures.readme_overview); the others are the paper's result plots (figures 3, 4
and 5 of the paper: calibration, failure detection and stopping, certification and accuracy by shot). Run from the
repository root (WSL):

    python tools/make_readme_figures.py
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import figures as F  # noqa: E402

TARGETS = [  # (figure function, file it writes, README file name)
    (F.readme_overview, "readme_overview.png", "overview.png"),
    (F.fig5, "fig5_calibration.png", "calibration.png"),
    (F.fig9, "fig9_failure_detection.png", "failure_detection.png"),
    (F.fig3, "fig3_certified_vs_shots_t2.png", "certified_vs_shots.png"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--width", type=int, default=1800, help="maximum width in pixels")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    F.style()
    with tempfile.TemporaryDirectory() as td:
        for fn, made, name in TARGETS:
            fn(res, Path(td))
            im = Image.open(Path(td) / made).convert("RGB")
            if im.width > args.width:
                im = im.resize((args.width, round(im.height * args.width / im.width)), Image.LANCZOS)
            im.save(out / name, optimize=True)
            print(f"{out / name}: {im.width}x{im.height}, {(out / name).stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
