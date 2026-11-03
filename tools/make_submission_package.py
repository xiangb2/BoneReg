"""Assemble the Medical Image Analysis submission package in submission/ (git-ignored: the figures are derived
from patient CT). Run in WSL from the repo root after building paper/main.pdf and paper/supplement.pdf:

    python tools/make_submission_package.py
    NODE_PATH=~/docxgen/node_modules node tools/make_submission_docs.js submission   # the .docx files

Produces: Manuscript.pdf (compiled from the flat source), LaTeX_source.zip (manuscript.tex, refs.bib,
manuscript.bbl, Figure_1-7.pdf), Figures/Figure_<n>.pdf, Graphical_abstract.tif/.pdf, Supplementary_material.pdf,
and README_submission.md (what to upload where, what the authors still have to do).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image

TECTONIC = Path.home() / "miniforge3/envs/tex/bin/tectonic"
OUT = Path("submission")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    # the bibliography (.bbl) comes from a build of paper/main.tex with intermediates kept (git-ignored)
    subprocess.run([str(TECTONIC), "-X", "compile", "--keep-intermediates", "main.tex"], cwd="paper", check=True, capture_output=True)
    subprocess.run([sys.executable, "tools/make_submission_source.py", "--out", str(OUT / "latex_source")], check=True)
    src = OUT / "latex_source"
    subprocess.run([str(TECTONIC), "-X", "compile", "manuscript.tex"], cwd=src, check=True, capture_output=True)
    shutil.move(str(src / "manuscript.pdf"), OUT / "Manuscript.pdf")
    zpath = OUT / "LaTeX_source.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.iterdir()):
            if f.suffix in (".tex", ".bib", ".bbl", ".pdf"):
                z.write(f, f.name)
    figs = OUT / "Figures"
    if figs.exists():
        shutil.rmtree(figs)
    figs.mkdir()
    for f in sorted(src.glob("Figure_*.pdf")):
        shutil.copy2(f, figs / f.name)
    im = Image.open("figures/graphical_abstract.png")
    bg = Image.new("RGB", im.size, "white")
    bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
    bg.save(OUT / "Graphical_abstract.tif", dpi=(400, 400), compression="tiff_lzw")
    shutil.copy2("figures/graphical_abstract.pdf", OUT / "Graphical_abstract.pdf")
    shutil.copy2("paper/supplement.pdf", OUT / "Supplementary_material.pdf")
    shutil.copy2("tools/submission_README.md", OUT / "README_submission.md")
    print("package in", OUT, "| graphical abstract", bg.size, "px")


if __name__ == "__main__":
    main()
