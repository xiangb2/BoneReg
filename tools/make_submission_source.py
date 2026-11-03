"""Flat LaTeX source for the journal submission system (Elsevier Editorial Manager).

Inlines every \\input of paper/main.tex (sections, generated macros and tables) into one manuscript.tex, renames
the figures to Figure_<n>.pdf in the order they are numbered (source order of the figure environments) and
copies refs.bib and the bibliography (main.bbl) next to it, so the system can compile it from one flat folder
with pdfLaTeX or XeLaTeX. Run from the repo root after building paper/main.pdf (the .bbl comes from that build):

    python tools/make_submission_source.py --out submission/latex_source
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

INPUT_RE = re.compile(r"\\input\{([^}]+)\}")


def inline(path: Path, root: Path, depth: int = 0) -> str:
    if depth > 10:
        raise RecursionError(path)
    text = path.read_text(encoding="utf-8")

    def repl(m: re.Match) -> str:
        name = m.group(1)
        f = root / (name if name.endswith(".tex") else name + ".tex")
        body = inline(f, root, depth + 1).rstrip("\n")
        return f"% ---- begin {name} ----\n{body}\n% ---- end {name} ----"

    lines = []
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("%"):
            lines.append(line)
            continue
        lines.append(INPUT_RE.sub(lambda m: repl(m), line))
    return "".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="paper")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--out", default="submission/latex_source")
    args = ap.parse_args()
    paper, figs, out = Path(args.paper), Path(args.figures), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tex = inline(paper / "main.tex", paper)
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    mapping = {}
    for n in names:
        if n not in mapping:
            mapping[n] = f"Figure_{len(mapping) + 1}"
    for src, dst in mapping.items():
        f = figs / (src if src.endswith(".pdf") else src + ".pdf")
        shutil.copy2(f, out / f"{dst}.pdf")
        tex = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{" + re.escape(src) + r"\}", lambda m: f"{m.group(1)}{{{dst}}}", tex)
    tex = tex.replace("\\graphicspath{{../figures/}}", "% figures are in the same folder")
    (out / "manuscript.tex").write_text(tex, encoding="utf-8", newline="\n")
    shutil.copy2(paper / "refs.bib", out / "refs.bib")
    if (paper / "main.bbl").exists():
        shutil.copy2(paper / "main.bbl", out / "manuscript.bbl")
    (out / "figure_map.txt").write_text("\n".join(f"{d}.pdf <- figures/{s}.pdf" for s, d in mapping.items()) + "\n",
                                        encoding="utf-8", newline="\n")
    print(f"{out}/manuscript.tex, {len(mapping)} figures:", mapping)


if __name__ == "__main__":
    main()
