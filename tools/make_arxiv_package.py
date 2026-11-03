"""arXiv source package: the paper with its supplementary material appended after the references, as one
self-contained pdfLaTeX document.

arXiv compiles the source itself (pdfLaTeX; it does not run BibTeX and publishes the source files), so the package
  - flattens paper/main.tex (sections, generated macros and tables) into main.tex, with \\pdfoutput=1 first;
  - appends paper/supplement.tex's body after the references as "Supplementary material", numbered S1, S2, ...
    (sections, tables, figures; elsarticle's appendix numbering undone; a float barrier before every section, as
    the supplement's placeins [section] option did);
  - inlines the bibliography (.bbl from a fresh build of paper/main.tex) in place of \\bibliography, so no .bib,
    .bst or BibTeX run is needed; the supplement's citations are all in it (checked);
  - keeps only the generated macros the text uses and strips comments (arXiv publishes the source);
  - sets the journal for the PDF footer ("Preprint submitted to ...") without \\journal, which arXiv's HTML
    rendering would show as a "Journal:" field;
  - copies the figures (PDF, as submitted) to figures/;
  - writes arxiv_source.tar.gz and metadata.txt (title, authors, abstract as plain text, comments, categories).
Run from the repo root (WSL):

    python tools/make_arxiv_package.py --out arxiv
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_submission_source import inline  # noqa: E402

GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
NEWCOMMAND_RE = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{.*\}$")

SUPP_HEADER = r"""
\clearpage
\onecolumn
\phantomsection\pdfbookmark[0]{Supplementary material}{supplementary}
\begin{center}{\Large\bfseries Supplementary material}\end{center}
\vspace{0.5em}
\makeatletter
\setcounter{section}{0}\setcounter{subsection}{0}\setcounter{table}{0}\setcounter{figure}{0}\setcounter{equation}{0}
\gdef\thesection{S\arabic{section}}
\gdef\thetable{S\arabic{table}}
\gdef\thefigure{S\arabic{figure}}
\gdef\theequation{S\arabic{section}.\arabic{equation}}
\gdef\theHsection{supp.\arabic{section}}
\gdef\theHtable{supp.\arabic{table}}
\gdef\theHfigure{supp.\arabic{figure}}
\gdef\theHequation{supp.\arabic{section}.\arabic{equation}}
\makeatother
\setlength{\tabcolsep}{4pt}
"""


README = """# arXiv submission

Built by `tools/make_arxiv_package.py` from commit `{commit}` (the version submitted to Medical Image Analysis),
with the supplementary material appended after the references.

## Upload
- **Files**: `arxiv_source.tar.gz` ({kb} kB: `main.tex` and `figures/`). arXiv compiles it with pdfLaTeX
  (`\\pdfoutput=1` is on line 1); the bibliography is inlined, so no `.bib` or BibTeX run is needed.
- `preview_xetex.pdf` is a local test build of the same source ({pages} pages, no undefined references). arXiv's
  pdfLaTeX build uses different font metrics, so line and page breaks can differ slightly: check arXiv's preview
  (equations, tables, figures, the supplement from "Supplementary material" on) before you submit.

## Form fields
- **Title**: {title}
- **Authors**: {authors}
- **Abstract** ({chars} characters; limit 1920), plain text:

{abstract}

- **Comments**: {pages} pages including supplementary material, {n_fig} figures. Submitted to Medical Image Analysis.
- **Primary category**: eess.IV (Image and Video Processing); **cross-lists**: cs.CV, physics.med-ph.
- **Licence**: arXiv.org perpetual, non-exclusive licence (keeps the copyright free for the journal; a CC licence
  cannot be withdrawn later).
- **Journal reference / DOI**: leave empty now; add them to the arXiv record after publication (no new version needed).
- **MSC / ACM classes**: none.

## Notes
- Elsevier allows posting the preprint on arXiv at any time. After acceptance, check Elsevier's sharing policy before
  replacing it with the accepted manuscript (that version needs the CC BY-NC-ND licence and a link to the DOI).
- A first submission to a category may need an endorsement from an established arXiv author.
- arXiv publishes the source: comments are stripped and only the generated macros the text uses are kept.
"""


def comment_start(line: str) -> int | None:
    """Index of the % that starts a comment (not an escaped \\%), or None."""
    i = 0
    while i < len(line):
        if line[i] == "\\":
            i += 2
            continue
        if line[i] == "%":
            return i
        i += 1
    return None


def strip_comments(tex: str) -> str:
    """Drop whole-line comments; cut trailing ones to a bare % (same TeX meaning: the line end is swallowed)."""
    out = []
    for line in tex.splitlines():
        c = comment_start(line)
        if c is None:
            out.append(line)
        elif line[:c].strip():
            out.append(line[:c] + "%")
    text = "\n".join(out) + "\n"
    return re.sub(r"\n{3,}", "\n\n", text)


def prune_macros(tex: str) -> tuple[str, int, int]:
    """Keep only the generated \\newcommand lines whose macro is used elsewhere in the document."""
    lines = tex.splitlines()
    defs = {i: m.group(1) for i, l in enumerate(lines) if (m := NEWCOMMAND_RE.match(l))}
    body = "\n".join(l for i, l in enumerate(lines) if i not in defs)
    used = set(re.findall(r"\\([A-Za-z]+)", body))
    keep = [l for i, l in enumerate(lines) if i not in defs or defs[i] in used]
    return "\n".join(keep) + "\n", len(defs), sum(1 for n in defs.values() if n in used)


def fresh_bbl(paper: Path, tectonic: str) -> str:
    """Build paper/main.tex with tectonic in a temporary directory and return its .bbl."""
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([tectonic, "-X", "compile", "--keep-intermediates", "--outdir", td, "main.tex"], cwd=paper,
                       check=True, capture_output=True)
        return (Path(td) / "main.bbl").read_text(encoding="utf-8")


def test_build(src: Path, tectonic: str) -> tuple[int, list[str]]:
    """Compile a copy of the package with tectonic (XeTeX, which has no \\pdfoutput) in a clean directory: checks that
    the package is self-contained. Returns the page count and the warnings about undefined references or citations."""
    with tempfile.TemporaryDirectory() as td:
        shutil.copytree(src, td, dirs_exist_ok=True)
        t = Path(td) / "main.tex"
        t.write_text(t.read_text(encoding="utf-8").replace("\\pdfoutput=1\n", "", 1), encoding="utf-8", newline="\n")
        r = subprocess.run([tectonic, "-X", "compile", "main.tex"], cwd=td, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"test build failed:\n{r.stderr[-3000:]}")
        warn = sorted({l for l in r.stderr.splitlines() if re.search(r"undefined|multiply defined", l, re.I)})
        info = subprocess.run([str(Path(tectonic).parent / "pdfinfo"), "main.pdf"], cwd=td, capture_output=True, text=True).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        shutil.copy2(Path(td) / "main.pdf", src.parent / "preview_xetex.pdf")
        return pages, warn


def supplement_body(paper: Path) -> str:
    sup = inline(paper / "supplement.tex", paper)
    body = sup.split("\\maketitle", 1)[1]
    body = body.split("\\bibliographystyle", 1)[0]
    body = body.replace("\\FloatBarrier", "")
    body = re.sub(r"(?m)^\\section\{", "\\\\FloatBarrier\n\\\\section{", body)
    return body.strip("\n") + "\n\\FloatBarrier\n"


def plain_abstract(tex: str) -> str:
    a = tex.split("\\begin{abstract}", 1)[1].split("\\end{abstract}", 1)[0].strip()
    a = a.replace("\\,", " ").replace("\\%", "%").replace("$<$", "<").replace("$p$", "p").replace("--", "\u2013")
    a = re.sub(r"\$([^$]*)\$", r"\1", a)
    a = re.sub(r"<(?=\d)", "< ", a)
    if "\\" in a or "{" in a:
        raise ValueError(f"unconverted LaTeX left in the abstract: {a}")
    return " ".join(a.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="paper")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--out", default="arxiv")
    ap.add_argument("--tectonic", default=str(Path.home() / "miniforge3/envs/tex/bin/tectonic"))
    args = ap.parse_args()
    paper, figs, out = Path(args.paper), Path(args.figures), Path(args.out)
    src = out / "source"
    if out.exists():
        shutil.rmtree(out)
    (src / "figures").mkdir(parents=True)

    tex = inline(paper / "main.tex", paper)
    bbl = fresh_bbl(paper, args.tectonic)
    cited_sup = {k.strip() for g in re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}", (paper / "supplement.tex").read_text(encoding="utf-8"))
                 for k in g.split(",")}
    missing = [k for k in cited_sup if f"{{{k}}}" not in bbl]
    if missing:
        raise SystemExit(f"supplement citations missing from the paper's bibliography: {missing}")
    bib_block = "\\bibliographystyle{elsarticle-harv}\n\\bibliography{refs}"
    assert tex.count(bib_block) == 1
    tex = tex.replace(bib_block, bbl.strip("\n") + "\n" + SUPP_HEADER + supplement_body(paper))
    tex = tex.replace("\\graphicspath{{../figures/}}", "\\graphicspath{{figures/}}")
    # \journal{...} becomes a "Journal:" field in arXiv's HTML (LaTeXML), which reads as if the paper were published
    # there; setting the class's internal macro keeps only the PDF footer "Preprint submitted to ...".
    jm = re.search(r"\\journal\{([^}]*)\}", tex)
    if jm:
        tex = tex.replace(jm.group(0), f"\\makeatletter\\def\\@journal{{{jm.group(1)}}}\\makeatother")
    tex, n_def, n_used = prune_macros(strip_comments(tex))
    tex = "\\pdfoutput=1\n" + tex
    if "\\input{" in tex:
        raise SystemExit("unresolved \\input left")
    if any(ord(c) > 127 for c in tex):
        raise SystemExit("non-ASCII characters in the source (pdfLaTeX)")
    (src / "main.tex").write_text(tex, encoding="utf-8", newline="\n")

    names = list(dict.fromkeys(GRAPHICS_RE.findall(tex)))
    for n in names:
        f = figs / (n if n.endswith(".pdf") else n + ".pdf")
        shutil.copy2(f, src / "figures" / f.name)
    with tarfile.open(out / "arxiv_source.tar.gz", "w:gz") as t:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                t.add(p, arcname=str(p.relative_to(src)))

    # metadata for the arXiv form (abstract: macros expanded from the generated values)
    macros = {k: v["value"] for k, v in json.loads((paper / "generated" / "macros.json").read_text(encoding="utf-8")).items()}
    raw = (paper / "main.tex").read_text(encoding="utf-8").split("\\begin{abstract}", 1)[1].split("\\end{abstract}", 1)[0]
    raw = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: macros.get(m.group(1), m.group(0)), raw)
    abstract = plain_abstract("\\begin{abstract}" + raw + "\\end{abstract}")
    title = re.search(r"\\title\{([^}]*)\}", tex).group(1)
    authors = ", ".join(re.findall(r"\\author(?:\[[^\]]*\])?\{([^}\\]*)", tex))
    pages, warn = test_build(src, args.tectonic)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", str(paper), str(figs)], capture_output=True,
                                text=True).stdout.strip())
    meta = {"title": title, "authors": authors, "abstract": abstract, "abstract_chars": len(abstract),
            "pages_test_build": pages, "test_build_warnings": warn, "figures": names, "macros_kept": n_used,
            "macros_defined": n_def, "commit": commit, "paper_or_figures_dirty": dirty,
            "tarball_bytes": (out / "arxiv_source.tar.gz").stat().st_size}
    (out / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    readme = README.format(title=title, authors=authors, abstract=abstract, chars=len(abstract), pages=pages,
                           n_fig=len(names), commit=commit, kb=meta["tarball_bytes"] // 1024)
    (out / "README_arxiv.md").write_text(readme, encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "abstract"}, indent=1))
    print(f"abstract ({len(abstract)} characters; arXiv limit 1920):\n{abstract}")


if __name__ == "__main__":
    main()
