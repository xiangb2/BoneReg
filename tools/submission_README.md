# Medical Image Analysis submission package

Built by `tools/make_submission_package.py` and `tools/make_submission_docs.js` from the committed paper sources
(checked against the journal's Guide for Authors, read 2026-11-03). Text in red in the .docx files is for the
authors to confirm or complete.

## Files and where they go in the submission system

| File | Submission item | Guide requirement |
|---|---|---|
| `LaTeX_source.zip` (or its contents: `manuscript.tex`, `refs.bib`, `manuscript.bbl`, `Figure_1.pdf` ... `Figure_7.pdf`) | Manuscript source files (LaTeX) | editable source; two-column only for LaTeX; single flat folder, compiles with pdfLaTeX or XeLaTeX |
| `Manuscript.pdf` | Reference PDF (if the system asks for one; it also builds its own) | |
| `Figures/Figure_1.pdf` ... `Figure_7.pdf` | Figure (one item per figure) | separate files, logical names, vector PDF with embedded fonts |
| `Highlights.docx` | Highlights | 3-5 bullets, each <= 85 characters, editable file with "highlights" in the name |
| `Graphical_abstract.tif` (or `.pdf`) | Graphical Abstract | >= 1328 px wide (2047 px), readable at 13 cm, TIFF/PDF; drawn by plotting code, no AI image tool |
| `Supplementary_material.pdf` | Supplementary Material | cited in the text; published as received. Caption: "Supplementary material: paired comparisons for the untracked and lower-noise settings, results at 1 and 3 mm, strata by projected overlap, fragment volume and count, failure detection in all settings, the persistent-model-error study (S5), real-image details, validation of the registration and calibration, the first untracked run, and the oracle ablations on the pre-specified horizon." |
| `Statement_of_Significance.docx` | Statement of Significance | REQUIRED; missing or incomplete answers lead to desk rejection |
| `Cover_letter.docx` | Cover Letter | optional |
| Declaration of interest (.docx from Elsevier's declarations tool) | Declaration of Interest Statement | the tool must always be completed; choose "I have nothing to declare" if that is true; upload the Word file it produces |

## Still to do by the authors

1. Complete Elsevier's declarations tool and upload the resulting .docx.
2. Statement of Significance: Q1-Q3, Q14 and Q16 are answered as the authors confirmed; check Q5 (prior publications; red note).
3. Vitae: not required by the guide (only the Statement of Significance, highlights and graphical abstract are marked required); not included. Provide them if the system or the editor asks.
4. Manuscript: confirm the author name "Michael I. Miga" and the address (2301 Vanderbilt Place, Nashville, TN 37235); confirm the CRediT roles; funding confirmed by the authors: none (the funding sentence in the manuscript stands); confirm that the generative-AI declaration (the only place in the manuscript that describes the AI use) reflects your own review of the work.
5. In the submission system: enter both authors in the same order as the manuscript, ORCIDs, the data statement (data publicly available, with the PENGWIN and DeepFluoro DOIs; code released on acceptance, available to editors and reviewers on request until then), and funding: "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."
6. Do not upload `paper/novelty_statement.txt`: its content is in Statement of Significance Q4 and Q5.
