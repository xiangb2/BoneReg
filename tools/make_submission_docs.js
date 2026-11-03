// Editable submission documents for Medical Image Analysis (Guide for Authors, read 2026-11-03):
// Highlights.docx, Statement_of_Significance.docx (the 18 required questions, copied from the guide),
// Vitae.docx and Cover_letter.docx. Numbers are read from paper/generated/macros.json so they match the paper.
// Text in red marks what only the authors can confirm. Run in WSL from the repo root:
//   NODE_PATH=~/docxgen/node_modules node tools/make_submission_docs.js submission
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, LevelFormat,
} = require("docx");

const outDir = process.argv[2] || "submission";
fs.mkdirSync(outDir, { recursive: true });
const macros = JSON.parse(fs.readFileSync("paper/generated/macros.json", "utf8"));
const M = (k) => {
  if (!(k in macros)) throw new Error("missing macro " + k);
  return macros[k].value.replace(/\\%/g, "%").replace(/\$<\$/g, "< ").replace(/--/g, "–").replace(/\\,/g, " ");
};

const FONT = "Arial";
const styles = {
  default: { document: { run: { font: FONT, size: 22 } } },
  paragraphStyles: [
    { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 32, bold: true },
      paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 280, after: 100 }, keepNext: true, outlineLevel: 0 } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 22, bold: true }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
  ],
};
const numbering = { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
  alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] };

// [text] -> TextRun; strings starting with "!!" are author placeholders (red, bold)
function runs(parts) {
  return (Array.isArray(parts) ? parts : [parts]).map((p) =>
    p.startsWith("!!") ? new TextRun({ text: p.slice(2), bold: true, color: "C00000" }) : new TextRun(p));
}
const P = (parts, opts = {}) => new Paragraph({ children: runs(parts), spacing: { after: 120 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const TITLE = (t) => new Paragraph({ style: "Title", children: [new TextRun(t)] });
const BUL = (parts) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(parts), spacing: { after: 80 } });

async function save(name, children) {
  const doc = new Document({ styles, numbering, sections: [{ properties: { page: { size: { width: 11906, height: 16838 },
    margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } }, children }] });
  fs.writeFileSync(path.join(outDir, name), await Packer.toBuffer(doc));
  console.log("wrote", path.join(outDir, name));
}

const TITLE_TEXT = "When can multi-fragment 2D/3D registration be trusted? Calibrated certification and uncertainty-driven view planning for pelvic fracture fluoroscopy";

async function main() {
  // ---------------------------------------------------------------- Highlights
  const hl = fs.readFileSync("paper/highlights.txt", "utf8").split("\n").filter((l) => l.startsWith("- ")).map((l) => l.slice(2).trim());
  if (hl.length < 3 || hl.length > 5) throw new Error("highlights: need 3 to 5");
  for (const h of hl) if (h.length > 85) throw new Error("highlight longer than 85 characters: " + h);
  await save("Highlights.docx", [TITLE("Highlights"), ...hl.map((h) => BUL(h))]);

  // ---------------------------------------------------------------- Statement of Significance
  const qa = [
    ["Question 1", "Peer-Review: Has this paper been previously submitted to this journal or to another journal? If yes, please provide the journal name and a detailed explanation of what has been done to improve the prior submission to justifying re-submission to MedIA. (300 words maximum). Please note that re-submission to MedIA of papers previously rejected by MedIA is not permitted.",
      [["No. This manuscript has not been submitted to Medical Image Analysis or to any other journal before. ", "!![Authors: confirm. If a version was submitted elsewhere, name the journal and describe the changes.]"]]],
    ["Question 2", "Has a version of the paper previously been published as a peer-reviewed paper (e.g. conference)? If yes, please upload the article as an attachment on the previous page and briefly outline here the improvements over that article. Please also confirm that the improvements are explicitly mentioned in the introduction. (300 words maximum)",
      [["No. No part of this work has been published as a peer-reviewed paper (conference or journal). ", "!![Authors: confirm.]"]]],
    ["Question 3", "Please provide 3 to 5 Associate Editors of this journal whom you consider best suited to judge the contributions of your manuscript, together with your rationale for each selection (https://www.sciencedirect.com/journal/medical-image-analysis/about/editorial-board). Please note that each nominee should be based in countries different from the authors. Please DO NOT select any names with whom any of the listed authors have a conflict of interest, i.e., prior professional collaborations, such as co-authoring publications. If you select an Associate Editor who has previously collaborated with a listed author, please explain why no conflict of interest exists. Please DO NOT propose Executive Committee or Senior Editor names.",
      [["The authors are based in the USA; all nominees are Associate Editors based elsewhere. ", "!![Authors: check that neither author has co-authored with any nominee; replace any who has.]"],
       ["1. Yoshinobu Sato (Nara Institute of Science and Technology, Japan): intensity-based 2D/3D registration and statistical modelling of the pelvis and hip for computer-assisted orthopaedic surgery, the core technique and anatomy of this paper."],
       ["2. Leo Joskowicz (The Hebrew University of Jerusalem, Israel): computer-aided orthopaedic surgery and fluoroscopy-based navigation, including fracture reduction, and uncertainty in medical image analysis."],
       ["3. Jocelyne Troccaz (TIMC laboratory, Grenoble, France): computer-assisted medical interventions, intra-operative registration and navigation, the clinical setting of the sequential C-arm loop."],
       ["4. Mauricio Reyes (University of Bern, Switzerland): uncertainty estimation, quality control and failure detection in medical image analysis, which matches the paper's certificate and its failure analysis."],
       ["5. Stéphane Cotin (Inria, France): image-guided interventions and intra-operative registration with physical models."]]],
    ["Question 4", "Novelty: To help the editors understand your intended contribution to the literature, please state clearly (in 1-2 sentences) the methodological innovation that is contained within your paper. (300 words maximum)",
      [["We introduce a run-time certificate for intensity-based multi-fragment 2D/3D registration (per-fragment error bounds from the calibrated sandwich covariance of a tempered maximum-a-posteriori estimator, computed from rendered image derivatives, with flags for implausible and ambiguous fragments and a check of stability across views) and use it to measure when such registrations can be trusted: we show that the dominant failures are confident wrong basins and which run-time evidence detects them. On the calibrated posterior we plan C-arm views sequentially with a worst-fragment criterion and compare nine alternatives in an evaluation fixed before the test data were used."]]],
    ["Question 5", "How is this work different from prior publications of any of the listed authors? Please list at least one published article (full reference) by any listed authors and briefly note the difference between your effort and that paper. If there is no such publication, please state so. (300 words maximum)",
      [["Xiang, B., Heiselman, J.S., Miga, M.I., 2025. Comprehensive mixed reality surgical navigation system for liver surgery. J. Med. Imaging 12(5), 055001. https://doi.org/10.1117/1.JMI.12.5.055001. That work builds a head-mounted mixed-reality navigation system for soft-tissue liver surgery with surface-based registration; the present paper concerns intensity-based 2D/3D registration of several rigid bone fragments to fluoroscopy, its calibrated error bounds and failure detection, and the choice of C-arm views. It shares no method, data or result."],
       ["Xiang, B., Heiselman, J.S., Richey, W.L., D'Angelica, M.I., Wei, A.C., Kingham, T.P., Servin, F., Pereira, K., Geevarghese, S.K., Jarnagin, W.R., Miga, M.I., 2024. Comparison study of intraoperative surface acquisition methods on registration accuracy for soft-tissue surgical navigation. J. Med. Imaging 11(2), 025001. https://doi.org/10.1117/1.JMI.11.2.025001. It compares intra-operative surface acquisition for liver registration; no overlap with this paper."],
       ["Heiselman, J.S., Jarnagin, W.R., Miga, M.I., 2022. Registration uncertainty in deforming organs: a novel approach for ensuring navigational confidence during image-guided procedures. Proc. SPIE 12034, 120340Z. https://doi.org/10.1117/12.2612938. It derives uncertainty metrics for sparse-data elastic liver registration and evaluates by ROC analysis how well they flag large errors; it is cited in Related work. The present paper addresses rigid multi-fragment 2D/3D registration, where the failures are wrong basins of an intensity objective, and evaluates detection signals and stop rules across a sequence of views. ",
        "!![Authors: confirm or replace with the publication you consider closest.]"]]],
    ["Question 6", "Please list 3-5 published papers that you believe are the efforts closest to your work, briefly noting the difference between your effort and each paper if possible. List the papers including title; DOI; first author name and last author name; journal name; and year of publication. (300 words maximum)",
      [["1. Fracture reduction planning and guidance in orthopaedic trauma surgery via multi-body image registration; doi:10.1016/j.media.2020.101917; R. Han ... J.H. Siewerdsen; Medical Image Analysis; 2021. Multi-body registration of pelvic fracture fragments from fixed views; no calibrated per-fragment bounds, certification or view planning."],
       ["2. Pose estimation of periacetabular osteotomy fragments with intraoperative X-ray navigation; doi:10.1109/TBME.2019.2915165; R.B. Grupp ... R.H. Taylor; IEEE Transactions on Biomedical Engineering; 2020. Intensity-based fragment pose estimation from fluoroscopy; reports accuracy but no run-time error bound or stop decision."],
       ["3. Robot-assisted reduction of the ankle joint via multi-body 3D-2D image registration; doi:10.1109/TMRB.2024.3464095; R.C. Vijayan ... A. Uneri; IEEE Transactions on Medical Robotics and Bionics; 2024. Multi-body 3D-2D registration with an image-gradient view heuristic, which we evaluate as a baseline; no uncertainty-driven planning or certificate."],
       ["4. PolyPose: Deformable 2D/3D registration via polyrigid transformations; doi:10.52202/085713-2026; V. Gopalakrishnan ... P. Golland; Advances in Neural Information Processing Systems; 2025. Polyrigid registration from few views; we compare with its view pairs; it does not certify or plan views."],
       ["5. Fully automated 2D-3D registration and verification; doi:10.1016/j.media.2015.08.005; A. Varnavas ... G. Penney; Medical Image Analysis; 2015. Verifies single-object registrations by agreement between vertebrae; we evaluate cross-view consistency of every fragment as a stop rule, against controls."]]],
    ["Question 7", "Is the proposed method significantly better than the state of the art? If so, briefly describe how the gains were quantified and verified (metrics, datasets, baselines, and statistical tests).",
      [[`Partly, and we report the negative results as such. On ${M("SOneCases")} held-out PENGWIN fracture CTs with simulated fluoroscopy whose per-view uncertainty is matched to real images, minimax planning certified the case sooner than the clinical protocol under the bound and flags (${M("HzSOneMinimaxCert")} versus ${M("HzSOneFixedCert")} shots, paired Wilcoxon signed-rank test, Holm-adjusted p ${M("HzSOneDiffCertFixedHolm")}; case-bootstrap confidence intervals), and on real cadaver fluoroscopy (DeepFluoro) it certified sooner than random views on ${M("RealSpecRandomFewer")} of ${M("RealSpecN")} specimens. The stability check lowered false stops at 2 mm from ${M("SrSOneLocalFalsePct")} to ${M("SrSOneStableFalsePct")} of first certificates (exploratory, with controls for stopping later and for other signals at equal acceptance; exact binomial and case-bootstrap intervals). However, no view-selection criterion reached the pre-specified primary endpoint (a true worst-fragment error of 2 mm) significantly sooner than the protocol, and A- and D-optimal design and information gain with full Fisher blocks did as well as minimax. Baselines: A-, D- and E-optimal design, expected information gain (full and diagonal Fisher information), an image-gradient heuristic, the clinical protocol, maximal angular separation, random views, and the view pairs of PolyPose.`]]],
    ["Question 8", "Please state whether your method operates on full-resolution, full–field-of-view images or not. For example, histology methods may use entire whole-slide images or tiled patches and MRI analyses may be volumetric (3D) or slice-based (2D). If input is not based on full-resolution, full–field-of-view images, please provide scientific justification.",
      [["The method uses the full CT volume and the full field of view of every fluoroscopy image (a 1436 x 1436 detector, 210 mm at the isocentre). Simulated images are rendered at full detector resolution and area-averaged to the registration's working resolution; registration runs coarse to fine at 32, 64 and 128 pixels (1.6 mm pixels at the isocentre at the finest level). Justification: intensity-based 2D/3D registration conventionally works at reduced image resolution; under per-view uncertainty matched to real fluoroscopy the error is dominated by image noise and model mismatch, not pixel size (median errors of correctly registered fragments are well below a pixel), and the error covariance and the 361 candidate predictions per shot are computed at the same resolution, which keeps a decision at about a minute on one GPU."]]],
    ["Question 9", "Please confirm that the manuscript includes figures showing findings across the full spatial extent of the input, e.g., findings derived from 3D MRIs need to be shown from at least two orthogonal planes (e.g., axial and coronal).",
      [["Yes. The findings are 3D rigid poses of bone fragments and their errors (mean target registration error over each fragment's surface). Figs. 1 and 2 show the full segmented pelvic CT in 3D and full-field projections with the estimated fragments, and the result figures report errors and bounds for every fragment of every case."]]],
    ["Question 10", "Please confirm that any information about novelty (i.e., Questions 4 to 7) is explicitly described in the manuscript",
      [["Yes. The contributions are listed in the Introduction, related and closest work is discussed in Section 2, and the comparisons, statistical tests and negative results are reported in Sections 5 and 6 and Appendix B."]]],
    ["Question 11", "Reproducibility: How did you ensure reproducibility of your findings? If this work relies on machine learning, ○ Did you test your method on multiple data sets of which at least one is publicly available? If not, please justify ○ Did you apply stratified cross-validation or test on external data sets? If not, please justify. ○ How did you ensure that there was no data leakage between training and testing data? For example, with respect to cross-validation, was the data of a subject confined to one-fold?",
      [["The method involves no trained network. Its two fitted quantities (the calibration factor and the ambiguity threshold) were fitted on 30 calibration cases; all design choices used 10 development cases; the 60 test cases were untouched until the study protocol was committed (the protocol record with commit times is in Appendix A). The split is by case, so no CT contributes to more than one set. Both data sets are public (PENGWIN and DeepFluoro). On real images the calibration factor was fitted leave-one-specimen-out. Every experiment ran from version-controlled code with a logged configuration, commit and seeds, every number in the paper is generated from these logs, and one test case was re-run on a second GPU type to check reproducibility (Section 5.8)."]]],
    ["Question 12", "For each data set, specify if they are publicly available, the sample size, and if all samples of the data set were used. If they were not all used, please describe selection criteria. Please number of samples used for training and testing (unless cross-validated is performed).",
      [["PENGWIN Task 1 (public, Zenodo): 100 pelvic fracture CTs, all used: 10 development, 30 calibration, 60 test. Study S1 used all 60 test cases; S2, S3 and S5 the first 15 test cases; the oracle ablations the first 30."],
       ["DeepFluoro (public, Johns Hopkins Research Data Repository): six cadaveric specimens with 366 fluoroscopy images. Four views flagged as questionable ground truth in the converted release were excluded. All six specimens entered the leave-one-specimen-out calibration (57 sets of 2–3 views); five entered the planning study (specimen 03 was excluded because all its views lie within 10 degrees of each other, leaving no choice to plan)."]]],
    ["Question 13", "What are potential biases in the data and how are those biases accounted for in the analysis?",
      [["The fracture displacements are synthetic (one random rigid displacement per fragment, up to 10 degrees and 15 mm), so complete lateral compression injuries are not represented; the fluoroscopy is simulated, with per-view uncertainty matched to real residuals but independent between views; segmentation was exact except in a stress test with a persistent segmentation error (S5); the real images are of intact cadaver pelves without fractures or instruments; PENGWIN reflects the case mix and scanners of its source institutions. We account for these by calibrating on held-out data, by sensitivity settings (untracked C-arm, lower noise, persistent model error), by validating the noise model against real DeepFluoro residuals, by reporting case-bootstrap intervals, and by stating each limitation in the Discussion."]]],
    ["Question 14", "Is the data and code publicly available? If not, please justify.",
      [["The data are public (PENGWIN and DeepFluoro, cited with persistent identifiers). The code, configurations and logged results that regenerate every number, table and figure will be released publicly upon publication; ", "!![Authors: decide whether to release the code now or provide it to the reviewers on request, and add the repository link if available.]"]]],
    ["Question 15", "Please confirm that any information about reproducibility (i.e., Questions 9 to 12) is explicitly described in the manuscript",
      [["Yes: Section 4 (data, splits, simulation, settings, endpoints and analysis, implementation), Appendix A (protocol record and deviations), Appendix C (configuration) and the Data and code availability statement."]]],
    ["Question 16", "Other: Has the manuscript been written with the help of a Large Language Model (such as ChatGPT)? If yes, please specify which ones was used, how it was used, and how you ensured the scientific integrity of the writing (including that the citations provided by the model are correct). Please confirm that this information is included in the manuscript.",
      [["Yes. Claude (Anthropic; model Claude Opus 5.5, used through Claude Code) was used to write the research software and the analysis and plotting code, and to draft and edit the text. Scientific integrity: every number, table and data figure is generated by version-controlled scripts from the logged experiment runs and inserted through generated macros rather than typed; every reference was checked against its original source and DOI; ",
        "!![the authors reviewed the methods, results and text and take full responsibility; authors: confirm this describes your review.]",
        " This is stated in the manuscript (Section 4.8, the caption of Fig. 1, and the declaration of generative AI use before the references)."]]],
    ["Question 17", "Please confirm that the submission does not include any patient identifying information",
      [["Confirmed. The CTs are de-identified public data (PENGWIN) and cadaver data (DeepFluoro); the figures show renderings and simulated projections only, with no names, dates or identifiers."]]],
    ["Question 18", "Please enter any additional comments you would like to send to the publication office. These comments will not appear directly in your submission.",
      [["None."]]],
  ];
  const ss = [TITLE("Statement of Significance"), P(["Manuscript: " + TITLE_TEXT]),
    P(["Authors: Bowen Xiang, Michael I. Miga (Department of Biomedical Engineering, Vanderbilt University, Nashville, TN, USA)"])];
  for (const [q, text, answers] of qa) {
    ss.push(H1(q), P(text), H2("Answer"));
    for (const a of answers) ss.push(P(a));
  }
  await save("Statement_of_Significance.docx", ss);

  // ---------------------------------------------------------------- Vitae
  await save("Vitae.docx", [TITLE("Vitae"),
    H1("Bowen Xiang"),
    P(["Bowen Xiang is a postdoctoral researcher in the Department of Biomedical Engineering at Vanderbilt University, Nashville, TN, USA, working with Michael I. Miga. He received the B.S. degree in biomedical engineering from the University of Virginia in 2020 and the Ph.D. degree in biomedical engineering from Vanderbilt University in 2025. His research interests include image-guided surgery, surgical navigation, mixed reality and 2D/3D registration. ",
      "!![Author: verify and edit; at most 100 words.]"]),
    H1("Michael I. Miga"),
    P(["Michael I. Miga is the Harvie Branscomb Professor of Biomedical Engineering at Vanderbilt University, Nashville, TN, USA, and directs the Vanderbilt Institute for Surgery and Engineering. ",
      "!![Author: complete (degrees, research focus, other appointments); at most 100 words.]"])]);

  // ---------------------------------------------------------------- Cover letter
  await save("Cover_letter.docx", [
    P(["!![Date]"]),
    P(["Professor Nicholas Ayache and Professor James Duncan"]), P(["Co-Editors-in-Chief, Medical Image Analysis"]),
    P(["Dear Professor Ayache and Professor Duncan,"]),
    P([`Please consider our manuscript “${TITLE_TEXT}” for publication in Medical Image Analysis as a full-length article.`]),
    P(["Intensity-based 2D/3D registration can locate every fragment of a pelvic fracture in intra-operative fluoroscopy, but it can guide surgery only if the system knows when its result is accurate. We study this question in a closed loop that, after each C-arm shot, registers all fragments, bounds each fragment's error with a calibrated covariance computed from rendered image derivatives, flags implausible and ambiguous fragments, and either stops or plans the next view."]),
    P([`On ${M("SOneCases")} held-out fracture CTs with image uncertainty matched to real fluoroscopy, the calibrated bounds came close to nominal coverage for correctly registered fragments, but ${M("FdSOneGross")} of fragment registrations from the second view on failed by more than 5 mm, ${M("FdSOneConfPct")} of them with bounds of at most 2 mm. A fragment's shift when a view was added was the strongest run-time sign of such failures, and requiring stability lowered false stops from ${M("SrSOneLocalFalsePct")} to ${M("SrSOneStableFalsePct")}. View planning certified sooner than the clinical protocol, but no criterion reached the pre-specified accuracy endpoint significantly sooner; we report these negative results, the pre-specified analysis and all protocol deviations alongside the positive ones.`]),
    P(["We believe the work fits the journal's scope in image-guided intervention and registration, and that its message, when a multi-fragment registration can be trusted and which evidence reveals a confident failure, is of interest to the journal's readers beyond orthopaedics."]),
    P(["The manuscript is original, has not been published and is not under consideration elsewhere, and both authors approved its submission. The authors have no competing interests to declare. Both data sets are public; the code will be released upon publication. The use of generative AI is declared in the manuscript and in the Statement of Significance, which also lists our suggested Associate Editors. ",
      "!![Authors: confirm each statement.]"]),
    P(["Sincerely,"]), P(["Bowen Xiang (corresponding author)"]),
    P(["Department of Biomedical Engineering, Vanderbilt University, 2301 Vanderbilt Place, Nashville, TN 37235, USA"]),
    P(["bowen.xiang@vanderbilt.edu"]),
  ]);
}
main().catch((e) => { console.error(e); process.exit(1); });
