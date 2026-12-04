# When can multi-fragment 2D/3D registration be trusted?

**Calibrated certification and uncertainty-driven view planning for pelvic fracture fluoroscopy**

Bowen Xiang, Department of Biomedical Engineering, Vanderbilt University

[![arXiv](https://img.shields.io/badge/arXiv-2611.05618-b31b1b.svg)](https://arxiv.org/abs/2611.05618)
&nbsp; Submitted to *Medical Image Analysis*

![Overview: the closed loop, why a tight bound can still be wrong, and what helped on 60 held-out fracture CTs](docs/figures/overview.png)

## The question

In percutaneous fixation of pelvic fractures, the surgeon reduces the displaced fragments and places screws under
fluoroscopy, shot by shot. Registering the pre-operative CT, segmented into its fragments, to the X-ray images can
show where every fragment is in 3D. But such a registration can guide the next step only if the system also knows
**when its result is accurate**, and **which view to acquire** when it is not.

This repository contains the method, the experiments and the paper that study this question in a closed loop.
After every C-arm shot the loop:

1. **registers all fragments to all acquired views**: a tempered maximum-a-posteriori estimate with a
   gradient-correlation loss, rendered by differentiable multi-body ray marching (every fragment is drawn with its own
   moved camera);
2. **bounds each fragment's error**: a sandwich covariance from rendered image derivatives, calibrated by one factor
   on held-out cases, gives a 95% bound on each fragment's mean target registration error (mTRE);
3. **flags** fragments whose estimate is implausible under the pose prior, or ambiguous (a competing optimum at
   least 2 mm away scores almost as well);
4. **certifies** the case when the 95% bound on the worst fragment's error is at most 2 mm and no fragment is
   flagged (*local rule*); the *stable rule* also requires that adding the newest view moved no fragment beyond
   its own bound;
5. otherwise **plans the next view**, here by minimising the worst fragment's predicted error over 361 candidate
   C-arm angles (*minimax*), compared with nine alternatives: A-, D- and E-optimal design, expected information
   gain (full and diagonal Fisher information), an image-gradient heuristic, the clinical protocol, maximal angular
   separation and random views.

The evaluation protocol was fixed before the test data were used (`progress/DECISIONS.md`, `docs/PROJECT_BRIEF.md`).

## Key findings

On simulated fluoroscopy of 60 held-out fracture CTs (PENGWIN), with per-view image uncertainty matched to real
fluoroscopy, and on real fluoroscopy of five cadaver pelves (DeepFluoro):

- **Calibrated bounds are close to nominal for correct registrations**: they covered 91% of fragments registered
  within 5 mm of the truth, but only 83% of all unflagged fragments.
- **The dominant failure is a wrong basin, often with a tight bound**: from the second view on, 14% of fragment
  registrations ended more than 5 mm from the truth, and a third of these had bounds of at most 2 mm. The bound
  reflects the curvature of the objective at the estimate, which can be as sharp in a wrong optimum as at the truth.
- **Evidence across views detects them**: a fragment's shift when a view is added separated these confident failures
  best (AUC 0.94, against 0.81 for the bound itself; exploratory).
- **A stability check makes stopping safer**: requiring that the newest view moved no fragment beyond its bound
  lowered false stops at 2 mm from 23% to 6% of first certificates (all policies; preferred post hoc), at the cost of
  more trajectories left uncertified. Waiting longer did not do this, and thresholds on other signals at equal
  acceptance left 10–15% false.
- **Errors shared by all views weaken both**: with a segmentation error of about 2 mm in the registration model,
  21% of the stable rule's stops were false, against 10% without it (15 cases; exploratory).
- **Planning certifies sooner, not accurate sooner**: minimax certified sooner than the clinical protocol
  (4.20 versus 4.72 shots, Holm p < 0.001), but no criterion reached a true 2 mm error significantly sooner,
  even when registrations were kept in the true basin.
- **Real images**: on real fluoroscopy of intact cadaver pelves, no 2 mm certificate was false.

### Calibration

![True fragment error against the calibrated 95% bound (S1, real images) and coverage by shot](docs/figures/calibration.png)

True fragment mTRE against the calibrated 95% bound for unflagged fragment registrations, on simulated (S1) and
real (S4) images, and the bounds' coverage per shot. Points far above the diagonal are gross failures, mostly wrong
basins: no calibration factor covers them.

### Detecting failures and stopping

![ROC curves of the run-time signals and the outcomes of the first certificate under each stop rule](docs/figures/failure_detection.png)

(a) How well each signal available at run time detects a gross failure (> 5 mm); (b) the same among fragments whose
bound is at most 2 mm, where the bound itself is least useful; (c) the first 2 mm certificate of each of the 840
trajectories (all ten policies) under each stop rule: correct, false or none within five shots.

### Certification and accuracy by shot

![Fraction of cases correctly certified and with a true worst-fragment error of at most 2 mm, by shot](docs/figures/certified_vs_shots.png)

Fraction of cases with a correct certificate under the stable rule (top) and with a true worst-fragment mTRE of at
most 2 mm (bottom) after each shot: S1 (tracked C-arm), S2 (untracked C-arm), S3 (lower image noise) and S4 (real
images, 5 specimens with 4 starting poses each).

## Repository layout

| Path | Contents |
|---|---|
| `x1nbv/` | the library: data loaders (`io`), scenes and the exact multi-body volume decomposition (`scene`), renderer and X-ray simulators (`render`), registration, pose prior and untracked C-arm (`reg`), Jacobians, Fisher information, sandwich covariance and TRE bounds (`fisher`), planner and view-selection policies (`plan`), run provenance (`runlog`) |
| `experiments/` | one script per experiment and analysis (each module docstring says what it computes); `tables.py` and `figures.py` regenerate every number, table and figure of the paper |
| `results/<run>/` | every logged run: `config.yaml` (all arguments), `meta.json` (git commit, dirty flag, seed, start and end time, GPU), its outputs and `summary.json` |
| `paper/` | the manuscript (`main.tex`, Elsevier two-column), supplementary material (`supplement.tex`) and the generated macros and tables (`generated/`); the earlier IEEE TMI version is the git tag `tmi-v1` |
| `configs/splits/pengwin.yaml` | development / calibration / test split of the 100 PENGWIN cases |
| `progress/` | `LOG.md` (what was run and found, by date), `DECISIONS.md` (every design decision with its reason, including the study protocol fixed before the test split was used), `COMPUTE.md` (GPU time) |
| `tools/` | DeepDRR bridge (GPLv3, separate environment, files only), rented-GPU job tools (`cloud/`), packaging of the journal and arXiv sources, README figures |
| `tests/` | unit tests (`pytest`) |
| `docs/` | `PROJECT_BRIEF.md` (the study design as specified before the work started), README figures |

## Environment

Linux or WSL2 with an NVIDIA GPU and CUDA 13 (torch cu130 wheels; tested on an RTX 5070 and an RTX 5090). The pinned
environment is `progress/env_x1_freeze.txt` (Python 3.11, torch 2.14.1, triton 3.8.0, nanodrr 0.1.7, diffdrr 0.6.1).
DeepDRR, used only to validate the registration and the calibration, runs in its own environment
(`progress/env_deepdrr_freeze.txt`). Tests:

```bash
python -m pytest -q
```

## Data

No dataset and no image derived from one is distributed here (sources, licences and checksums: `data/README.md`):

- **PENGWIN** Task 1 pelvic fracture CTs and fragment labels, [Zenodo 10927452](https://zenodo.org/records/10927452);
- **DeepFluoro** cadaver CTs and real fluoroscopy: the preprocessed
  [xvr-data](https://huggingface.co/datasets/eigenvivek/xvr-data) release and the original HDF5 from the
  [JHU Data Archive](https://doi.org/10.7281/T1/IFSXNV/EAN9GH).

Both are for non-commercial research use. The figures in this README contain no image derived from them.

## Reproducing the paper

The studies are long (tens of GPU-hours, see `progress/COMPUTE.md`). Every result folder records the exact
arguments in its `config.yaml`, and `tools/cloud/make_jobs.py` writes the study commands per case. All scripts run as
modules from the repository root (`python -m experiments.<name>`).

1. **Calibration** (calibration split): `experiments/m5_calibration.py` with the arguments in
   `results/m7_calibration/config.yaml`, then `m7_calibration_analysis.py` (calibration factor and ambiguity
   threshold, `results/m7_calibration_analysis`).
2. **Studies** (test split): `m7_study.py` per case for S1–S3, S5 (`--seg-error-mm 2`) and the oracle ablations,
   merged by `m7_merge_runs.py`; real images (S4): `m7_deepfluoro_planning.py`.
3. **Analyses** (minutes, CPU): `m7_analysis.py` (pre-specified endpoints), `m7_robustness.py` (common five-shot
   horizon, false stops), `m7_failure_detection.py`, `m7_stop_rules.py`, `m7_s5_compare.py`, `m7_s5_paired.py`,
   `m7_oracle_compare.py`, `m7_oracle_failure_diagnostic.py`, `m7_certificate_ablation.py`,
   `m7_predictor_comparison.py`, `m7_alpha_scaling.py`, `m7_second_view.py`, `m7_overlap.py`,
   `m7_supplement_analysis.py`, `protocol_record.py`, `m8_deepfluoro_report.py`.
4. **Tables, macros and figures**: `python -m experiments.tables` and `python -m experiments.figures`
   (figures 1 and 2 need `fig1_overview.py`, `fig2_identifiability.py` and `fig_method_assets.py` first);
   README figures: `python tools/make_readme_figures.py`.
5. **Paper**: `cd paper && tectonic -X compile main.tex` (and `supplement.tex`); arXiv source:
   `python tools/make_arxiv_package.py`.

Every number in the paper is a macro generated from a logged result (`paper/generated/`), and every result records
the code version that produced it (`x1nbv.runlog.start_run` / `finish_run`).

## Citation

```bibtex
@article{xiang2026trusted,
  title   = {When can multi-fragment {2D/3D} registration be trusted? {C}alibrated certification and
             uncertainty-driven view planning for pelvic fracture fluoroscopy},
  author  = {Xiang, Bowen},
  journal = {arXiv preprint arXiv:2611.05618},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.05618}
}
```

## Licence and funding

No licence for the code has been added yet. The DeepDRR bridge (`tools/deepdrr_render.py`) imports DeepDRR (GPLv3)
and is never imported by `x1nbv`; data are exchanged through files only.

This work was supported by Vanderbilt University's Innovation Catalyst Fund.
