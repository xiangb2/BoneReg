# When can multi-fragment 2D/3D registration be trusted?

Project X1 ("Where to Shoot Next"): calibrated certification and uncertainty-driven sequential C-arm view planning
for multi-fragment 2D/3D registration of pelvic fractures. After every fluoroscopy shot, all fragments of a
segmented CT are registered to all acquired views (tempered MAP, gradient-correlation loss, differentiable ray
marching); a sandwich covariance from rendered derivatives, calibrated on held-out cases, bounds each fragment's
target registration error; flags mark implausible or ambiguous fragments and a stability check requires that the
newest view moved no fragment beyond its bound. The case is certified when every bound is below a threshold and no
check fails, otherwise the next view is chosen to minimise the worst fragment's predicted error. The study measures
when such a certificate can be trusted (wrong-basin registrations, run-time failure detection, false stops).

The paper is in `paper/`: `main.tex` (Medical Image Analysis, Elsevier two-column), `supplement.tex`
(supplementary material), `highlights.txt`, `novelty_statement.txt`, graphical abstract `figures/graphical_abstract.*`;
the earlier IEEE TMI version is git tag `tmi-v1`. Every number in it is a macro generated from a logged result
(`paper/generated/`, written by `experiments/tables.py`).

## Layout

| Path | Contents |
|---|---|
| `x1nbv/` | library: data loaders (`io`), scenes and exact multi-body volume decomposition (`scene`), renderer and X-ray simulators (`render`), registration, pose prior, untracked C-arm (`reg`), Jacobians, Fisher information, sandwich covariance, TRE bounds (`fisher`), planner and policies (`plan`), run provenance (`runlog`) |
| `experiments/` | one script per experiment and analysis (module docstrings say what each computes); `tables.py`, `figures.py` regenerate the paper's tables, macros and figures |
| `results/<run>/` | every logged run: `config.yaml` (all arguments), `meta.json` (git commit, dirty flag, seed, start and end time, GPU), outputs and `summary.json` |
| `configs/splits/pengwin.yaml` | development / calibration / test split of the 100 PENGWIN cases |
| `progress/` | `LOG.md` (what was run and found, by date), `DECISIONS.md` (every design decision with its reason, incl. the study protocol fixed before the test split was used), `COMPUTE.md` |
| `tools/` | DeepDRR bridge (GPLv3, separate environment, files only), rented-GPU job tools (`cloud/`) |
| `tests/` | unit tests (`pytest`) |
| `docs/PROJECT_BRIEF.md` | the study design as specified before the work started |

## Environment

Linux or WSL2, an NVIDIA GPU with CUDA 13 (torch cu130 wheels; tested on RTX 5070 and RTX 5090). The pinned
environment is `progress/env_x1_freeze.txt` (Python 3.11, torch 2.14.1, triton 3.8.0, nanodrr 0.1.7, diffdrr
0.6.1); DeepDRR (validation only) runs in its own environment (`progress/env_deepdrr_freeze.txt`). Tests:

```bash
python -m pytest -q
```

## Data

No data or derived image is distributed (see `data/README.md` for sources, licences and checksums):
PENGWIN Task 1 CTs and fragment labels (Zenodo 10927452) and DeepFluoro (xvr-data on HuggingFace and the
original HDF5 from the JHU Data Archive). Both are for non-commercial research use.

## Reproducing the paper

The studies are long (tens of GPU-hours; `progress/COMPUTE.md`); every result folder records the exact
command arguments in its `config.yaml`, and `tools/cloud/make_jobs.py` writes the study commands per case.

1. Calibration (calibration split): `experiments/m5_calibration.py` with the arguments in
   `results/m7_calibration/config.yaml`, then `experiments/m7_calibration_analysis.py` (calibration factor and
   ambiguity threshold, `results/m7_calibration_analysis`).
2. Studies (test split): `experiments/m7_study.py` per case (S1-S3, oracle ablations), merged by
   `experiments/m7_merge_runs.py`; real images: `experiments/m7_deepfluoro_planning.py` (S4).
3. Analyses (minutes, CPU): `m7_analysis.py` (pre-specified endpoints), `m7_robustness.py` (common five-shot
   horizon, false stops, correct certification), `m7_oracle_compare.py`, `m7_prediction_check.py`,
   `m7_oracle_failure_diagnostic.py`, `m7_supplement_analysis.py`, `m7_overlap.py`, `m7_second_view.py`,
   `m7_predictor_comparison.py`, `m7_certificate_ablation.py`, `protocol_record.py`, `m8_deepfluoro_report.py`.
4. Tables, macros and figures: `python -m experiments.tables` and `python -m experiments.figures`.
5. Paper: `cd paper && tectonic -X compile main.tex` (and `supplement.tex`).

All scripts run as modules from the repository root (`python -m experiments.<name>`); each writes its outputs
with `x1nbv.runlog.start_run` / `finish_run`, so a result can always be traced to the code version that made it.

## Licence notes

The DeepDRR bridge (`tools/deepdrr_render.py`) imports DeepDRR (GPLv3) and is never imported by `x1nbv`; data
are exchanged through files only.
