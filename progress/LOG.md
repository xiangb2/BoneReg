# Progress log

One entry per milestone attempt: date, milestone, what was done, pass/fail evidence (numbers, plots, paths), open issues.

## 2026-10-27 — M0 Environment: PASS
- Runtime: WSL2 Ubuntu 24.04 on local RTX 5070 (12 GB, sm_120); see DECISIONS.md for why WSL and local GPU.
- Main env `x1`: Python 3.11.18, torch 2.14.1+cu130, triton 3.8.0, nanodrr 0.1.7, diffdrr 0.6.1, xvreg 0.1.0 (+ torchio, SimpleITK, nibabel, h5py, pydicom, roma, kornia, monai, scipy, scikit-image, pandas, matplotlib, pyyaml, pytest). Freeze: `progress/env_x1_freeze.txt`.
- nanodrr, xvr sources read; conventions recorded in CLAUDE.md. Key: `Subject(convert_to_mu=False)` accepts attenuation volumes directly (answers brief 4.1).
- Rendered DeepFluoro subject01 (xvr-data volume) at 200×200 on GPU, PA view: `results/m0_benchmark/m0_render_200px.png` (not committed; derived image). Visually a correct pelvis.
- Backend agreement at 200 px, 500 samples: relative L2 (torch vs Triton) = 2.3e-7 (`results/m0_benchmark/meta.json`).
- Throughput (commit 0a062d9, `results/m0_benchmark/benchmark.json`): Triton 200 px / 500 samples: about 5000 fwd img/s and 300 fwd+bwd img/s at batch 1; about 6000 / 1800 img/s at batch 8. Full table in `progress/COMPUTE.md`.
- Not done in M0 (deferred): `deepdrr-env` (needed at M4 for measurement images).
- Data status: xvr-data DeepFluoro downloaded (366 views); PENGWIN downloading; DeepFluoro HDF5 needs a manual download (JHU archive blocks scripted access).

## 2026-10-28 — M1 Data and geometry: PASS
Loaders: `x1nbv/io/deepfluoro_xvr.py` (CT, labels, poses, intrinsics, real images, 2D masks, fiducials), `x1nbv/io/deepfluoro_h5.py` (2D GT landmarks, femur poses, good-FOV flags), `x1nbv/io/pengwin.py`. Frames are documented in the module docstrings and CLAUDE.md. Tests: 14 pass (`tests/test_geometry.py`, `test_deepfluoro_xvr.py`, `test_deepfluoro_h5.py`), including exact agreement with diffdrr's projection and render.

Findings (all from logged runs):
1. diffdrr cameras for xvr-data face away from the volume (diffdrr integrates whole lines, so it never notices). Proper nanodrr camera: `rt_inv = T(c) E R_PA diag(1,1,-1)`.
2. DICOM rows are mirrored relative to a proper camera: real images, 2D masks and landmarks are flipped vertically at load.
3. Principal point is the detector centre (HDF5 K: cx = cy = 767.5, integer-centred); xvr-data's −0.097 mm is a half-pixel artifact.
4. The CT must be rendered half a voxel shifted (A' = A·T(+0.5)); poses and landmarks are mutually exact.

M1(a) landmark reprojection vs HDF5 2D GT (3427 in-FOV landmarks, 362 views): median 0.0009 px, max 0.0032 px (`results/m1_geometry_vs0.5/summary.json`, commit 8fbd80c). The 2D GT landmarks are exact projections of the 3D landmarks under the GT pose, so this checks our pose/intrinsics/flip conventions, not annotation accuracy.

Image-level checks, as-distributed affine (`results/m1_geometry_vs0.0`, commit 94d3070) vs corrected (`results/m1_geometry_vs0.5`, commit 8fbd80c), 362 non-questionable views:
| Metric | As distributed | Corrected (+0.5 voxel) |
|---|---|---|
| Best DRR→real shift, median (du, dv) full-res px | (3.5, 4.0) | (0.0, 0.0) |
| Best shift distance, median / p90 (px) | 5.41 / 6.40 | 0.50 / 1.50 |
| Mask centroid offset distance, median (px) | 3.28 | 0.58 |
| Pelvis-label Dice vs 2D segs, median (5 labels) | 0.975–0.987 | 0.994–0.996 |
| Femur Dice with HDF5 femur poses, median (217) | 0.988 | 0.997 |
| NCC real vs DRR, median (xvr preprocessing) | 0.928 | 0.931 |
Per-subject least-squares 3D shift (as distributed, voxel units): x 0.41–0.52, z 0.54–0.61, y (depth, weakly determined) −0.28–0.62; after correction all |t| ≤ 0.28, median 2D residual 0.21–0.81 px.
- The 4 views xvr flags as questionable are exactly those with large best shifts (6–12 px); our check finds them independently.
- Preprocessing: xvr mode beats −log in 90% of views (median NCC 0.931 vs 0.921) → default (DECISIONS.md).
- Label 7 = lower sacrum confirmed (Dice median 0.994 vs 2D seg channel 7).
- M1(c): overlays for 3 views per subject in `figures/sanity/m1_sNN_vNNN.png` (18 files, not committed). Images are stored rows-flipped; flip back for anatomically upright display.

PENGWIN survey (`results/m1_pengwin_survey`, commit acf2d82): 100 cases, image/label grids identical, spacing 0.66–1.22 mm in-plane and 0.625–1.25 mm slices, orientations LPS 66 / RAS 34. Bodies ≥ 2 cm³ per case: 3–8 (mode 5); 457 moving bodies in total if one anchor per case; minor-fragment volume median 22 cm³ (10th pct 2.6 cm³); 18 of 275 minor fragments < 2 cm³.

Other: `deepdrr-env` installed and imports (rendering untested until M4). Open question for the human before M4: should an uninjured hip bone move relative to the sacral anchor (DECISIONS.md)?

