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

## 2026-10-28 — M2 Multi-body renderer: PASS
Human decision recorded (DECISIONS.md): anchor = main sacral piece + main piece of the least-injured hip; every other piece ≥ 2 cm³ moves; all-bodies-move is an ablation.

Code: `x1nbv/scene/{volume,fragments,cases,carm,fracture_sim}.py`, `x1nbv/render/multibody.py`, `x1nbv/reg/{pose,losses}.py`. Tests: 33 pass (19 new: exact voxelwise decomposition, ring and soft-value rules, body plans, Rodrigues vs roma, pivot parameterization, gmNCC equal to xvr's to 1e-5, multi-body vs single-volume render on an oblique phantom, motion direction of the projected centroid, float64 loss gradient vs FD < 1e-4, Triton vs torch backend).

Gate run `results/m2_multibody` (commit 9f309c0; seed 0): 10 PENGWIN cases (seeded sample, 2–4 moving bodies each) and 6 DeepFluoro specimens (Protocol A: femurs move), 5 views each (PENGWIN: synthetic C-arm at SID 769 mm; DeepFluoro: real GT cameras), 256 px, step = min CT spacing. Derived statistics: `results/m2_multibody/analysis.json` (`experiments/m2_summarize.py`, commit 558aeb9).
| Check | Criterion | Result |
|---|---|---|
| (a) identity: background + bodies vs full render, relative L2 | < 1e-3 | median 2.7e-5, max 9.1e-5 (80 views); full 1436 px max 9.0e-5; 4× finer step max 3.0e-6 |
| (b) random displacements (0–10°, 0–15 mm) vs physically resampled CT, NRMSE | < 1% | median 0.062%, max 0.23% (240 views, 3 draws per case) |
| (b) whole-voxel translations (resampling exact), NRMSE | — | median 0.0068%, max 0.053% (80 views) |
| (c) loss gradient vs central FD, float64 torch, relative error | < 1e-3 | 2.5e-4 to 7.1e-4 (3 PENGWIN cases, 2 views, 64 px) |
| (c) loss gradient vs FD, Triton float32, relative error | < 5% | 0.22% to 0.95%; per-body cosine ≥ 0.99995 (128 px) |
Pass/fail flags in `summary.json`: a, b, c all true.

Motion fidelity, error relative to the motion-induced image change (visible bodies only, signal ≥ 1e-3 of the image):
- whole-voxel moves: median 0.44%, p90 0.96%, max 3.5% (78 of 80 views; the other 2 are DeepFluoro views with the femur outside the detector, motion signal at the noise floor).
- random moves: median 3.0%, max 17%. This residual comes from the trilinear blur of the resampled reference, not from the renderer: for one body per case, a 2× finer reference grid cuts it by a median factor of 3.5 (p90 4.2; 66 view pairs), as expected for O(h²) interpolation error. An unlogged development diagnostic also showed that a 4× finer ray step leaves it unchanged.

Other results:
- PENGWIN body plans for all 100 cases (`results/m2_pengwin_bodies`): 357 moving bodies (1–6 per case, mean 3.57); ablation 457.
- Synthetic SID 769 mm from DeepFluoro GT (`results/m2_carm_geometry`); DeepFluoro rays share no single isocenter (DECISIONS.md).
- Soft-tissue value (median μ 3–5 mm from bone): 0.0197–0.0208 /mm across the 16 cases (`cases.json`).
- All 12 DeepFluoro femurs reach the CT grid edge (`touches_edge`); none of the 29 bodies in the 10 PENGWIN cases do.
- Speed: multi-body render at 256 px, one view, median 1.5 ms vs 0.9 ms for the single full CT.

Issues found and fixed during M2:
- Moved femurs were cut at the CT edge in the resampled reference (DeepFluoro femurs reach the field-of-view boundary): reference grid padded by 40 mm; `Fragment.touches_edge` flags such bodies.
- A full-resolution refined-grid diagnostic exhausted WSL memory (crash, `wsl --shutdown`): `sample_moved` now works in slabs.
- Background jobs detached with `&` died when WSL stopped the idle distro: long jobs now use tracked background sessions (CLAUDE.md).
- `runlog` mis-parsed dirty file names (stripped the leading porcelain space): fixed in 558aeb9. Only affected the `dirty_files` text of `results/m2_multibody/meta.json` ("LAUDE.md" = CLAUDE.md, docs only; code_dirty false).

Open for later milestones: DeepDRR voxel-centre convention (M4); detector field of view ≈ 210 mm at the isocenter, so peripheral fragments can be out of view (M4/M6).

