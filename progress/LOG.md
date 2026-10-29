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

## 2026-10-28 — M3 Jacobians, Fisher information, covariance prediction: PASS on the brief's criteria (two stricter checks I added each failed once in a logged run; a diagnostic and a confirmation run explain both)
Code: `x1nbv/fisher/{jacobian,fisher,tre}.py`, `x1nbv/scene/targets.py`, `x1nbv/reg/register.py`; `reg/losses.py` (standardized gmNCC, NCC, noise-aware y-side variance), `render/multibody.py` (detector supersampling), `scene/fragments.restrict_plan`. Tests: 62 pass (28 new: msTRE sampling error vs simulation; closed-form NCC/gmNCC Hessians vs autodiff to 1e-9, standardization Jacobian, profiled information = gain/offset Schur complement, NCC sandwich = CRB, Schur invariances, autocorrelation area, box filters, noise-aware down-weighting; FD vs jacrev < 1e-5 at tiny steps and < 5% at the brief's; gradient volumes vs FD; camera Jacobian; one-view depth null; TRE propagation vs sampling; surface targets; Newton vs L-BFGS; supersampling = area average; restrict_plan).

Method decisions taken in M3 (DECISIONS.md): gmNCC on globally standardized images; 2×2 detector supersampling; FD as the production Jacobian; noise-aware linearization of the NCC-family loss; gate thresholds fixed before the logged runs.

Gate runs (seed 0 unless stated): `results/m3_fisher_checks` (commit 1b2ea83; 10 PENGWIN cases, synthetic C-arm AP + LAO 30; 6 DeepFluoro specimens, Protocol A, real GT frontal view + the real view closest to 30° from it) and `results/m3_monte_carlo` (commit 1b2ea83), `results/m3_monte_carlo_ext` (commit d0b3ce8), `results/m3_depth_diagnostic` (commit d0b3ce8), `results/m3_mc_uncertainty` and `results/m3_monte_carlo_confirm` (commit 38225ee).

| Check | Criterion | Result |
|---|---|---|
| (a) FD (1e-3 rad, 0.1 mm, float64) vs jacrev, 48 px, relative Frobenius | < 5% | median 2.5%, max 3.8% (16 cases); per body max 6.0%; Triton float32 FD at the same steps: max 3.8% too; tiny steps (1e-6 rad, 1e-5 mm) max 0.17% |
| (a) gradient volumes vs FD, per-column cosine, 128 px | > 0.9 on non-null columns | min 0.921, median 0.994 (473 columns); 256 px min 0.943; 19 near-null columns (< 5% of the strongest) reported apart |
| (b) closed-form Gauss-Newton Hessian vs FD Hessian of the loss, 64 px | < 5% | gmNCC median 0.34%, max 0.96%; NCC median 0.25%, max 0.74%; generalized eigenvalues 0.87–1.09 (gmNCC), 0.92–1.06 (NCC); at 3× larger FD steps max 4.2% (FD truncation) |
| (c) Monte Carlo, predicted vs empirical covariance, 5% noise, 200 draws | trace ratio and every body's msTRE ratio in [0.8, 1.2] | trace 0.951–0.995 (3 cases, gmNCC noise-aware and NCC vs CRB); per body 15 of 16 in range; pengwin002 right_hip:21 0.792 (gmNCC), 1.012 in the 1000-draw confirmation (details below) |
| (d) runtime per candidate view, 128 px (2×2 rays) | logged | render 0.75 ms, FD Jacobian (all bodies) 3.6 ms (max 6.5), gmNCC Hessian 4.6 ms (max 5.8): about 9 ms per view; 256 px about 30 ms |
| (e) one frontal view, translation information of each visible body | ratio < 1e-2, weakest direction within 10° of the ray | 38 bodies, gmNCC Hessian: ratio median 8.8e-4, max 3.6e-3; angle median 1.0°, max 6.3° (profiled Gaussian: max 4.6e-3, 6.0°) (the weakest direction follows the ray through the body, not the central axis: median 5.7° from it) |
| (e, added) second view 20–40° away raises the weakest eigenvalue | ≥ 10× | **failed**: 35 of 37 bodies (all 28 PENGWIN ≥ 40×); DeepFluoro 04 femur L 5.8× (gmNCC) / 2.9× (profiled), 05 femur L 5.4× / 5.7× |
Flags: `m3_fisher_checks/summary.json` a, b true; e false (added part). `m3_monte_carlo`: c_gmncc_noise_aware true, c_ncc_crb true. `m3_monte_carlo_ext`: c_gmncc_noise_aware **false**, c_ncc_crb true. `m3_monte_carlo_confirm`: c_gmncc_noise_aware true (NCC not run).

(e) diagnostic (`results/m3_depth_diagnostic`): the two femurs are mostly off DeepFluoro's detector in the second view (10.8% and 3.8% of their projected signal on it). The same view pairs on a detector twice as wide give ≥ 24.6× for all 10 eligible femurs. With full fields of view, a second view rotated 30° about the S-I axis gives femur gains of median 77–87× and about L-R median 19–33× (min 9.7×): the femurs are elongated along S-I, so the axis of the added view matters. PENGWIN: LAO 30 median 154× vs cranial 30 median 92×.

(c) Monte Carlo: 3 PENGWIN cases, views AP + LAO 30 + cranial 30, 128 px, float64 registrations from the truth. pengwin004 (4 bodies, `m3_monte_carlo`), pengwin002 (2 of 4 bodies move) and pengwin008 (2 of 3) (`m3_monte_carlo_ext`, out-of-view bodies held static; DECISIONS amendment). 200 draws at 5% noise:

| Prediction (5% noise) | Trace ratio (004, 002, 008) | Per-body msTRE ratio | Flag |
|---|---|---|---|
| gmNCC, noise-aware sandwich | 0.995, 0.960, 0.976 | 7 of 8 bodies 0.976–1.051; **pengwin002 right_hip:21 0.792** | 004 pass; ext **fail** |
| NCC vs profiled CRB | 0.951, 0.970, 0.964 | 0.861–0.990 | pass |

Sampling errors (`results/m3_mc_uncertainty`, commit 38225ee; per-draw msTRE rebuilt from the saved poses, reproduces the logged values to 1e-14): standard error of a 200-draw ratio 0.05–0.07. The 7 passing gmNCC bodies are within 0.71 SE of 1; right_hip:21 is at z = −4.2 (bootstrap 95% interval 0.70–0.89), more than sampling alone explains. Convergence is not the cause: every draw stopped on the step rule (largest final gradient 4.0e-6), and Newton matched L-BFGS to 0.18% on draw 0. The deficit sits in the body's A-P translation (its weakest direction); the same body at 2/10/20% noise (fresh draws, 100 each) gives 1.07, 1.07, 0.98. Of all 40 ratios for the predictions used (gmNCC noise-aware at every level, NCC vs CRB), 4 are more than 2 SE from 1, all below: this body and three at z −2.1 to −2.7 (ratios 0.84–0.86).

Confirmation (`results/m3_monte_carlo_confirm`, commit 38225ee; rule fixed in DECISIONS before the run): pengwin002, gmNCC, 5% noise, 1000 fresh draws (`--seed 1`), same surface targets. right_hip:21 msTRE ratio 1.012 (model SE 0.029, z = 0.41), sacrum:2 1.044 (z = 1.35), trace ratio 1.016, max |mean / std| 0.04. The rule is met: the noise-aware prediction holds for this body, and the 200-draw value was an extreme set of draws (the two runs differ only in the noise seed; in the 1000-draw run the per-draw spread matches the Gaussian prediction, se 0.0294 vs 0.0294). On the same draws the plain sandwich gives right_hip:21 0.885 (z = −3.9): the noise-aware correction matters at 5% too. gmNCC vs CRB: trace 2.58.

Other noise levels, gmNCC noise-aware (100 draws): trace 0.980–1.014 (2%), 0.945–1.031 (10%), 0.985–1.080 (20%); per-body msTRE 0.84–1.21. Plain sandwich (linearized at the noise-free image): trace 0.89–0.91 at 5%, 0.77–0.88 at 10%, 0.69–0.82 at 20%; msTRE down to 0.60. Bias: max |mean / std| over parameters 0.25. Newton vs L-BFGS (draw 0): within 0.6% (gmNCC) and 10.7% (NCC; L-BFGS stops early), Newton's loss never higher. 2.3–13.1 s per float64 registration.

Other findings:
- gmNCC is not efficient under Gaussian noise: its covariance trace is 1.9–3.3× the profiled CRB (msTRE 1.6–4.5× per body, 3 cases, 4 noise levels); global NCC attains the CRB (trace 0.95–0.97). The covariance of the gmNCC estimator, not the CRB, is the right planning quantity.
- The covariance linearized at the noise-free image ("plain" sandwich) over-predicts, more at higher noise (trace ratio down to 0.69 at 20%; per-body msTRE ratio down to 0.60); the noise-aware linearization stays within 0.945–1.080 (trace) at all levels.
- Score matrix by autodiff (needed for the gmNCC sandwich) costs 67 ms per view at 128 px; a closed form (as for the Hessian) is open for M4/M5 if the planner needs the sandwich per candidate.

Issues found and fixed during M3:
- The first full checks run crashed after 1.6 h on DeepFluoro 03 (all 24 views within 9.6° of the frontal one) and had saved nothing: scripts now save after every case; 03 takes the widest view and is excluded from the second-view statistics.
- The pre-registered MC visibility rule admitted 1 of 10 cases: extension holds out-of-view bodies static (DECISIONS.md).
- jacrev OOM unchunked (chunk_size 16); single-ray renders aliased the Jacobian (supersampling); L-BFGS stops early in flat valleys (BFGS from the predicted Hessian instead).
- `replicates.csv` of the MC runs wrote the final loss value into the `loss` column (dict merge); fixed (`loss_value`), older files read by row order (checked in `m3_mc_uncertainty`). Per-body standard errors now in the MC output.

Open: closed-form score covariance (speed); FOV-aware candidate views / isocenter shifts (M4/M6); DeepDRR voxel-centre convention (M4).

## 2026-10-28 — M4 Multi-body registration: PASS (median fragment mTRE 0.015 mm without noise, 0.16 mm with DeepDRR; brief limits 1 mm and 2 mm)
Code: `x1nbv/reg/register.py` (`register`: coarse to fine 32/64/128 px, Adam per the brief with step sizes scaled by pixel size and a per-body trust region, 4 starts, per-body translation grid search on alternate starts, lowest 128 px loss decides, float64 Newton polish), `x1nbv/render/measure_sim.py` (full-resolution measurements, exact area downsampling in intensity, light simulator), `x1nbv/render/deepdrr_bridge.py` + `tools/deepdrr_render.py` (DeepDRR via files, GPLv3 tool), `x1nbv/scene/synth.py` (PENGWIN scenes: clinical AP / inlet 25 / outlet 40 views, FOV rule, GT displacements, prior-draw starts), `x1nbv/scene/carm.CLINICAL_VIEWS`, `configs/splits/pengwin.yaml` (dev = M2/M3 cases, calib 30, test 60). Tests: 85 pass (23 new: area downsampling, light-simulator noise statistics, clinical view directions, pose TRE, weakest directions, translation search, trust region, registration recovers the truth on the phantom, FOV fraction, DeepDRR bridge I/O and the GPL import boundary).

DeepDRR bring-up (`results/m4_deepdrr_geometry`, commit 2f5c329): DeepDRR 1.2.2 renders every volume shifted by +1 voxel along each index axis (its kernel samples at IJK − 1; ~10.5 px at 1436 px on the phantom). `tools/deepdrr_render.py` corrects it (pad + affine shift). After the fix, DeepDRR vs nanodrr sphere centroids: max 0.0010 px (single-material spheres), 0.042 px (bone spheres; material mixing), all < 0.05 px at 1436 px; PENGWIN 002 single-material CT: NCC ≥ 0.999995, shift ≤ 0.008 full px; realistic (polychromatic, materials) DeepDRR vs nanodrr NCC 0.981–0.991 with apparent shifts up to 0.36 full px (intensity model, not geometry). Also found: DeepDRR's `step` is in mm, its scatter is removed (we add SPR × blurred primary before its Poisson step), its noise is spatially correlated (3×3 kernel). nvcc 12.8 from conda-forge was needed in deepdrr-env.

Gate run `results/m4_registration` (commit bf22693, clean, 19:58–23:13; protocol and settings fixed in DECISIONS before the run): 20 calib cases (first 20 in split order; none skipped), 72 moving bodies (2–6 per case; no body held static by the FOV rule), views AP + inlet 25 + outlet 40 (tracked), starts = truth + prior draw (5°, 10 mm per axis; median initial mTRE 15.4 mm). Analysis `results/m4_analysis` (commit 51b140b; case-cluster bootstrap 95% CIs):

| Measured images (s = 1) | Median mTRE [95% CI] | p90 | Max | Bodies < 2 mm | Cases all < 2 mm |
|---|---|---|---|---|---|
| inverse crime (own renderer; optimizer check) | 0.0002 mm | 0.0003 | 0.001 | 100% | 20/20 |
| light_clean ("without noise": moved CT, full res, area-averaged) | **0.015 mm** [0.014, 0.017] | 0.024 | 0.036 | 100% | 20/20 |
| deepdrr ("DeepDRR-like noise": 90 kV, 1e4 photons/px, SPR 0.5) | **0.159 mm** [0.116, 0.184] | 0.36 | 116 | 97.2% [93.3, 100] | 18/20 |
| light_noisy (light simulator: noise, scatter, gain/offset/gamma) | 0.049 mm | 0.15 | 0.23 | 100% | 20/20 |

Flags: `pass_noise_free` true, `pass_deepdrr` true. Same success rates at 1 mm (no body ended between 1 and 2 mm). DeepDRR by body volume (s = 1): < 10 cm³ median 0.28 mm (10 bodies), 10–30 cm³ 0.21, 30–100 cm³ 0.17, > 100 cm³ 0.07 mm. Median max-TRE over surface points 0.27 mm (DeepDRR).

Capture range (DeepDRR, same 72 bodies, starts scaled by s; `deepdrr_capture_by_init_scale`): bodies < 2 mm at s = 0.25 / 0.5 / 1 / 1.5 / 2 / 3 (median initial mTRE 3.8 / 7.7 / 15.4 / 23.0 / 30.7 / 45.9 mm): 98.6 / 98.6 / 97.2 / 90.3 / 84.7 / 45.8%. By initial mTRE (all scales pooled): < 20 mm 97.7–100%, 20–30 mm 90%, 30–40 mm 76%, 40–60 mm 53%, ≥ 60 mm 22%.

Component ablation from the same registrations (lowest-loss start within a subset of the logged starts, pre-polish mTRE), bodies < 2 mm at s = 0.25 / 1 / 1.5 / 2 / 3: the brief's Adam without search, single start 98.6 / 90.3 / 68.1 / 38.9 / 6.9%; without search, 2 starts 98.6 / 91.7 / 68.1 / 38.9 / 9.7%; search only (single start) 93.1 / 90.3 / 87.5 / 79.2 / 41.7%; all 4 starts 98.6 / 94.4 / 88.9 / 83.3 / 44.4%. The search is what extends capture beyond about 20 mm; at small initial errors it alone is worse (93% at s = 0.25), and the no-search starts recover those bodies through the fine-scale loss. The brief's weakest-direction starts add little (≤ 3 points). The Newton polish is not only cosmetic: it completed 5 body registrations that the best start had left at 2.7–11.8 mm (to 0.16–0.28 mm); on converged bodies it changes mTRE by median 0.004 mm (max 0.16).

Failures (DeepDRR, s ≤ 1; 4 of 288 body registrations): pengwin013 right_hip:23 (8.2 cm³) from 4.0 and 8.0 mm (ends 35–37 mm off; succeeds from 16 mm), pengwin020 sacrum:2 (12.3 cm³) from 18.4 mm (ends 116 mm off), pengwin064 right_hip:23 (91 cm³) from 26.9 mm. In pengwin020 the 4 starts' final losses are 0.209–0.211 whether sacrum:2 is 1.8 mm or 115 mm off: under DeepDRR this piece (overlapped by the anchor in all three views) barely changes the similarity, while light_clean registers it to 0.013 mm. These are identifiability failures under simulator mismatch (a bias the M3 noise-only covariance does not contain), not optimizer bugs; they motivate view choice for small, overlapped pieces and must be covered by the M5 calibration.

Runtime: median 36 s per registration (4 starts + search + polish; p90 120 s, max 499 s at s = 3); DeepDRR measurement 25–40 s per case (3 views at 1436 px); light simulator 1–2 s.

Issues found and fixed during M4:
- DeepDRR's +1 voxel offset (above), `step` units, missing scatter, nvcc install.
- First gate attempt (commit 27a2406) stopped after 1 case: an 8.5 cm³ piece drifted 100 mm from a 5 mm start under DeepDRR. Stage trace: the 32 px loss prefers the piece moved away (0.186 vs 0.189 at the truth), the 128 px loss does not (0.211 vs 0.2065). Fix: alternate starts with and without the search, decided by the 128 px loss; Adam trust region. Disclosed in DECISIONS; attempt-1 output kept outside results and not reported; the gate was re-run from scratch.
- Split: the cases used in M2/M3 development were moved to dev, so the test set has never been touched.

Open: (1) small, overlapped pieces under simulator mismatch (above): candidates are a finer search scale for small pieces, a MAP prior (needed anyway for 1-view registration in M6/M7), a 256 px final scale; to be decided on dev cases. (2) M5 must calibrate the mismatch bias (DeepDRR errors 0.07–0.4 mm vs light_clean 0.015 mm). (3) M7 compute: 36 s per cold-start registration; sequential re-registration will warm-start. (4) DECISIONS TODOs: literature for displacement ranges and C-arm repositioning error.
