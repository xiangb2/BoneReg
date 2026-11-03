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

## 2026-10-29 — M5 Calibration: PASS on held-out synthetic cases (coverage 94.6%); on real DeepFluoro images the synthetic calibration does not transfer (39%), a real-data alpha does (94.7% leave-one-specimen-out)
Code: `x1nbv/reg/prior.py` (Gaussian pose prior; MAP), `x1nbv/reg/register.py` (MAP Newton polish with tau from the residual, search skipping unobserved axes, body-by-body gradient), `x1nbv/fisher/predict.py` (residual noise models: white, kappa, spectral; MAP sandwich G^-1 (V/tau^2 + P) G^-1 and Bayesian CRB; 95% bounds on each body's mTRE and the worst body's, by sampling; relative-pose bounds), `x1nbv/render/multibody.FixedExtrasRenderer` (bodies at fixed per-view poses, e.g. DeepFluoro femurs), experiments `m5_calibration.py`, `m5_analysis.py`, `m5_deepfluoro.py`, `m5_deepfluoro_analysis.py`. Tests: 95 pass (10 new: prior, residual fit, spectral score covariance vs white and blurred noise, MAP covariance vs simulation of a linear model, bound homogeneity and coverage, observed axes for one and three views, MAP Newton, fixed-extras renderer, body-by-body gradient = joint autograd, relative bounds).

Synthetic protocol (DECISIONS, fixed before the run): the planner's setting (start and prior mean = CT pose; truth = brief 4.3 displacement; prior 5 deg / 10 mm per axis), the 30 calib cases (same bodies and ground truth as M4), 5 view sets per case (AP; AP + v1; AP + v2; AP + v1 + v2; AP + inlet + outlet; v1, v2 random from the candidate grid), DeepDRR (main) and the light simulator, MAP registration, five residual-based predictors, alpha fitted by 5-fold cross-validation by case on registrations with >= 2 views.

Run `results/m5_calibration` (commit 6a964eb, clean, 01:12-03:51; 300 registrations, median 19/24/29 s for 1/2/3 views, prediction 0.6 s) and analysis `results/m5_analysis` (commit 0ef80f15). DeepDRR, >= 2 views (424 body registrations, 120 registrations):

| Predictor | Coverage at alpha = 1 | alpha | CV coverage (held-out) | Median calibrated bound | Slope | Spearman | Certified at 2 mm (false) |
|---|---|---|---|---|---|---|---|
| **map_spectral** (chosen) | 97.2% | 0.488 | **94.6%** [90.7, 97.6] | **0.385 mm** | 0.89 | 0.67 | 112 (4) |
| map_white | 98.3% | 0.140 | 94.6% | 0.446 | 0.87 | 0.67 | 108 (3) |
| map_kappa | 100% | 1.0e-4 | 94.6% | 0.466 | 0.82 | 0.65 | 103 (1) |
| crb_white (brief's CRB) | 98.3% | 0.281 | 94.1% | 0.507 | 0.79 | 0.65 | 107 (4) |
| crb_kappa | 98.6% | 6.0e-4 | 93.9% | 0.453 | 1.59 | 0.60 | 120 (8) |

Gate (brief M5, chosen predictor's CV coverage in [85%, 99%]): **PASS**, `gate_pass` true. map_spectral CV coverage by views 94.8% (2) / 94.3% (3); by body volume 92.9% (< 10 cm^3), 95.8%, 94.5%, 94.2% (> 100 cm^3); case-level (worst body) 89.2%; held-out alphas per fold 0.42-0.50. Without any fitted alpha the MAP sandwich with the residual spectrum is already slightly conservative (97.2%). True mTRE (DeepDRR): median 1.12 / 0.18 / 0.15 mm with 1 / 2 / 3 views. Light simulator: all predictors over-predict (alpha 0.03-0.10), CV coverage 94.1-95.3%, no false certification. One view (reported apart; prior-dominated): DeepDRR coverage 94.3%, median bound 5.6 mm; light simulator 86.8% (its small alpha also shrinks the prior part, see Open).

False certifications (DeepDRR, 4 of 112 certified): all from gross failures of the same small pieces that failed in M4 (pengwin013 right_hip:23, 8.2 cm^3; pengwin020 sacrum:2, 12.3 cm^3) and pengwin049 left_hip:13 (37 cm^3): 17-93 mm off with local bounds of 1-5 mm. A local covariance cannot see a wrong basin. Dev pilot evidence (pengwin002): starting AT the truth the registration converges to a pose 19 mm away with a lower loss than the truth's, so under DeepDRR's material model the loss itself is nearly flat for such pieces (cancellous sacral bone falls under DeepDRR's 350 HU bone threshold).
Exploratory (after the run, thresholds from the chi-square distribution, not tuned): a prior plausibility check (flag a body more than sqrt(chi2_6(q)) prior sigmas from the prior mean) flags 7 of 8 failed bodies and 0 of 416 correct ones at q = 0.99 (4.10 sigma) and removes all 4 false certifications (q = 0.999: 6 of 8, 1 left). Adopted for M6/M7 in DECISIONS, to be evaluated on the test split.

Real images (DeepFluoro Protocol B: left and right hemipelvis vs sacrum + vertebrae, true relative displacement zero; femurs rendered at their per-view ground-truth poses; 6 specimens, 57 view sets of 2-3 real views, start = truth + prior draw). Run `results/m5_deepfluoro` (commit 91b62d5, 03:54-04:11), analysis `results/m5_deepfluoro_analysis` (commit 0856dda6):
- Errors: hemipelvis mTRE median 0.45 mm (p90 1.35, max 8.0; 2 views 0.52, 3 views 0.39; per specimen 0.36-1.18), landmark max TRE median 0.61 mm: 3x the DeepDRR error.
- Calibration: the synthetic alpha transferred unchanged covers **39.5%** of bodies (map_spectral; other predictors 23-30%). Refitted on real images with leave-one-specimen-out cross-validation: **94.7%** (held-out alphas 3.55-3.86, very stable), median calibrated bound 1.15 mm; alpha real / synthetic = 7.5 for map_spectral (the smallest of the five: 10.9-20.3 for the others). Spearman 0.47, slope 0.54 (weaker than synthetic).
- Ground-truth camera error as an explanation was tested before interpreting (`results/m5_deepfluoro_free_sacrum`, commit 8547afb3, reading fixed in DECISIONS): with the sacrum also free, a common camera error cancels in the hemipelvis pose relative to the sacrum. The relative errors are larger (median 0.85 mm) than the absolute ones (0.46 mm; sacrum itself 0.52 mm), i.e. the errors are body-specific, not a shared camera error: real-image mismatch dominates. With the sacrum free, 5 bodies exceed 5 mm (capture failures with all three bodies perturbed).

Also found in M5:
- DeepFluoro femurs move between shots (median 2-16 deg, 1-13 mm between views of a specimen; PolyPose's pairs differ by 2-28 deg): Protocol A as specified (femurs as moving bodies registered across views) is not valid; Protocol B is used. Needs the human's decision for M8 (DECISIONS).
- Literature for the displacement ranges and the C-arm repositioning error (DECISIONS TODO): U[0, 15] mm covers common patterns but not complete LC1 (about 35 mm); manual repositioning errors are 1.2-4 deg and 17-52 mm (the brief's 2-5 mm is optimistic).

Issues found and fixed during M5:
- First calibration run stopped after 4 cases: GPU memory on WSL2 spills into system RAM instead of failing (30 s registrations became 300-730 s; M4's 499 s maximum was the same effect). Fixes: allocator cap and cache release, body-by-body polish gradient, chunked score autodiff, view-scaled search batches (per-registration peak <= 7.7 GB). Disclosed in DECISIONS; output kept outside results.
- Two flaky or wrong test expectations in my own new tests (unseeded draw; mTRE^2 vs mean squared TRE) corrected.

Open: (1) for M7 on real images, use a real-data alpha (DeepFluoro LOSO) and report the transfer gap; (2) apply alpha to the data term only (not the prior) in the MAP covariance, to keep one-view predictions calibrated; to try on dev cases in M6; (3) the prior plausibility check and its threshold evaluated on the test split (M7); (4) small, overlapped pieces under simulator mismatch remain unidentifiable (M4); (5) Protocol A decision (human).

## 2026-10-29 — M6 Planner: PASS (gate met by ties; depth sanity reproduced). Main finding: in the synthetic settings almost any second view certifies, so view choice only matters at real-image uncertainty
Code: `x1nbv/plan/candidates.py` (361-view grid, fixed protocol AP / inlet 25 / outlet 40 / LAO 45 / RAO 45), `x1nbv/plan/info.py` (calibrated posterior state with alpha on the data term; candidate Hessians from rendered derivatives at the estimate; predicted covariance per candidate with V_v = tau H_v; criteria: minimax, A/D/E-optimal, EIG full / diagonal), `x1nbv/plan/loop.py` (plan - acquire - register loop, policies minimax, aopt, dopt, eopt, eig_full, eig_diag, random, fixed, max_angle, gradient), `x1nbv/plan/measure.py` (light-simulator measurements, deterministic per view). Renderer: torch-backend renders chunked by views. Tests: 100 pass (5 new: grid and angles, predicted covariance = posterior in the efficient case and monotone, criteria definitions, toy-scene depth sanity on the phantom, torch-backend chunking).

Gate run `results/m6_planner` (commit 88451678, clean, 06:06-08:05; protocol fixed in DECISIONS before the run): dev cases 2, 4, 8, 18, 26; light simulator; budget 6; MAP registration warm-started (2 starts); alpha = 0.103 (M5 light simulator); certification = worst-body 95% bound <= 2 mm and plausibility; policies minimax, fixed, random (10 seeds), max_angle (65 trajectories, about 2 min each).

| Policy | Mean shots to certification | Mean shots to true worst-body mTRE <= 2 mm | False certifications |
|---|---|---|---|
| minimax | 1.8 | 1.0 | 0 |
| fixed protocol | 1.8 | 1.0 | 0 |
| random (10 seeds) | 1.8 | 1.0 | 0 |
| max_angle | 1.8 | 1.0 | 1 |

(i)-(ii) minimax needs no more shots than random or the fixed protocol: **pass, by ties** (every policy certifies at shot 2 in 4 cases and at shot 1 in pengwin018; every trajectory's true worst-body error is <= 2 mm after the AP shot alone). (iii) depth sanity: after AP, every body's largest translation uncertainty lies at most 1.9 deg from its ray (median 0.8); minimax's second view is 45-57 deg from AP; the predicted worst-body RMS drops 6.2-35.9x from shot 1 to shot 2: **pass**. (iv) toy scene (tests/test_plan.py, phantom): pass.
- pengwin018 certified after AP alone (bounds 0.51 / 0.98 mm, true 0.21 / 0.80 mm): with synthetic in-plane precision of a few hundredths of a mm, the perspective (magnification) change of a large piece observes its depth from one view.
- The one false certification: max_angle, pengwin026 after {AP, (-45, -45)}: left_hip:12 (31 cm^3) 10.7 mm off with a worst-body bound of 0.20 mm and 2.2 prior sigmas (plausible): a confident wrong basin that neither the bound nor the plausibility check catches (light simulator, so not DeepDRR's material model).

Diagnostic `results/m6_view_landscape` (commit c88cc469; same 5 cases; after registering AP, the predicted worst-body 95% bound for every one of the 360 possible second views): fraction of second views that would certify:

| Calibration of the predicted error | At 2 mm | At 1 mm | Best / median / worst bound (mm, range over cases) |
|---|---|---|---|
| light simulator (alpha 0.103) | 99.7-100% | 97.5-100% | 0.09-0.22 / 0.15-0.37 / 0.49-2.13 |
| DeepDRR (alpha 0.488) | 97.2-100% | 79.2-99.2% | 0.20-0.47 / 0.32-0.79 / 1.04-3.91 |
| real DeepFluoro (alpha 3.654) | 38.3-97.5% | 0-71.4% | 0.54-1.29 / 0.87-2.16 / 2.83-10.19 |

At the real-image level the second view decides certification: in pengwin004 only 38% of second views certify at 2 mm (the protocol's inlet gives 2.36 mm, the best view 1.29 mm) and none at 1 mm; across cases 39-84% of candidates beat the inlet view, and minimax's choice is within 3% of the best of the 360 bounds in every case. With synthetic-level precision almost every view certifies (H1 has no room).

Issues found and fixed during M6:
- Two runs ran out of GPU memory (6 views): one body's float64 polish graph over 6 views (3.35 GB), then the float64 background render of 6 views (2.37 GB). Fixes: polish gradient chunked by views; torch-backend renders chunked by views (both exact up to round-off, tested). Outputs of the attempts kept in `cache/stopped_runs/`, not reported; the gate was re-run from scratch.
- Policy random streams no longer depend on Python's salted string hash.

Open (decisions for M7, see the report): (1) the synthetic simulators give per-view errors about 10x smaller than real images, which makes view planning moot (H1); proposed: a realism-calibrated synthetic study (structured noise with the spectrum and amplitude of real DeepFluoro residuals), the real-image retrospective study (DeepFluoro Protocol B, real candidate views) as a primary experiment, and the untracked C-arm; (2) confident wrong-basin failures need a detector (they cause the false certifications in M5 and M6); (3) DeepDRR's threshold materials make cancellous bone soft tissue (label-based materials implemented in the tool, not yet used); (4) M7 compute (about 35 GPU-hours per setting on this GPU for 60 cases).

## 2026-10-30 — M7 Studies (synthetic S1-S3, real-image S4): planning certifies 2 mm with fewer shots than the clinical protocol, max-angle and random in every setting; on the brief's primary endpoint (true worst-body mTRE <= 2 mm) minimax beats only max-angle (H1 partly supported, H2 not); the local certificate is unreliable under realistic noise (11% of certified shots false), the stability rule cuts false certifications to 2-5% of trajectories in S1
Code (M7; module docstrings, DECISIONS): `x1nbv/render/realistic_noise.py` (stationary noise with the real DeepFluoro residual's autocorrelation and variance), `x1nbv/reg/camera.py` (untracked C-arm: per-view camera motion, camera prior, alternating camera/body registration, camera corrections confined to 4.10 prior sigmas while tau is unknown), `x1nbv/plan/loop.py` (PathCache: one registration per acquired path shared by all policies; ambiguity and plausibility flags incl. implausible cameras; tempered MAP registration and restarts from the prior mean), `x1nbv/plan/measure.py` (noisy and repositioned measurements, deterministic per view), drivers `experiments/m7_study.py`, `m7_deepfluoro_planning.py`, `m7_calibration*.py`, `m7_analysis.py`, `m7_merge_runs.py`, `m7_hardware_check.py`, rented-GPU tools `tools/cloud/` (setup, job list, queue with a per-GPU process cap). Tests: 121 pass.

Protocol (DECISIONS "M7 protocol", fixed before the calib and test runs; amendments dated): realistic noise A = 1 (A = 0.5 in S3), M7 registration (2 starts, coarse prior, body hop, temper 4, restart from the prior mean), calibrated alpha 2.411 and ambiguity threshold ln 20 from the 30 calib cases (`results/m7_calibration_analysis`), plausibility 4.10 prior sigmas, budget 6 (S4: 5). Certification at t: worst-body calibrated 95% bound <= t and no flagged body ("local", registered); "stable" = local and no body moved more than its bound when the newest view was added (added before the test runs; reported side by side, no winner, because no calib-split planner check was run). Primary endpoint (brief 8.1): shots until the true worst-body mTRE <= 2 mm, censored at budget + 1; random averaged over its seeds within a case; minimax vs each baseline: mean paired difference, case bootstrap 95% CI, Wilcoxon signed-rank, Holm over the baselines.

Runs (test split; merged per-case parts, `experiments/m7_merge_runs.py`; every part's commit, GPU and time in the merged meta.json):
- S1 tracked, A = 1, 60 cases, 10 policies (random x 5): `results/m7_s1` = local `results/m7_main` (3 cases, RTX 5070, commit b8f2d20) + 57 cases rented (4x RTX 5090 pod, commit 6d5cc7f, study code identical to b8f2d20).
- S2 untracked C-arm (repositioning error 1 deg / 10 mm per axis), first 15 cases, 5 policies (random x 3): `results/m7_s2` (re-run with the fixed untracked registration, commit b445865, study code 9d9edc3; DECISIONS 2026-10-30). The first run (protocol deviation: no restart from the prior mean for untracked registrations, unconstrained first camera step) is kept as `results/m7_s2_v1` for the supplement.
- S3 tracked, A = 0.5, first 15 cases, 5 policies: `results/m7_s3` (pod, 6d5cc7f).
- S4 real DeepFluoro images (Protocol B, real recorded views as candidates, 5 specimens x 4 start draws, 7 policies incl. PolyPose's view pairs, LOSO alpha): `results/m7_deepfluoro_planning` (local, commit 9d2d20f, 4.3 h).
- Analysis `results/m7_analysis` (commit 86c84b4, clean); H4 contrast `results/m7_analysis_h4` (reference eig_full); hardware check `results/m7_hardware_check`.
- Compute: rented 47 GPU-hours (one pod, 4x RTX 5090, about 11.7 h; 103 study jobs and 8 dev-check jobs, 0 failed attempts); local runs in COMPUTE.

Main results at 2 mm (mean shots; in parentheses the fraction of cases reaching the endpoint within budget):

| Setting | Policy | Shots to true <= 2 mm | Shots to certification (local) | False cert. per certified shot | Stable rule: shots, false traj. |
|---|---|---|---|---|---|
| S1 (60) | **minimax** | 3.88 (0.80) | **4.47** (0.73) | 16/148 = 10.8% | 5.20, 3.3% |
| | aopt | 4.32 (0.70) | 4.55 (0.68) | 14.5% | 5.40, 1.7% |
| | dopt | 3.67 (0.83) | 4.62 (0.70) | 7.1% | 5.13, 1.7% |
| | eopt | 3.72 (0.78) | 4.98 (0.62) | 8.5% | 5.52, 3.3% |
| | eig_full / eig_diag | 3.95 / 3.72 | 4.53 / 4.77 | 9.5% / 6.1% | 5.20 / 5.22, 1.7% |
| | gradient | **3.40** (0.92) | 4.97 (0.70) | 5.0% | 5.33, 3.3% |
| | fixed protocol | 4.03 (0.67) | 5.13 (0.58) | 17.6% | 5.77, 5.0% |
| | max_angle | 5.67 (0.45) | 5.62 (0.48) | 45.9% | 6.45, 5.0% |
| | random (5 seeds) | 4.23 (0.75) | 5.32 (0.60) | 12.0% | 5.68, 5.3% |
| S2 untracked (15) | **minimax** | 4.93 (0.67) | **5.47** (0.60) | 1/22 | 6.00, 0% |
| | aopt / fixed / max_angle / random | 5.47 / 4.93 / 6.33 / 5.22 | 5.53 / 6.47 / 6.47 / 6.18 | 4/20, 0/5, 2/3, 1/36 | |
| S3 A = 0.5 (15) | **minimax** | 3.27 (0.87) | **3.80** (0.80) | 3/47 | 4.33, 13% |
| | aopt / fixed / max_angle / random | 3.27 / 3.00 / 4.60 / 3.36 | 3.73 / 4.67 / 5.13 / 4.89 | 4/49, 0/25, 2/25, 6/92 | |
| S4 real (20) | **minimax** (= aopt) | 1.40 (1.00) | **2.20** (1.00) | 0/76 | 2.70, 0% |
| | dopt / gradient / max_angle / PolyPose / random | 1.40 / 1.40 / 1.55 / 2.55 / 1.77 | 2.55 / 2.55 / 3.00 / 4.40 / 4.32 | 0 for all | |

Paired, minimax minus baseline at 2 mm (negative = minimax needs fewer shots; Holm-adjusted p):
- Shots to certification: S1 fixed -0.67 [-0.92, -0.43] (p 9e-6), random -0.85 (8e-8), max_angle -1.15 (2e-7), gradient -0.50 (6e-4), eopt -0.52 (8e-4), eig_diag -0.30 (0.005); aopt -0.08, dopt -0.15, eig_full -0.07 (n.s.). S2 fixed -1.00 (0.013), random -0.71 (0.013), max_angle -1.00 (0.033), aopt -0.07 (n.s.). S3 fixed -0.87 (0.007), random -1.09 (0.007), max_angle -1.33 (0.006), aopt +0.07 (n.s.). S4 random -2.12 (5e-4), PolyPose -2.20 (0.003), max_angle -0.80 (0.003), dopt and gradient -0.35 (0.024), aopt 0 (identical choices).
- Shots to true <= 2 mm (primary): S1 max_angle -1.78 (8e-8); fixed -0.15 [-0.62, +0.32], random -0.35, aopt -0.43 (n.s.); dopt +0.22, eig_diag +0.17, eopt +0.17, gradient +0.48 [+0.10, +0.88] (n.s. after Holm, 0.23). S2: max_angle -1.40 (0.009), fixed 0.00, random -0.29, aopt -0.53 (n.s.). S3: max_angle -1.33 (0.014), others n.s. (fixed +0.27). S4: PolyPose -1.15 (0.032), random -0.37 (0.074), the others tie (true <= 2 mm after 1.4 shots on average: real-image errors of large intact bodies are small; certification is the bottleneck).
- Thresholds 1 and 3 mm (S1): same pattern; at 1 mm minimax also beats random on the true endpoint (-0.51, Holm 0.01); few cases certify at 1 mm within 6 shots (5-22% of cases by policy).

Hypotheses (brief 1):
- H1 (fewer shots than the fixed protocol and max-angle to true < 2 mm): supported against max-angle in S1-S3; not against the fixed protocol (S1 -0.15 n.s., S2 0.00, S3 +0.27). Supported on the certification endpoint against both, in every setting.
- H2 (minimax beats A/D/E-optimal and EIG on the worst fragment, most for small fragments): not supported. On the true endpoint D-optimal, E-optimal, eig_diag and the gradient heuristic are numerically ahead of minimax in S1 (n.s.), also for bodies < 15 cm^3 (per-body shots to <= 2 mm: minimax 3.22, dopt 2.97, eopt 2.83, gradient 2.99, fixed 3.05). On certification minimax is ahead of E-opt, eig_diag and gradient (Holm-significant), tied with A-opt, D-opt and full EIG.
- H3 (calibrated coverage 85-99%, low false certification): partly. Coverage of unflagged bodies: S4 real 96.3%, S3 87.9%, S1 83.2%, S2 75.8%. Split by the truth (diagnostic): bodies not grossly failed are covered at 91.4% (S1), 93.3% (S3), 87.9% (S2), 96.7% (S4); by volume in S1 94.7% (< 15 cm^3), 95.7% (15-35), 88.7% (35-100), 87.5% (>= 100): one alpha is slightly optimistic for large bodies. False certification (local rule) per certified shot: S1 11% (minimax), S2 4.5%, S3 6.4%, S4 0%. They are wrong basins, not slightly-too-narrow bounds: in S1 146 of 204 violating bodies are > 5 mm off (median true/bound 6.3); the ambiguity and plausibility flags catch 41% of gross bodies; the stability rule catches 168 of the 204 (82%), at about +0.7 shots.
- H4 (full-block vs diagonal information, eig_full vs eig_diag, S1, `results/m7_analysis_h4`): full certifies 0.23 shots sooner (95% CI [-0.42, -0.07], p 0.014 unadjusted) but reaches the true 2 mm 0.23 shots later ([-0.02, +0.48], p 0.075): the same split as minimax vs the others.

Reading: the information-based policies optimise the predicted (calibrated) worst-body error, and they do reduce it faster (earlier certification in all four settings). The true error under realistic noise is dominated by registration failures (wrong basins: 15% of body registrations in S1, 28% in S2), which no view choice removes and which a local covariance cannot see; so the true endpoint barely separates the informed policies from the fixed protocol. The policies that certify fastest (minimax, A-opt) also have more false certifications per certified shot under the local rule (11-15%) than D-opt or the gradient heuristic (5-7%); under the stability rule all are at 2-5% of trajectories.

Other M7 results:
- Untracked C-arm (S2): camera estimates fail in about 30% of registrations (worst view > 3 deg: 31%, > 20 mm: 24%; per-view q99 9.5 deg / 45 mm); the camera plausibility flag catches them (95.5% of flagged registrations have such a view, 6% of unflagged), so certification is rarer (fixed protocol 20% of cases, minimax 60%) and false certifications fall from 22% (first run) to 9% of certified shots.
- Hardware (pengwin031, RTX 5070 vs RTX 5090, same commit and protocol): same views at shots 1-2 in every trajectory, 93% at shots 3-5, 77% at shot 6; |difference| of the true worst-body mTRE median 0.01 mm, but up to 17.7 mm on 3 of 83 shots (a wrong-basin decision flips); trajectory endpoints at 2 mm agree in 14/14 (true) and 13/14 (certification). Policies are compared within a case on one machine, so this adds noise, not bias.
- Decision time (local RTX 5070, `results/m7_main`, uncached shots): registration median 67 s (39 s at shot 1 to 84 s at shot 6), calibrated posterior and bounds 1.1 s, candidate scoring over the 361-view grid 4.7 s.
- Real images, start set (`results/m7_deepfluoro_protocolB_search`, DECISIONS): the M7 start set loses 3 large bodies (35-63 mm) that M5's translation-grid starts recover; S4 stays as registered (its LOSO alpha includes them).

Issues found and fixed during M7 (DECISIONS):
- S2 first run did not follow the registered protocol (no restart from the prior mean for untracked registrations; the first camera step ignored the camera prior); fixed and re-run on the same cases (first run kept as `results/m7_s2_v1`).
- Merging parts from different GPUs failed on last-bit differences of the logged start-up noise calibration: config comparisons now use a 1e-9 relative float tolerance (merge and hardware check).
- S4 attempt 1 crashed in the gradient policy on clustered real views (fixed; attempt kept in `cache/stopped_runs/`).
- Two queues on one pod could oversubscribe a GPU (6 + 4 jobs at 4 GB each on 32 GB): `queue.py --max-total-per-gpu`.

Open (for the report to the human): (1) the paper's main claim: the evidence supports "planning reaches a calibrated 2 mm certificate with fewer shots" (all settings, real images included) but not "fewer shots to a true 2 mm error than the clinical protocol" on synthetic fractures; (2) the oracle-initialisation ablation (brief 8.2) would separate planning gain from registration failure and test whether H1/H2 hold when registration does not fail; (3) certification rule for the headline (local vs stable; both reported); (4) large-body bounds slightly optimistic (87-89% non-gross coverage >= 35 cm^3); (5) untracked camera registration needs its own search; (6) remaining ablations (brief 8.2) and M8 (S4 covers the DeepFluoro retrospective with Protocol B; Protocol A decision pending).

## 2026-10-30 — M8 DeepFluoro retrospective: PASS (registration and leave-one-specimen-out calibration on all 6 specimens; planning on the real views of 5); no false certification on real images, landmark error at certification 0.5-0.7 mm
Protocol B only (human decision 2026-10-29: multi-view Protocol A dropped because the femur poses differ between shots). No new registration: `experiments/m8_deepfluoro_report.py` reads the logged real-image runs and adds per-specimen summaries and landmark errors (6 landmarks per hemipelvis: ASIS, GSN, IOF, MOF, IPS, SPS; the true relative pose is the identity). Run `results/m8_deepfluoro` (commit 6759ff3, clean). Figure: `experiments/figures.py` fig7.

Registration and calibration, all 6 specimens (57 view sets of 2-3 real views; map_spectral bound, alpha from the other five specimens):

| Specimen | M5 registration: median mTRE (mm) | landmark max TRE median | held-out coverage | M7 registration: median mTRE | > 5 mm | held-out coverage |
|---|---|---|---|---|---|---|
| 01 (17-1882) | 0.67 | 0.72 | 95% | 0.66 | 0 | 100% |
| 02 (18-1109) | 0.41 | 0.59 | 100% | 0.42 | 0 | 100% |
| 03 (18-0725) | 1.18 | 1.26 | 86% | 1.17 | 1 (35 mm) | 79% |
| 04 (18-2799) | 0.54 | 0.88 | 95% | 0.54 | 1 (11.5 mm) | 100% |
| 05 (18-2800) | 0.36 | 0.43 | 95% | 0.36 | 1 (63 mm) | 90% |
| 06 (17-1905) | 0.39 | 0.52 | 95% | 0.39 | 1 (38 mm) | 95% |

Held-out alphas: M5 registration 3.55-3.86 (stable); M7 registration 3.70-3.98 when the held-out specimen contains a gross failure, 9.39 otherwise (the failures inflate the 95% quantile of the training specimens). Specimen 03 is the hardest (narrow view span, 10 deg; also excluded from planning by design).

Planning on the real views (S4, `results/m7_deepfluoro_planning`; 4 start draws per specimen; budget 5; certification at 2 mm, local rule):
- Mean shots to certification at 2 mm, minimax: 2.0 (01), 2.0 (02), 3.0 (04), 2.0 (05), 2.0 (06); A-opt identical; D-opt 2.0-3.0; gradient 2.0-3.0; max-angle 2.0-5.0; random 2.5-5.8; PolyPose's published pairs certify in 2 of 5 specimens (01, 05) and never in 02, 04, 06.
- At 1 mm: minimax 3.0 / 5.0 / not within 5 shots / 2.0 / 2.0 (specimen 04 never certifies at 1 mm with any policy).
- No false certification in any specimen or policy (0 of 76 certified shots for minimax). Landmark max TRE at the first certified shot: median 0.61 mm (minimax), 0.54 (A-opt), 0.73 (D-opt), 0.83 (random), 1.11 (PolyPose pairs); over all registrations it drops from 3.7 mm after the first (near-AP) shot to 1.0 mm after two shots and 0.58 mm after five.

Caveats for the paper: DeepFluoro has no fracture fragments (Protocol B tests identifiability of rigidly connected hemipelves with zero true displacement); the calibration is leave-one-specimen-out over 6 specimens; S4's M7 registration misses 3 large-body basins that M5's translation-grid starts find (DECISIONS 2026-10-29).

## 2026-10-31 — Oracle-start ablation: reading (b), ties on the true error while minimax still certifies sooner; wrong-basin diagnostic: about half of the failures are optimization failures
Oracle-start ablation (DECISIONS 2026-10-30, fixed before the run): `results/m7_oracle` (commit 959fd89, clean; first 30 S1 test cases, 10 policies, random x 3; local RTX 5070, 20.6 h). Analysis `results/m7_analysis_oracle`; oracle vs S1 on the same cases `results/m7_oracle_compare`; prediction check `results/m7_prediction_check_oracle`.
- Mean shots to a true worst-body mTRE <= 2 mm, oracle / deployable (same 30 cases): minimax 4.57 / 4.20, fixed 4.20 / 4.17, D-opt 4.27 / 3.93, E-opt 4.13 / 3.83, gradient 4.03 / 3.33, random 4.47 / 4.28, max-angle 5.73 / 5.80.
  - Minimax - fixed: +0.37 [-0.20, 1.00], Holm 1.000; at 1 mm +0.33, Holm 1.000.
  - Minimax vs D-opt +0.30, vs E-opt +0.43, vs gradient +0.53 [0.00, 1.10] (Holm 1.000, 1.000, 0.807).
  - Only max-angle is worse: -1.17 [-1.80, -0.60], Holm 0.009.
- Certification at 2 mm: minimax 4.47 vs fixed 5.20 (-0.73 [-1.00, -0.47], Holm < 0.001). Minimax is also sooner than random (-0.77), gradient (-0.70), max-angle (-1.03) and E-opt (-0.50, Holm 0.005); tied with D-opt (-0.03).
- Starting at the truth did not prevent wrong basins:
  - 20% of body registrations ended > 5 mm off (deployable 18% on the same cases); 13% after six shots (deployable 10%).
  - 79% of gross body registrations at shots >= 2 were already gross at the previous shot (S1: 81%), although every oracle shot restarts at the truth.
  - Non-gross coverage 89%.
  - False certifications: 174 of 712 certified registrations (24%). S1 over all 60 cases had 187 of 1559 (12%); not paired. With one start the ambiguity flag has no alternatives to compare.
- Prediction check: minimax's edge views (44% of its views) have a median true/predicted RMS of 3.90 (centre 1.70); deployable 1.54 / 1.18.
- Reading: (b), the pre-registered tie; the paper is framed on certification, as fixed. Caveat from the diagnostic below: the oracle start left the true basin in most failures, so it is a weaker control than intended (DECISIONS 2026-10-31).

Wrong-basin diagnostic (exploratory, defined after the oracle results): `experiments/m7_oracle_failure_diagnostic.py`, `results/m7_oracle_failure_diagnostic` (commit e67a5d3, clean; 1.3 h).
- Sample: two random failing registrations (worst body > 5 mm at shot >= 2) per case and study, 56 per study (oracle 29 cases, S1 28).
- Objective O = sum_v (1 - gmNCC_v)/tau + prior, with the logged tempered tau. Evaluated at the estimate, the truth, and the true basin's optimum (the pipeline's 128 px stage and polish started at the truth: `plan.loop.local_fine_config`).
- Classes by the gap O(true basin) - O(estimate) in calibrated units (alpha 2.411, temper 4), with the ambiguity threshold ln 20 as margin:

| | true basin clearly better (optimization) | near-tie | estimate clearly better (estimator) | certified failures (of them optimization) |
|---|---|---|---|---|
| oracle start | 34 (61%) | 18 (32%) | 4 (7%) | 10 (8) |
| deployable (S1) | 26 (46%) | 9 (16%) | 21 (38%) | 10 (7) |

- Under the oracle start the registration left the basin it started in during its coarse stages, the only part it does not share with the true-basin optimization.
- S1: the estimator failures came mostly with 2-3 views (13 of 21). 29 of the 56 failures had a flagged body; under the oracle start none did (one start).
- The true basin's optimum has a median worst body of 1.6 mm (oracle) and 1.9 mm (S1), <= 5 mm in 45 and 47 of 56: some failures stay > 5 mm even in the truth's basin. The unpolished truth beats the estimate in 20 and 19 of 56.
- The sign split without a margin (summary.json `kind`) gives optimization 43/56 (oracle) and 31/56 (S1). The paper uses the margin split (`experiments/tables.py`, `Diag*` macros).
- The first attempt stopped at pengwin051 (the TRE check's tolerance was below the logged pose rounding). Fixed (e67a5d3) and re-run from scratch; the attempt is kept in `cache/stopped_runs/m7_oracle_failure_diagnostic_partial`.

Paper: oracle subsection, Table `tab_oracle`, introduction, discussion and conclusion updated (numbers only through macros).

Open: the oracle-basin ablation (DECISIONS 2026-10-31; post hoc; needs the human's go-ahead for the GPU time).

## 2026-10-31 — Oracle-basin ablation: reading (b); policies still tie on the true error with every registration in the true basin, minimax still certifies sooner; basin failures cost every policy 0.5-1.8 shots and cause the excess false certifications

Run: `results/m7_oracle_basin` = 30 parts (`results/m7_oracle_basin_parts`, git-ignored) merged; code fae36e4; RunPod 1x RTX 5090, 6 jobs per GPU, 13:46-20:15 UTC, 0 failed attempts; 360 trajectories (10 policies, random x 3, budget 6, first 30 S1 test cases). Design and readings: DECISIONS 2026-10-31 (post hoc, exploratory). Merge at 8054b6c.
Analyses: `results/m7_analysis_oracle_basin`, `m7_prediction_check_oracle_basin` (8054b6c); `m7_oracle_basin_compare` (vs S1), `m7_oracle_basin_vs_start` (vs the oracle start) and a re-run of `m7_oracle_compare` (6edaebd: adds false certifications per run on the common cases; all earlier numbers unchanged, no macro changed).

- Validity check (first): gross (> 5 mm) body registrations 2.8% (167 of 5988; oracle start 20%, S1 same cases 18%). By shot: 23% / 6.2% / 1.8% / 1.9% / 1.5% / 1.0% (S1: 39 / 26 / 20 / 17 / 13 / 10%). Shot 1 is one view (depth from the prior only). PASS.
- Shots to true <= 2 mm (minimax - policy, case bootstrap, Holm):
  - minimax 3.17, fixed 3.17: +0.00 [-0.67, 0.67], Holm 1.000. At 1 mm: 5.23 vs 4.97, +0.27, Holm 1.000.
  - D-opt 2.60 (+0.57 [0.13, 1.03], Holm 0.150), E-opt 2.70 (+0.47 [0.00, 0.93], 0.572), gradient 2.87 (+0.30, 1.000), A-opt 3.03, EIG full 3.10, EIG diag 2.93, random 3.16, max-angle 4.00 (-0.83 [-1.43, -0.30], 0.062).
- Certification at 2 mm: minimax 4.43 vs fixed 5.17 (-0.73 [-1.03, -0.43], Holm < 0.001); also sooner than random (-0.81, < 0.001), max-angle (-1.03, < 0.001), gradient (-0.70, 0.004), E-opt (-0.53, 0.029); tied with A-opt, D-opt, EIG.
- Failure cost (S1 - oracle basin, shots to true <= 2 mm, same cases): every policy, 0.47 (gradient) to 1.80 (max-angle); minimax 1.03, fixed 1.00 (Wilcoxon p <= 0.042 each). Exploratory interaction: minimax's deficit vs the gradient heuristic shrinks from 0.87 (S1) to 0.30 (+0.57 [0.03, 1.13], unadjusted; not in the paper).
- False certifications (local rule, 2 mm, same 30 cases): 36 of 715 certified registrations (5.0%), S1 88 of 656 (13.4%), oracle start 174 of 712 (24.4%). Violating bodies 37, 5 of them gross; median true/bound 1.6 (S1 6.4, oracle start 7.1). The stable rule would not have certified 21 of the 36.
- Coverage of the 95% bounds: 88% of body registrations (non-gross 89%); 87-89% at every shot >= 2. Short of nominal also in the true basin (calibration: 94% held out on calib cases, 2-3 views, deployable registrations).
- Prediction check: true/predicted RMS median minimax 1.16 (edge views 1.26, n = 56 of 150; centre 1.13), A-opt 1.13, D-opt 0.94, E-opt 0.98, EIG full 0.97, EIG diag 0.90; posterior/predicted 1.01-1.04. The edge-view excess persists without wrong basins.
- Reading: (b). Not (a): minimax - fixed 0.00 (2 mm), +0.27 (1 mm), n.s. Not (c): no Holm p < 0.05 against D-opt, E-opt or the gradient heuristic (D-opt's unadjusted CI excludes 0: a trend, reported numerically). The tie on the true error is not an artefact of registration failures; the certification framing stands without the oracle-start caveat.

Paper: experiments (ablation paragraph: both oracles, oracle basin exploratory), results subsection "Oracle ablations" (oracle-basin paragraph), Table `tab_oracle` (deployable / oracle start / oracle basin; oracle-basin certification and paired tests), discussion (caveat resolved; basin-failure cost and false certifications; edge effect in the true basin), conclusion, introduction, abstract (trimmed to 250 words). New macros `Ob*`, `OrcDep*False*`, `OrcFalsePct` (`experiments/tables.py`, `oracle_run_macros`).

Compute: COMPUTE 2026-10-31 (queue 6.47 h, pod about 7.5 h, about $9; jobs took 1.6x the pilot-based estimate).

## 2026-10-31 — Paper revision after an internal review: common five-shot horizon, false stops, supplement, protocol record, overlap strata

Internal TMI-style review (subagent) of the draft plus a fact check of the clinical citations and journal limits. Every point acted on was first checked against the data. Decisions: DECISIONS 2026-10-31 "Reporting corrected after an internal review" (claims changed; human to confirm).

New logged analyses (no new registrations):
- `results/protocol_record` (commit 8d6373e; `experiments/protocol_record.py`): decision-log commits in UTC; a scan of 319 logged runs (results/ and cache/, pilots and stopped runs included) found no use of a test case before the first S1 run (2026-10-29 20:04 UTC, b8f2d20). The protocol (17:59), the calibration amendment (18:29) and the stable rule (19:03) precede it.
- `results/m7_supplement_analysis` (8d6373e): stable-rule paired tests (pre-specified horizon; S1 minimax - fixed -0.57, Holm 0.006) and K strata (exploratory; certification gain vs fixed -0.81 for K <= 3, -0.23 n.s. for K >= 5).
- `results/m7_overlap` (f1ac375, local GPU 16 min): projected bone overlap per S1 fragment in the clinical views; gross failures 5% / 14% / 26% by AP-overlap tertile (fragments >= 35 cm^3: 1% vs 27%); no policy differs within tertiles; non-gross coverage 91-92% in every tertile.
- `results/m7_robustness` (bb48cf1): the fixed protocol has 5 views but the pre-specified analysis censors at 7, so every comparison is repeated on a common five-shot horizon. S1: true endpoint minimax 3.68 vs fixed 3.70 (-0.02 [-0.38, 0.37]); no policy significantly sooner than fixed (gradient -0.38, Holm 0.14); local certification -0.52 (Holm < 0.001; pre-specified -0.67); first certificates false (local) minimax 11/38, fixed 9/35, D-opt 6/41, gradient 4/37; stable rule 1/29 and 3/24; shots to a correct certification (stable, exploratory) minimax 4.88 vs fixed 5.25 (-0.37 [-0.62, -0.13], Holm 0.043), random -0.38 (0.039), max angle -0.87, E-opt -0.28 (0.032), ties with A-opt, D-opt, EIG, gradient; stable-rule certification vs fixed -0.30 (Holm 0.18; pre-specified -0.57, 0.006). Flags blocked 93 S1 certifications, 85 false. Gross rate 40% at shot 1 (depth from the prior), 14% later. S4: every policy but random certified every trajectory, none falsely; minimax fewer shots than random on 5/5 specimens, never more than any baseline; at 2 views minimax certified 80% vs PolyPose pairs 40%. Oracle basin on the common horizon: minimax - fixed +0.10 n.s., D-opt fastest (2.57, Holm 0.50 vs fixed); failure cost 0.43-1.43 shots.

Paper (`paper/`, 10 pages, abstract 250 words):
- Tables on the common horizon (S1, S4) with false stops and correct certification; S1 paired table with three endpoints; S2/S3, the oracle table and the fragment-volume figure moved to the supplement; decision-time figure dropped (numbers in the discussion).
- Fig. 3: stable-rule correct certification and true error, each policy drawn to its last shot. Fig. 5: labels fixed.
- Methods: residual temperature s with tau = gamma s; candidate score covariance s H_v (the code's; the draft's tau H_v was off by gamma); threshold delta; W_k; noise amplitude eta; mu_0 defined; calibration population and alpha; ambiguity rule and its fallback (ln 20 flagged 3.2% of correct calibration fragments); MC validation scope; untracked camera confinement.
- Experiments: hypotheses H1-H4 defined; analysis horizon; exploratory analyses listed; definitions; S2 deviation disclosed; geometry (SID 769 mm, 210 mm field, 1.6 mm pixels at 128 px); inverse-crime wording corrected (same ray marcher on a physically resampled CT, half step); realism numbers (large fragments 0.45 vs 0.45 mm real) via macros; real-image alpha range 3.76-9.39.
- Related work: Matta grades are acetabular, measured on radiographs (Matta 1996 with Verbeek 2017); pelvic-ring grades (Matta and Tornetta 1996) are coarser; Alemdaroglu's 29.5 shots with a pedicle-axis view. New bib entries verified (refs_notes.md).
- Results, discussion, introduction, conclusion, abstract restated to the supported claims: earlier certification within the protocol's five shots under the local rule (but a quarter of first certificates false); with the stability check false stops rare and a smaller (exploratory) advantage; no criterion reached the true endpoint significantly sooner; wrong basins the limiting failure.
- `paper/supplement.tex` (11 pages): protocol record and deviations (incl. the unrecorded deviation that the brief's intact CTs with synthetic fractures were never used), pre-specified analysis, S2/S3, 1/3 mm, strata, selected views, real images per specimen and start set, oracle table, GPU reproducibility, validation across simulators and calibration, first S2 run, configuration. IEEE TMI accepts no supplementary text or figures; it serves MedIA or the code release.

Not done (needs new runs or the human): oracle view selection, certificate ablations that need the covariances (alpha = 1, CRB x alpha, gamma = 1), block-diagonal minimax (H4), displacement-range sensitivity; authors; the human's confirmation of the restated claims and of the title.

## 2026-10-31 — Certificate ablations, predictor comparison, second view; MedIA version (two-column)

The human accepted the restated claims ("do whatever you recommend") and chose Medical Image Analysis (two-column). Analyses (exploratory, no new registrations; DECISIONS 2026-10-31):
- `results/m7_predictor_comparison` (c660b58; calibration split): all five logged predictors, calibrated by the planner's rule, cover 93-94% of held-out non-gross fragments; the spectral sandwich (the planner's) gives the narrowest bounds (median 1.53 mm) and most certifications (26, 6 false); Bayesian CRB white 1.58 mm, 21 (5); CRB kappa 1.81 mm, 17 (4). Uncalibrated (alpha = 1) the spectral sandwich covers 74%.
- `results/m7_certificate_ablation` (c660b58; local RTX 5070, 18:00-19:3x local time, 4086 unique S1 registrations): recomputed posteriors reproduce the logged bounds (median relative difference 0.04%, 99th percentile 1.3%). alpha = 1: bounds x0.66, coverage 65% (calibrated 83%), local-rule false stops of minimax 25/52 (11/38), stable rule 3/37 (1/29), shots to a correct certification 4.87 (4.88): the stability check protects the stop decision even uncalibrated. Block-diagonal H and V: no bound changes by more than 6.3% (99% within 3.0%), coverage and certification identical: the inter-fragment coupling is negligible in these scenes; H4 not supported.
- `results/m7_second_view` (S1): after AP + the policy's second view, true worst <= 2 mm in 32% (minimax), 43% (protocol inlet), 47% (gradient), 38% (D-opt), 28% (random), 7% (max angle) of cases; registered second views 15-30 deg from AP 41%, >= 45 deg 21%; best registered second view 68%, best of the 5 random draws 53% (most of the gap is selection on noisy outcomes).
- References added and verified: Kybic 2010, Risholm et al. 2013, Smith and Winkler 2006, Varnavas et al. 2015. README.md (M9 packaging).

Paper: converted to Elsevier elsarticle (two-column, author-year, `elsarticle-harv`); git tag `tmi-v1` keeps the IEEE TMI version. The main paper now holds all four settings, the fragment-volume figure, a "Components of the certificate" subsection (predictor and ablation tables), real images per specimen, the second view (table, selected-views figure), the oracle table and reproducibility; appendices: protocol record and deviations, pre-specified analysis, configuration. New discussion paragraph "What makes the certificate reliable" (calibration makes the bounds valid, the stability check makes the stop reliable, the full coupling does not matter here). Supplement (6 pages) holds the rest. Submission files: `paper/highlights.txt`, `paper/novelty_statement.txt` (264 words), `figures/graphical_abstract.*` (13 x 5 cm). Paper 17 pages two-column. Open for the human: authors and affiliations, end statements (competing interest, CRediT, generative-AI declaration, acknowledgments), code URL, the earlier-work part of the novelty statement.

## 2026-10-31 — MedIA manuscript: new overview figure, authors and statements, appendix float order

Human requests: a richer Figure 1 with real visualisation; fix appendix tables drifting past the references; authors Bowen Xiang (corresponding, bowen.xiang@vanderbilt.edu) and Michael Miga, Department of Biomedical Engineering, Vanderbilt University; no competing interest; CRediT (Xiang: everything; Miga: writing, review and editing); code to be public later.
- Figure 1 (`figures.py fig1`, data `experiments/fig1_overview.py` -> results/fig1_overview, meshes in cache/fig1_overview): the loop on the figure-2 case pengwin031 with (a) 3D surfaces of the segmented CT (posterior view, oriented as the images), (b) C-arm geometry, (c) AP image with registered fragment outlines, (d) calibrated per-fragment bounds vs delta, (e) certification rule, (f) predicted worst-fragment bound over 361 candidates with the minimax choice, (g) predicted bounds after that view; fragment colours (Okabe-Ito, by volume F1-F5) shared with Figure 2.
- Appendix floats: `placeins` \FloatBarrier after the end statements, between appendices and before the references; table counters reset per appendix (Table A.1, B.1-B.3, C.1); float parameters raised so results floats sit near their text. "Appendix Appendix" (elsarticle prints the word) fixed.
- Full read-through: one claim corrected (uncalibrated coverage depends on the covariance form; only after calibration do all forms cover alike).
- Generative-AI declaration drafted (Claude for code and text; authors take responsibility); funding statement left for the human.

## 2026-10-31 — Failure detection; paper reframed around trust

- `results/m7_failure_detection` (commit 1b9c3c9, local, no GPU): fragment registrations from shot 2 on, each (case, path) once. S1 14,864 (14% gross > 5 mm), S3 1,788 (9%), S2 1,790 (28%). S1 AUC: ambiguity 0.85 [0.83, 0.87], instability 0.85 [0.83, 0.87], bound 0.84, prior distance 0.84, start disagreement 0.83, local misfit 0.75. Flags 41% / 98% (sens / spec), instability 78% / 79% (shot 2 85% / 31%, from shot 3 75% / 89%), either 86% / 79% (from shot 3 83% / 89%). Confident failures (gross with bound <= 2 mm) 32% of gross; caught by flags 32%, instability 86%, either 89% (S3 37 / 81 / 84%, S2 72 / 90 / 95%). 56% of instability alarms on correct fragments come at shot 2 and 93% follow a previous estimate off by more than the current bound. Registrations with every bound <= 2 mm: 1,652, of which 13% contain a gross fragment; flags or instability catch 90% of these.
- False stops pooled over all S1 policies: local rule 106/468 (23%), stable rule 23/368 (6%); S3 10% -> 3%, S2 21% -> 9%, S4 0/140.
- Paper (MedIA): new title "When can multi-fragment 2D/3D registration be trusted? Calibrated certification and uncertainty-driven view planning for pelvic fracture fluoroscopy"; abstract (250 words), introduction, results (new subsection, Fig. fig9 and Table tab_detection), discussion, conclusion, highlights, novelty statement (293 words), graphical abstract rewritten (DECISIONS 2026-10-31). 20 pages two-column, no unresolved references.

## 2026-10-31 — Review controls: stop rules and detection controls; claims corrected

- `results/m7_stop_rules` (commit 7c83e33, local CPU): S1 840 trajectories (10 policies, random 5 seeds), common five-shot horizon, 2 mm. First certificates false / certified (correct): local 106/468 (362), 23% [16, 29]; local without stops before shot 3 99/468 (369), 21%; two consecutive local certificates 31/325 (294), 10%; stable 23/368 (345), 6% [4, 10]; per-policy false share local 11-57%, stable 0-20%. S3 local 10% -> stable 3%; S2 21% -> 9%; S4 0 under every rule. Minimax correct first certificates: stable 28/60 vs protocol 21/60.
- `results/m7_failure_detection` re-run (same commit): unscaled shift AUC 0.91 [0.90, 0.92] (instability ratio 0.85); confident stratum (bound <= 2 mm: 10,846 fragment registrations, 679 gross): shift 0.94, instability 0.92, prior distance 0.91, ambiguity 0.88, start disagreement 0.87, misfit 0.84, bound 0.81. At the flags' specificity (98%): prior distance 45%, ambiguity 40%, shift 25%; at the stability check's (79%): shift 86%, ambiguity 81%, instability 78%. Minimax-reached registrations (1,105): AUC 0.84-0.92. Registrations with case bound <= 2 mm: 1,652, 218 with a gross fragment (90% caught), 304 of 1,434 correct ones blocked (21%).
- Paper revised accordingly (DECISIONS 2026-10-31 "Internal review of the trust framing"); abstract 249 words; 20 pages.

## 2026-11-01 — Outside review response; S5 launched

- Analyses (commit fc507ce): `results/m7_stop_rules` (three-way outcomes, exact CIs, equal-weight pooling, matched-acceptance rules: S1 at 368 certificates false shift 19 (5%), stable 23 (6%), ambiguity 37, start disagreement 46, prior distance 48, misfit 54; minimax local 27/11/22 correct/false/none, stable 28/1/31, exact CI of 1/29 0.1-17.8%; equal-weight false share 25% -> 7%), `results/m7_failure_detection_2mm` (failure > 2 mm: 19% of fragment registrations from shot 2; shift AUC 0.90, among bounds <= 2 mm 0.93 vs bound 0.83), `results/m7_alpha_scaling` (deployed vs sqrt(alpha)-scaled bounds: median ratio 0.98 from shot 2, 0.68 at shot 1; non-gross coverage 91.4% vs 91.9%).
- S5 sizing on dev cases (`results/m7_seg_error_check`, commit da6e426): boundary SD 2 mm -> median Dice 0.88, persistent residual 0.004 of image variance in the fragments' footprint (real residual 0.146). S5 launched 2026-10-31 23:10 local, `tools/cloud/queue.py jobs_local/s5.tsv --per-gpu 2` (commit d140444), 15 cases into results/m7_segerror_parts.
- Paper revised (DECISIONS 2026-11-01 "Outside review"); 22 pages; abstract 250 words; novelty statement 298 words.

## 2026-11-01 — S5 finished: reading (b); paper updated

- S5 queue: 15 cases, all rc 0, 35-114 min per case (1068 job-minutes), 2026-10-31 23:10 CDT to 2026-11-01 07:12 CST (9.0 h wall clock), local RTX 5070 with 2 jobs; 13 parts at commit 03403b1 and 2 at d140444 (no study code changed between them); merged into results/m7_s5 (commit 4755dda).
- results/m7_s5_compare (pre-stated): stable 6/28 false (21%) vs S1 same cases 3/31 (10%); local 12/40 vs 8/43; non-gross coverage 86.4% vs 90.1%; gross 18% vs 19%; shift AUC 0.88 both. Reading (b), degraded.
- results/m7_s5_paired (post hoc): identical views, gross unchanged (20%), within 5 mm median 0.63 -> 0.69 mm, > 2 mm 6.1% -> 8.2%, coverage 91.5% -> 88.7%; false-share difference stable +12 points (CI -1 to +28).
- Paper: Results 5.4 "Model error shared by all views (exploratory)" with Table 4; abstract (250 words), introduction, discussion (fourth caution), limitations (i)/(iii), conclusion, appendix deviation (x), supplement section S5 (false certificates; identical-view comparison by Dice, volume, shot); protocol record re-run (S5 decision row; America/Chicago times). Detection table column spacing tightened (it was 28 pt too wide). Main 23 pages, supplement 7; no undefined references.

## 2026-11-01 — Figures 1 and 2 redesigned

- Figure 1 (concept: setting, confidently wrong bounds, evidence across views, loop with Q1-Q3) and Figure 2 (method on case 031: image formation, registration, rendered derivatives, planning, logged certificate trajectory) replace the old overview and planning figures (DECISIONS 2026-11-01 "Figures 1 and 2 redesigned"). Assets: experiments/fig_method_assets.py -> results/fig_method (about 1 min on the RTX 5070). Paper 23 pages; no undefined references; protocol table set in footnotesize (the S5 row had pushed Appendix A to the page edge).

## 2026-11-03 — Submission package for Medical Image Analysis

- Guide for Authors checked item by item (DECISIONS 2026-11-03); manuscript revised after an independent proofread; 23 pages, supplement 7, abstract 248 words, no undefined references, tests 125 passed.
- submission/ (git-ignored): Manuscript.pdf, LaTeX_source.zip (flat, compiles standalone), Figures/Figure_1-7.pdf, Highlights.docx, Graphical_abstract.tif/.pdf, Supplementary_material.pdf, Statement_of_Significance.docx, Vitae.docx, Cover_letter.docx, README_submission.md (upload map and the authors' remaining items: declarations tool, Q1/Q2/Q3 conflicts/Q14/Q16, Miga's vita, funding, AI wording).

