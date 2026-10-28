# Decisions

Each entry: date, decision, reason. Scientific decisions that change the paper's claims need human sign-off (marked **[human]**).

## 2026-10-27 — Runtime: WSL2 Ubuntu 24.04 for the main env
- Decision: run all Python (main env `x1`, and later `deepdrr-env`) inside WSL2 Ubuntu on the local RTX 5070 (12 GB, sm_120). Code lives in `C:\BoneReg` (= `/mnt/c/BoneReg` in WSL) so it is visible from Windows.
- Reason: nanodrr's Triton backend is Linux-native (Triton on Windows is an unofficial fork); DeepDRR needs Linux + CUDA + cupy; and a rented cloud GPU will be Linux, so the same commands carry over.
- Consequence: conda envs live in the WSL filesystem (`~/miniforge3/envs/x1`); file I/O to `/mnt/c` goes through 9P (slower for many small files). Revisit if data loading becomes a bottleneck (option: keep data under `~/x1data` in WSL and symlink).

## 2026-10-27 — Local GPU for development and small runs
- Decision: develop, unit-test, and run small/medium jobs on the local RTX 5070 (12 GB). Only rent a 24–48 GB GPU (with human approval) when a job does not fit in memory or would take too long locally.
- Reason: free, already available; the brief's 150 GPU-hour budget is reserved for rented time. Local GPU hours are still logged in `progress/COMPUTE.md`.

## 2026-10-27 — DeepFluoro geometry conventions (M1)
- Decision: (1) use proper nanodrr cameras derived from the xvr-data diffdrr poses; (2) flip real images, 2D masks and 2D landmarks vertically at load time; (3) principal point at the detector centre (x0 = y0 = 0); (4) render the CT with its affine shifted by +0.5 voxel.
- Reason: (2) real images match the vertically flipped DRR (NCC 0.82–0.94 vs ≤ 0.6 otherwise); (3) the original HDF5 intrinsic matrix puts the principal point at the detector centre, and with x0 = y0 = 0 the 3D landmarks reproduce the HDF5 2D landmarks to 0.001 px (median; 0.707 px with xvr-data's values); (4) without it, GT renders are offset 4–6 px from the real images and 2D segmentations, and a least-squares 3D shift is ≈ +0.5 voxel on every subject while poses and landmarks are mutually exact. Full evidence: `results/m1_geometry_vs0.5` vs `results/m1_geometry_vs0.0`.
- Consequence: our DeepFluoro GT is consistent with the real images at sub-pixel level; any registration error we report is not inflated by a 0.6–0.9 mm convention offset. To be stated in the paper's methods (data section).

## 2026-10-27 — Real-image preprocessing: xvr's log-linearisation
- Decision: default `mode="xvr"` (crop 100 px, min-max to [0,1], log(max+1) − log(x+1)), as in the brief.
- Reason: against GT-pose DRRs it has higher NCC than a plain −log(I/I0) in 90% of 362 views (median 0.931 vs 0.921; `results/m1_geometry_vs0.5`). The −log variant stays available (`mode="neglog"`).

## 2026-10-27 — PENGWIN: what counts as a body (to settle in M2)
- Survey (`results/m1_pengwin_survey`): 3–8 bodies ≥ 2 cm³ per case (three main bones + fragments), 4.6 moving bodies per case on average if every non-anchor body moves. Only 18 of 275 minor fragments are < 2 cm³.
- Open: whether an uninjured contralateral hip bone should move relative to the sacral anchor (SI joint intact) or be merged with the anchor. Affects K and the realism of the displacement model; to be decided with the human before M4 (scientific choice).

## 2026-10-28 — PENGWIN anchor and moving bodies **[human]**
- Decision (human sign-off 2026-10-28): the anchor is the main sacral piece merged with the main piece of the least-injured hip bone, held fixed. Every other piece ≥ 2 cm³ moves, including the other hip bone's main piece even when it is not fractured (models SI-joint / pelvic-ring disruption). Ablation: "all bodies move" (anchor = main sacral piece only).
- Main piece of a group = its largest label by volume (PENGWIN annotates 1/11/21 as main; disagreements are logged).
- Least-injured hip: the hip group with fewer pieces ≥ 2 cm³; tie → the group whose main piece holds the larger fraction of the group volume; tie → left (logged).
- Pieces < 2 cm³ (brief 4.2: "merge or ignore"): merged into the labelled piece they share the most face-adjacent voxels with; if they touch no other piece they stay static in the background. Counts are logged per case.
- Reason: an uninjured hip bone attached to the sacrum through an intact SI joint does not move independently; moving it would add unrealistic bodies. The anchor follows the brief's "largest piece of the least injured side".

- Outcome on all 100 cases (`results/m2_pengwin_bodies`, commit 9f309c0): 357 moving bodies (mean 3.57 per case; histogram 1:1, 2:14, 3:35, 4:29, 5:19, 6:2); ablation 457. Least-injured hip: left 50, right 50 (4 ties on piece count, broken by main-piece fraction). Small pieces: 11 merged into a touching piece, 7 left static. The largest piece of every group is the annotated main label (1/11/21) in all cases.

## 2026-10-28 — Synthetic C-arm source-to-isocenter distance: 769 mm
- Decision: synthetic scenes use SID = 769.2 mm (median over the 6 DeepFluoro specimens of each specimen's median source-to-pelvis-centroid distance; pelvis = labels 1, 2, 3, 4, 7), isocenter = centroid of all labelled bone, SDD 1020 mm, 1436 px at 0.194 mm (`x1nbv.scene.carm`).
- Reason: brief 4.3. DeepFluoro principal rays do not meet at one isocenter (median miss distance 33–58 mm per specimen around the least-squares point), so the mechanical isocenter is not recoverable; the source-to-pelvis distance is what sets magnification. All views: median 747 mm, p10–p90 674–806 mm (`results/m2_carm_geometry`, commit 9f309c0).
- Consequence: magnification 1.33; the 1436 px detector covers about 210 mm at the isocenter, so peripheral fragments can fall outside some views (seen in an M2 development check: a 2 cm³ piece 116 mm inferior to the bone centroid projected at or beyond the detector edge in most of 5 views). Revisit in M4/M6 (FOV-aware candidates or isocenter shifts) if this limits certification.

## 2026-10-28 — Renderer settings and M2 check thresholds
- Ray sampling: n_samples per volume = ceil(box diagonal / step), step = min CT spacing. At this step the identity check error is ≤ 9e-5 (relative L2); a 4× finer step brings it to ≤ 3e-6, so the residual is quadrature (`results/m2_multibody`).
- Moved-CT reference: the brief asks for NRMSE < 1% vs a physically resampled CT. We also report the error relative to the motion-induced change, only where the moved bodies are visible (signal ≥ 1e-3 of the image; `experiments/m2_summarize.py`), because that ratio is meaningless for bodies outside the detector.
- Gradient check (brief gives no number): float64 torch backend vs central FD (h = 1e-5) relative error < 1e-3; Triton float32 vs FD (h = 1e-3 rad, 0.1 mm) relative error < 5%.
- Physically moved volumes (M2 reference, DeepDRR input in M4) are resampled trilinearly onto the CT grid padded by 40 mm, so bones cut by the CT field of view (DeepFluoro femurs) are not truncated when moved.

## 2026-10-28 — Registration loss: gmNCC on globally standardized images
- Decision: from M3 on, the loss is xvr's gmNCC applied after standardizing each image to zero mean and unit (population) std over the whole image (`GMNCC(standardize=True)`).
- Reason: every NCC term divides by sqrt(variance + eps), eps = 1e-5 in absolute units. Measured images (DeepDRR, light simulator with random gain/offset, xvr-preprocessed real images) and DRRs differ in scale, so eps would down-weight patches differently per case. After standardization eps is a fixed 1e-5 of the global variance and the loss is exactly invariant to gain and offset of either image (the brief's "by construction" claim then holds exactly). Otherwise identical to xvr's gmNCC (`standardize=False`, still tested equal to xvr).

## 2026-10-28 — Detector supersampling 2x for registration and Fisher information
- Decision: render 2 x 2 rays per pixel and average them (`MultiBodyRenderer(supersample=2)`) for registration, Jacobians and Fisher information at the planning resolution (128 px).
- Reason: a pixel of the measured image is an area integral (detector pixel, then area downsampling from 1436 px), while a single-ray DRR pixel point-samples the volume. At 128 px a pixel spans about 1.6 mm at the isocenter, more than a CT voxel, so single-ray renders alias voxel-scale structure and their pose derivatives are rough. In M3 development (DeepFluoro subject 01, 128 px) the gradient-volume and FD Jacobians agreed with a minimum per-column cosine of 0.885 with single rays and 0.973 (2nd-order stencil) / 0.983 (4th-order) with 2 x 2 rays; 4 x 4 gave 0.993. Cost: 4x rays (a 128 px render then costs about as much as a 256 px one; still ms).
- Consequence: M2's checks used single rays; they compare ray integrals exactly and are unaffected.

## 2026-10-28 — Jacobians: FD primary, gradient volumes as the cheap variant
- FD (central, 1e-3 rad / 0.1 mm, Triton float32) is the production Jacobian: it differentiates the trilinear render that registration fits; vs exact reverse-mode jacrev 3.3% relative difference (float64 and Triton agree) in development, from kinks of the trilinear interpolant averaged over ±h.
- Gradient-volume Jacobians use 4th-order central differences (6 renders per body vs 12 for FD; about 2x faster). They differentiate a smoothed field, so they agree with FD up to voxel-scale detail; kept as the ablation "FD vs gradient-volume".

## 2026-10-28 — Noise-aware linearization of the NCC-family loss
- Finding (M3 development, one PENGWIN case, 3 views, 50 Monte Carlo draws, noise 23% of image std): the sandwich covariance of the gmNCC estimator linearized at the noise-free image over-predicted the empirical covariance (mean-squared-TRE ratios 0.59–0.94). Cause: each NCC term divides by the measured image's own patch std, which noise inflates; at y = x low-contrast patches (above all in the Sobel term) get full weight although their measured variance is mostly noise.
- Decision: predicted covariances use the loss linearized around a noisy measurement: the expected noise variance is added to the y-side variances before differentiating (`fisher.noise_aware`; Sobel channels see 12x the white-noise variance). Each patch's Hessian and score then scale by sqrt(q / (q + s^2)). The closed form matches autodiff to 1e-9. The noise variance comes from residuals at convergence in practice (5.5 "noise scale").

## 2026-10-28 — M3 gate thresholds (fixed before the logged runs)
- (a) FD (brief steps, float64) vs jacrev at 48 px (x2 supersampling): max relative Frobenius difference < 5% over all cases. Gradient volumes vs FD (Triton, 128 px): cosine > 0.9 for every column whose norm is >= 5% of the strongest column of the same body and view (rotation columns expressed per 50 mm of lever arm, i.e. per rad / 50); near-null columns (depth in a frontal view, spin of round pieces) reported separately with the fraction above 0.9.
- (b) Closed-form Gauss-Newton Hessian vs FD Hessian (central differences of the autograd gradient, h = 1e-3 rad / 0.1 mm, float64, 64 px) of sum_v (1 - NCC) and of sum_v (1 - gmNCC) at the noise-free optimum: relative Frobenius difference < 5% with rotations scaled by 50 mm; generalized eigenvalues reported.
- (c) Monte Carlo (200 draws, 3 PENGWIN cases with every body in all 3 views, 128 px): main level noise std = 5% of each view's image std. Pass if, for gmNCC with the noise-aware sandwich, tr(S_pred^{-1} S_emp)/p and every body's mean-squared-TRE ratio lie in [0.8, 1.2]; same check for global-NCC registration vs the profiled CRB. Other noise levels (2%, 10%, 20%; 100 draws each) reported. Sampling error of a variance-level ratio with 200 draws is about 5–10%. Registrations stop when the step falls below 1e-3 of the predicted error scale (agrees with tight convergence to ~1e-3 relative in development).
- (e) Bodies visible in both views (projected in-plane signal >= 10% of the strongest body in that view): one frontal view gives a translation-information eigenvalue ratio < 1e-2 with the weakest direction within 10 deg of the ray through the body centroid; a second view about 30 deg away raises the weakest eigenvalue >= 10x.

## 2026-10-28 — M3 Monte Carlo coverage: hold out-of-view bodies static (amendment after the logged run)
- What happened: the pre-registered rule (3 PENGWIN cases with every moving body's centroid inside a 10% detector margin in all 3 views) admitted only 1 of the 10 candidates (pengwin004, 4 bodies); the logged run `results/m3_monte_carlo` (commit 1b2ea83) therefore covers one case. It passed (see LOG).
- Decision: extend coverage with the rule "bodies whose centroid is outside the margin in some view are held static (background, known); use the case if >= 2 bodies still move" (`--freeze-invisible`, `fragments.restrict_plan`). In candidate order this rule selects pengwin002 (2 of 4 bodies move), pengwin004 (all 4, identical to the first run: same plan, views and noise seeds), pengwin008 (2 of 3). The extension run `results/m3_monte_carlo_ext` covers 002 and 008; pass thresholds unchanged ([0.8, 1.2] for the trace ratio and every body's msTRE ratio, gmNCC noise-aware and NCC vs CRB at 5% noise).
- Reason: a body outside a view carries no information there, so freezing it removes an unidentifiable direction without changing what is tested (the predicted vs empirical covariance of the moving bodies). The peripheral-fragment FOV issue itself is a planning question (M4/M6, see the SID entry).

## 2026-10-28 — M3 gate (e): second-view criterion failed on two DeepFluoro femurs; cause is detector truncation
- What happened: in `results/m3_fisher_checks` (commit 1b2ea83) the one-view part of (e) (the brief's sanity check) passed for all 38 visible bodies, but the second-view part I added (gain >= 10x) failed for 2 of 37 bodies: DeepFluoro 04 femur L (gmNCC 5.8x, profiled 2.9x) and 05 femur L (5.4x, 5.7x). Every PENGWIN body gained >= 40x. The pre-registered flag `e_depth` stays false; thresholds are not changed after the fact.
- Diagnostic (`results/m3_depth_diagnostic`, commit d0b3ce8, `experiments/m3_depth_diagnostic.py`): with the same view pairs on a detector twice as wide (same pixels, no truncation) every eligible femur gains >= 24.6x (10 of 10). On the real detector, femur 04-L has 10.8% and 05-L 3.8% of its projected signal on the second view's detector. The gate's `visibility` (signal relative to the strongest body in the view) hid this, because the other femur was also mostly off the detector.
- Second finding: for elongated bones the axis of the second view matters. Wide detector, 30 deg: rotations about S-I give femur gains with median 77–87x (min 30–47x); about L-R, median 19–33x (min 9.7–21x). The femurs are elongated along S-I (principal-axis ratio 1.7–4.7), and an L-R rotation mixes depth with that weakly observed in-plane axis. PENGWIN pieces: LAO 30 median 154x vs cranial 30 median 92x (gmNCC).
- Consequence: no code change. View planning must model the detector field of view (truncation removes information), which the information matrix already does when the full-resolution Jacobian is used; candidate generation in M4/M6 must allow isocenter shifts or FOV-aware candidates (see the SID entry). Paper: motivates that which second view is added matters, not only how far it is.

## 2026-10-28 — M3 gate (c): one body below 0.8 in the extension; confirmation run with fresh noise (rule fixed before the run)
- What happened: `results/m3_monte_carlo_ext` (commit d0b3ce8) fails (c) for gmNCC noise-aware at 5% on one of 4 bodies: pengwin002 right_hip:21 (255.7 cm³) msTRE ratio 0.792 (trace ratios 0.960 and 0.976 pass; every other body 0.98–1.02; NCC vs CRB passes, 0.92–0.99). The same body at 2/10/20% noise (100 draws each) gives 1.07, 1.07, 0.98. The pre-registered flag `c_gmncc_noise_aware` of that run stays false.
- Checked (no logged number depends on it): all 200 draws stopped on the step rule (largest final gradient 4.0e-6) (one took 49 iterations, the median 13); Newton and L-BFGS agree to 0.18% on the first draw. The low value sits in the body's A-P translation (its weakest direction), whose RMS scales 2.0x from 2% to 5% and 2.3x from 5% to 10% (prediction: 2.4x, 1.9x). Unconverged draws, which start at the truth and would shrink the error, are ruled out.
- Sampling error: `experiments/m3_mc_uncertainty.py` (logged, `results/m3_mc_uncertainty`) rebuilds the per-draw msTRE from the saved poses. In the development run of that script the ratio's standard error is 0.050 (z = -4.2), more than sampling alone explains at 200 draws, so the cause is not settled.
- Decision: one confirmation run `results/m3_monte_carlo_confirm`: pengwin002, gmNCC, 5% noise, 1000 fresh draws (`--seed 1`), same surface targets (`--target-seed 0`), everything else as the extension. Rule, fixed now: if right_hip:21's msTRE ratio lies in [0.8, 1.2] and within 3 model standard errors of 1 (`mstre_ratio_se_model_1`), the 200-draw value is read as a sampling extreme and the noise-aware prediction as validated for M3; otherwise the prediction has a systematic error for this body and M4 waits for the cause. Both runs are reported either way.
- Outcome (LOG.md): right_hip:21 1.012 (model SE 0.029, z = 0.41); the rule is met. The extension's flag stays false in its own summary.
- Also fixed (bookkeeping only): `replicates.csv` of the MC runs wrote the final loss value into the `loss` column (dict merge); now `loss_value`. Older files are read by row order, which the script fixes and the uncertainty script checks.

## TODO (open)
- [ ] M5: choose the planner's error predictor. M3: the gmNCC sandwich (noise-aware) matches MC without inflation, while the CRB under-predicts gmNCC by 1.9–3.3x (trace), 1.6–4.5x per body, so one scalar alpha (brief 5.6) would leave per-body miscalibration. Compute both on the calibration cases and decide there (sandwich main, CRB x alpha as the brief's baseline is the default); the human decides if it changes the paper's framing ("Fisher information" vs "estimator covariance"). Sandwich cost: score matrix by autodiff 67 ms/view, closed form open.
- [ ] M4: check DeepDRR's voxel-centre convention against nanodrr's before using it for measurements (a half-voxel offset would masquerade as registration error, as in M1).
- [ ] Justify displacement ranges (rotation 0–10°, translation 0–15 mm) from fracture-displacement literature (Section 4.3).
- [ ] Justify C-arm repositioning error (1–2°, 2–5 mm) from literature.
