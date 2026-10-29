# CLAUDE.md — Project X1 "Where to Shoot Next"

Source of truth for goals and milestones: `docs/PROJECT_BRIEF.md`. Progress: `progress/LOG.md`. Decisions: `progress/DECISIONS.md`. Compute: `progress/COMPUTE.md`.

## Environment
- All Python runs in **WSL2 Ubuntu 24.04** (not native Windows). Repo is `C:\BoneReg` = `/mnt/c/BoneReg` in WSL.
- Main env: `~/miniforge3/envs/x1` (Python 3.11.18, torch 2.14.1+cu130, triton 3.8.0, nanodrr 0.1.7, diffdrr 0.6.1, xvreg 0.1.0). Frozen list: `progress/env_x1_freeze.txt`.
- Run from Windows Bash tool:
  `wsl -d Ubuntu -e bash -lc 'cd /mnt/c/BoneReg && ~/miniforge3/envs/x1/bin/python -m pytest -q'`
  (pipe through `tr -d '\0'` to strip NULs from wsl output).
- GPU: local RTX 5070, 12 GB, sm_120 (Blackwell). Needs CUDA ≥ 12.8 builds; cu130 wheels work.
- Package sources to read before using an API: `~/miniforge3/envs/x1/lib/python3.11/site-packages/{nanodrr,diffdrr,xvr}`.
- `deepdrr-env` (`~/miniforge3/envs/deepdrr-env`, Python 3.10): deepdrr 1.2.2, cupy-cuda12x, **cuda-python 12.x (13.x removed `cuda.cudart` → ImportError)**, **torch from the cu128 index** (PyPI torch is cu130 and needs cuda-bindings ≥ 13), numba (undeclared dependency), numpy < 2. Freeze: `progress/env_deepdrr_freeze.txt` (pip only). GPLv3: never import from x1nbv; exchange files only via `tools/deepdrr_render.py`. **Renders on the RTX 5070 (M4)**: DeepDRR compiles kernels with nvcc at runtime; nvcc 12.8 comes from conda-forge (`mamba install -n deepdrr-env -c conda-forge --freeze-installed cuda-nvcc-impl=12.8 cuda-cudart-dev=12.8 cuda-version=12.8`; the pip nvcc wheel has no nvcc driver); the tool preloads libnvrtc and sets CUDA_PATH. EGL works in WSL2.
- **DeepDRR 1.2.2 facts** (tool docstring has file:line citations): it samples volumes at IJK − 1 (renders shifted +1 voxel, ~10 px at 1436 px) — `tools/deepdrr_render.py` fixes it (pad + affine shift; vs nanodrr ≤ 0.001 px, `results/m4_deepdrr_geometry`). `step` is in **mm**, not voxels. Scatter removed (we add SPR × blurred primary before noise). `add_noise`: Poisson on photon_count × photon_prob, then a 3×3 kernel (noise spatially correlated). I0 = 49.2449 keV (90KV_AL40), uniform. Air (−1000 HU) has 0.001 g/cm³ inside the CT box only (faint box edge ≤ 0.0065 in −log).

## Units and conventions
- Lengths in **mm**, angles in **radians** inside our code (nanodrr's `make_rt_inv` takes **degrees**, ZXY Euler — convert at the boundary).
- World frame = the volume's affine as loaded by torchio (`ScalarImage.affine`), which is **RAS+** for NIfTI. nanodrr does NOT recenter volumes (DiffDRR does by default) — never mix the two without converting.

## nanodrr 0.1.7 facts (verified from installed source, 2026-10-27)
- `Subject.from_filepath(image, label, max_label=None, convert_to_mu=True, mu_water=0.0192, mu_bone=0.0573, hu_bone=1000)`.
  Stores HU in `_image_hu`; `.image` returns μ [1/mm] via `hu_to_mu` (piecewise-linear, clamps HU ≥ −1000 and μ ≥ 0).
  **With `convert_to_mu=False`, `.image` returns the stored tensor unchanged** → this is how we feed attenuation volumes (background μ_B, fragment excess μ_k) directly. Construct via `Subject(imagedata, labeldata, voxel_to_world, world_to_voxel, voxel_to_grid, isocenter, convert_to_mu=False)`.
  Tensor layout `(1, 1, D, H, W)` = torchio `(1, W, H, D)` permuted; `isocenter` = torchio `image.get_center()` (world mm).
- Camera frame: X-ray **source at the origin**, detector plane at **z = +SDD**; pixel (u = column, v = row) centers at +0.5; ray target = `sdd * K^{-1} [u, v, 1]`. So camera +z points from source to detector.
- `rt_inv` = **camera-to-world** 4×4 (B×4×4). `render(subject, k_inv, rt_inv, sdd, H, W, n_samples=500, soft_labels=False, orthographic=False, src, tgt, backend="auto")` → `(B, C, H, W)`; C = `n_classes` of the label map (1 if no label). Output = Σ μ·Δs (line integral, unitless).
- `DRR.from_carm_intrinsics(sdd, delx, dely, x0, y0, height, width)`; `k_inv` from `make_k_inv` (fx = sdd/delx, cx = x0/delx + W/2).
- `make_rt_inv(rotation_deg_ZXY, translation, orientation, isocenter)` = convert(...)@orient. Orientation matrices (camera→world rotation at zero angles): `"AP"`: beam (+z_cam) → world −y; `"PA"`: beam → world +y. Camera center = isocenter + R·translation.
- `Registration` pivot template: `pose = rt_inv @ pivot @ exp(so3_log rot, xyz) @ pivot_inv`, pivot = isocenter expressed in camera coords. (Perturbation is right-multiplied in camera frame about the pivot.)
- Backends: `"triton"` (fused; CUDA; fp32/16/bf16; **no double backward**; volume grads use atomics → nondeterministic), `"torch"` (grid_sample reference; double backward OK). `"auto"` picks triton on CUDA. Backends agree to ~1e-5.
- Fused kernel limits: one volume per call, int32 indexing (`numel < 2^31`). Batch of poses is fine.
- NCC metrics in `nanodrr.metrics`: `NormalizedCrossCorrelation2d(patch_size)`, `MultiscaleNormalizedCrossCorrelation2d(patch_sizes, patch_weights)`, `GradientNormalizedCrossCorrelation2d(patch_size, sigma=1.0)` (Gaussian blur σ then Sobel; output 2 channels). Uses population variance (`correction=0`) and `eps` inside the sqrt.

## DeepFluoro conventions (VERIFIED in M1 — read `x1nbv/io/deepfluoro_xvr.py` + `deepfluoro_h5.py` docstrings)
Always load through `x1nbv.io.deepfluoro_xvr` / `deepfluoro_h5`; never re-derive. Summary:
- World = xvr-data NIfTI affine A as stored (torchio). Its translation reuses the HDF5 LPS origin numbers unconverted — harmless, everything is relative.
- Camera: `rt_inv = T(c) @ E @ R_PA @ diag(1,1,-1)` with E the xvr-data diffdrr pose, c = torchio centre of the volume. Proper (det +1), source posterior, beam anterior. diffdrr's camera faces AWAY from the volume (its renderer integrates the whole line, so it never notices).
- Real images, 2D masks, 2D landmarks: **rows flipped** vs the DICOM (DICOM rows mirror a proper camera). Crop 50 px per side (1536 → 1436).
- Principal point **x0 = y0 = 0** (HDF5 K has cx = cy = 767.5 integer-centred). xvr-data's −0.097 mm is wrong by half a pixel.
- **CT rendered at A' = A @ T_vox(+0.5,+0.5,+0.5)** (`VOXEL_SHIFT`): with A as stored, GT renders are offset 4–6 px from real images; poses+landmarks agree exactly. Femur/pelvis renders use the same shifted CT.
- Fiducials (14) = HDF5 vol-landmarks exactly, order `FIDUCIAL_NAMES` (ASIS-l, ASIS-r, FH-l, FH-r, GSN, IOF, MOF, IPS, SPS; l before r). Projections reproduce HDF5 2D landmarks to < 0.003 px.
- Mask labels: 1 L-hemipelvis, 2 R-hemipelvis, 3 vertebrae, 4 upper sacrum, 5 L-femur, 6 R-femur, 7 lower sacrum (label 7 check: Dice vs 2D seg channel 7 in `results/m1_geometry_vs0.5/summary.json`).
- xvr subject ↔ HDF5 specimen: 01 17-1882, 02 18-1109, 03 18-0725, 04 18-2799, 05 18-2800, 06 17-1905. DICOM = HDF5 image rotated 180° when `rot-180-for-up` = 1.
- Femur displacement relative to pelvis in our world: `D = M P inv(F) inv(M)`, M = A inv(L) (LPS → world). Render femur with camera `inv(D) @ rt_inv`. Only on `*-femur-good-fov` views.
- xvr questionable views (exclude): subject01 003, 050; subject04 002, 004.
- `warp.txt` is not needed (xvr's initializer reframing).

## xvr 0.1.0 facts
- Built on **diffdrr**, not nanodrr (pose classes are `diffdrr.pose.RigidTransform`).
- `read_xray(filename, crop, subtract_background=False, linearize=True, reducefn="max")`: center-crops `crop` px total, rescales to [0,1], linearize = `log(max+1) − log(img+1)`; flips columns when DICOM `PatientOrientation == ['P','F']` and `PositionerPrimaryAngle < 0`.

## Multi-body scenes and renderer (M2; read module docstrings)
- `x1nbv.scene.volume.Volume(data[i,j,k], affine voxel->world)`: torchio spatial layout; `to_subject()` permutes to nanodrr's (1,1,k,j,i), `convert_to_mu=False`, 1-voxel dummy label (single class; saves memory). float64 render dtype → float64 geometry buffers too.
- Attenuation: `x1nbv.scene.cases` converts HU with nanodrr's `hu_to_mu` (same as nanodrr's own CT render). PENGWIN affines as loaded; DeepFluoro uses the +0.5-voxel corrected affine.
- `x1nbv.scene.fragments.decompose(volume, labels, plan)`: ring = 1-voxel 26-neighbourhood growth of each moving body into unlabelled voxels (contested voxels → body with most neighbours); f_soft = median over unlabelled voxels 3–5 mm from labelled bone; background has E_k set to f_soft; excess f_k = (f − f_soft)·E_k cropped with 10 mm margin. Voxelwise sum is exact. Static bodies (anchor, isolated small chips) stay in the background. Works for μ or HU.
- Body plans: `pengwin_body_plan` (anchor = main sacrum + main of least-injured hip; ablation `anchor="sacrum"`; pieces < 2 cm³ merge into the piece they touch most, else static); `explicit_body_plan` for DeepFluoro (Protocol A: femurs 5, 6 move; pelvis 1,2,3,4,7 static). `restrict_plan(plan, moving)` holds the other bodies static (e.g. bodies out of view).
- Renderer `x1nbv.render.multibody.MultiBodyRenderer`: body k at world pose T_k is rendered with camera `inv(T_k) @ rt_inv`. One nanodrr call per volume, batched over poses. n_samples per volume = ceil(box diagonal / step_mm), default step = min CT spacing (nanodrr spreads n_samples over the ray's chord inside the box). Poses composed in float64.
- Poses `x1nbv.reg.pose`: xi = (omega rad, t mm) per body, T = [R, c + t − R c] T0 with pivot c = current centroid (decoupled, not se(3) exp). First-order point motion omega × (q − c) + t.
- Loss `x1nbv.reg.losses.GMNCC` = xvr's gmNCC exactly (diffdrr metric definitions: patch NCC = mean over all stride-1 patches; Sobel without blur; eps 1e-5), but dtype-agnostic. Registration loss = 1 − gmNCC. **From M3 on use `GMNCC(standardize=True)`** (both images globally standardized first: exact gain/offset invariance; eps = 1e-5 of the global variance). `standardize=False` = xvr. `y_noise_var` is for the Fisher module only (keep 0 for registration).
- `resample_moved(..., pad_mm, pad_value)` builds the physically moved volume (reference and future DeepDRR input). Pad the grid (−1000 for HU, 0 for μ) when bones reach the CT edge (DeepFluoro femurs do), or moved parts are cut off.
- C-arm (`x1nbv.scene.carm.carm_rt_inv`): reference view source posterior, beam +A, rows → inferior, columns → patient right; orbital > 0 = LAO (about S), angular > 0 = cranial (about R).

## Jacobians and Fisher information (M3; read `x1nbv/fisher/*.py` docstrings)
- Jacobian layout (V, K, 6, H, W), columns (omega_x,y,z, t_x,y,z) in world axes about the body's current centroid; `fisher.flat` → (V, 6K, H, W). Perturbations about base poses: `jacobian.body_poses` / `current_pivots`.
- `jacobian_fd` (primary; Triton float32 OK; h = 1e-3 rad / 0.1 mm), `jacobian_gradvol` (6 derivative volumes per body in its reference frame, rendered with inv(T0) @ rt_inv, mixed by R0), `jacobian_autograd` (torch.func.jacrev, torch backend only; **chunk_size ≤ 16**: every VJP backprops through all samples, unchunked jacrev OOMs). FD differentiates the trilinear interpolant (what registration fits); gradvol differentiates interpolated central differences, so they differ on voxel-scale structure and near-null columns.
- Loss Hessians in closed form (`fisher.ncc_hessian`, `gmncc_hessian`): exact incl. eps (matches autodiff to 1e-9); with `standardize` the standardization's own curvature (O(eps/q)) is neglected (≤ 1e-4). Patch sums via box filters (avg_pool2d stride 1 / conv_transpose2d adjoint).
- **Noise-aware linearization** (`fisher.noise_aware(loss, rel_noise_var)`): NCC normalizes by the measured image's patch std, which noise inflates; linearizing at y = x over-weights low-contrast patches and over-predicts the covariance. Add the noise variance to the y-side variances (`y_extra_var`; Sobel channels × 12 for white noise).
- Covariance of the gmNCC estimator = sandwich H^{-1} (A Cov(n) A^T) H^{-1}, A = J^T d²L/dx dy (`score_matrix_autograd`). `profiled_information` = CRB with per-view gain/offset unknown. `schur_complement` for camera nuisance (`jacobian.camera_jacobian_fd`: whole-scene motion about a pivot).
- TRE: `fisher.tre` (A_q = [−[q − c]_×, I]); targets `scene.targets.surface_points` (marching cubes + farthest-point sampling).
- Local registration: `reg.register.refine_newton` (BFGS starting from the predicted Hessian + Armijo; reaches a zero gradient). `refine_lbfgs` stops early in flat valleys (up to 11% apart in xi, never at a lower loss; `results/m3_monte_carlo`).
- M3 gate facts (`results/m3_*`, LOG.md): FD vs jacrev ≤ 3.8% (per body ≤ 6%); gradvol vs FD cosine ≥ 0.92 on non-null columns; closed-form Hessian vs FD ≤ 1%; noise-aware gmNCC covariance matches MC (trace 0.96–1.02 at 5%, per body 0.98–1.05; one 200-draw excursion to 0.79 was 1.01 with 1000 fresh draws); the plain sandwich over-predicts (down to 0.6 at 20% noise); gmNCC's covariance is 1.9–3.3× (trace) the CRB, NCC attains it (0.95–0.97). A 200-draw msTRE ratio has SE 0.05–0.07.
- TRE helpers: `fisher.tre.tre_metric` (msTRE = xi^T M xi), `mean_square_tre_rel_se` (MC sampling error of an n-draw msTRE). MC `replicates.csv` from runs before the fix has the final loss value in its `loss` column; read by row order (`experiments/m3_mc_uncertainty.py`).
- **Field of view matters for depth**: DeepFluoro's detector shows only part of each femur (often < 50% of its projected signal, the contralateral femur often none); a truncated second view adds little depth information (`results/m3_depth_diagnostic`). Check (e)'s `visibility` is relative to the strongest body in the view, not the on-detector fraction. For elongated bones, a second view rotated about the long (S-I) axis gives about 3x the depth gain of one rotated about L-R.

## Synthetic scenes, measurements, registration (M4; read module docstrings)
- **Case split** `configs/splits/pengwin.yaml`: dev = the 10 M2/M3 cases (all tuning/pilots), calib = 30 (M4 gate, M5), test = 60 (untouched until M7). Never tune on calib/test.
- `x1nbv.scene.synth.build_pengwin_scene`: views from `scene.carm.CLINICAL_VIEWS` (AP (0,0), inlet (0,+25), outlet (0,-40); angular > 0 = detector toward the head), isocenter = bbox centre of moving bodies, bodies < 50% on the detector in < 2 views are made static (not displaced). GT T_k = fragment_poses(xi_gt, CT centroid). `initial_poses`: GT + s * prior draw (5 deg, 10 mm per axis).
- `x1nbv.render.measure_sim`: measured images are rendered at the FULL detector (1436 px) and area-averaged **in intensity** (`neglog_pyramid`, exact area weights) to each working size, then -log. `light_counts` = brief's light simulator. Never build "measured" images with the registration renderer except as the labelled inverse-crime check.
- DeepDRR: only through `x1nbv.render.deepdrr_bridge` (files + subprocess to `tools/deepdrr_render.py`, GPLv3). DeepDRR 1.2.2 has no scatter (deprecated): scatter is our SPR x blurred-primary model, added before Poisson noise.
- `x1nbv.reg.register.register`: coarse to fine (32, 64, 128 px; Adam step sizes scaled by pixel size per scale; per-body trust region per stage), 4 starts (0: init, no search; 1: init + per-body translation grid search; 2/3: ±v1 weakest TRE-scaled Hessian direction), **lowest 128 px loss decides** (the 32 px loss can prefer moving small pieces away under DeepDRR mismatch), float64 Newton polish (`refine_newton`, torch backend; it sometimes finishes a body Adam left at 3–12 mm). State = world poses T (K,4,4); every stage perturbs about the current poses.
- M4 gate facts (`results/m4_registration`, `m4_analysis`): median mTRE 0.015 mm (light_clean), 0.16 mm (DeepDRR), 0.05 mm (light_noisy), 0.0002 mm (inverse crime); DeepDRR capture 97% of bodies at s = 1, 85% at s = 2, 46% at s = 3; median 36 s per registration. Failures = small pieces (8–12 cm³) overlapped by the anchor under DeepDRR (loss nearly flat in their pose). DeepDRR errors grow as bodies shrink (median 0.07 mm > 100 cm³, 0.28 mm < 10 cm³): mismatch bias, not noise.

## Calibrated error prediction (M5; read `x1nbv/fisher/predict.py`, `x1nbv/reg/prior.py`)
- Few views need MAP: `register(..., prior=PosePrior(mean, ct_centroids, sigma_rot, sigma_trans))` polishes sum_v L_v / tau + prior (tau = tr(H^+ V)/rank, spectral residual model). The search skips translation axes the views do not observe (one view: depth).
- Predictor = `map_spectral`: MAP sandwich G^-1 (V/tau^2 + P) G^-1, V from the residual's own spectrum (`fisher.predict.data_terms`, `map_covariance`); bounds by sampling (`tre_bounds`, homogeneous: alpha scales bounds by sqrt(alpha); `relative_to` for relative poses). Calibration alpha: DeepDRR synthetic 0.488 (CV coverage 94.6%), light simulator 0.103, **real DeepFluoro 3.65** (LOSO 94.7%; the synthetic alpha covers only 39% of real bodies). Certification (M6/M7): calibrated worst-body bound <= 2 mm AND every body within 4.10 prior sigmas of the prior mean (chi2_6 at 0.99).
- DeepFluoro: femurs move between shots (no shared femur pose across views); use Protocol B (hemipelves vs sacrum, femurs at per-view GT via `FixedExtrasRenderer`). Real-image errors are body-specific (not ground-truth camera error: free-sacrum diagnostic).

## Planner (M6; read `x1nbv/plan/*.py`)
- `plan.loop.run_trajectory`: AP first, then per shot MAP registration (warm start, 2 starts), calibrated posterior (`plan.info.posterior_state`, alpha on the data term), 95% bounds, certification, then the policy picks the next view. Candidate prediction: H_v from rendered derivatives at the estimate, V_v = tau H_v. Measurements must be deterministic per (case, view) (`plan.measure.LightMeasurement`) so policies are compared on identical images.
- **Key M6 finding**: with synthetic per-view precision (about 10x better than real images) almost any second view certifies at 2 mm (all policies tie); at the real-image alpha only 38-98% of second views certify at 2 mm and 0-71% at 1 mm (`results/m6_view_landscape`). Planning experiments need realistic per-view uncertainty.
- Float64 torch-backend renders are chunked by views (`MultiBodyRenderer.max_samples_torch`); the polish gradient is chunked by bodies and views. 6-view registrations peak at about 4 GB.

## Realistic uncertainty, untracked C-arm, study drivers (M7; read module docstrings)
- `render.realistic_noise.RealisticNoise`: stationary Gaussian field with the real DeepFluoro residual's radial autocorrelation (`results/m7_real_residuals/summary.json`), variance A * c(0) * var(y) (real rel_var median 0.146; A = 1 matches it in variance). Generator calibrated by fixed-point iteration (mean removal biases the measured correlation). `NoisyMeasurement(base, noise, seed)` adds it per view (seeded by view) at 128 px, area-downsampled for coarser scales.
- Untracked C-arm (`reg.camera`): per-view scene motion C_v about the isocenter, executed camera inv(C_v) @ rt_plan, `CameraPrior`, `register_untracked` alternates camera and body steps. `plan.info` marginalizes cameras (joint J with camera columns; candidates by Schur complement). Repositioning error: `plan.measure.execution_error` (deterministic per view) rendered by `LightMeasurement(execution=...)`.
- `plan.loop.PathCache`: a shot's result depends only on the ordered acquired views, so it is computed once per path and shared by all policies (shot 1 always); MC bounds are seeded by the path. Candidate Hessians for ALL candidates are cached per path (shared by the information policies). Contexts can use non-angle view ids (`view_rt`, `view_angle`; DeepFluoro real views), with `FixedExtrasRenderer.fixed_lookup` mapping cameras to per-view femur poses.
- Per-shot rows also log wrong-basin diagnostics: `start_losses`, `start_dist` (per start, per body distance to the selected start), `fp_corr` (footprint gradient correlation).
- Drivers: `experiments/m7_study.py` (synthetic, resumable per case, `--resume` requires the same commit and config), `m7_deepfluoro_planning.py` (real views, LOSO alpha), `m7_analysis.py` (offline certification at any threshold, paired stats, coverage, detector AUC).
- **Noise amplitude** (DECISIONS): A = 1 main (large-body error and alpha match real DeepFluoro), A = 0.5 sensitivity, A = 0 = M6 regime.
- **M7 registration** (DECISIONS, dev evidence): `RegConfig(n_starts=4, select="map_polished", coarse_prior=True, body_hop=True, temper=4)`; loop `restart_from_prior=True`, `flag_unregistered=True`. Why: under realistic noise the old pipeline lost 10-35 cm^3 pieces 10-70 mm away, mostly optimization failures (the truth's basin had a lower MAP objective): data-only coarse stages and the 32 px search confuse small pieces with noise blobs. `temper` = calibrated Gibbs posterior (every residual tau x 4); without it a stronger optimizer finds noise optima that beat the truth in the plain MAP objective. Refit alpha ~ temper (self-consistent). `info["polish"]` has `tau` (tempered), `tau_est`, `temper`; the planner uses tau_est for a new view's score covariance and alpha x tau_est for the ambiguity check.
- Flags (`plan.loop.ambiguous_bodies`): implausible (> 4.10 prior sigmas) or ambiguous (a polished start / global-search alternative >= 2 mm away within ln 20 of the calibrated objective) -> the body keeps only the prior (`posterior_state(unregistered=...)`), the case cannot certify, `bound_local` keeps the unflagged bounds.
- Cost: ~1 min per 2-3 view cold-start registration with the M7 pipeline. A 64 px search needs the batch scaled by resolution (OOM otherwise).
- **M7 calibration** (`results/m7_calibration_analysis`, 30 calib cases, 2-3 view sets, A = 1): local alpha 2.41 (held-out coverage 94.0% of non-gross accepted bodies); ambiguity threshold ln 20 (flags 3.2% of correct bodies, 33% of gross failures); gross failures (> 5 mm) 18% of bodies (52% < 10 cm^3, 23% of 30-100 cm^3, 2% >= 100 cm^3); 6 of 26 certifications at 2 mm false. Planner runs read alpha and the threshold from that summary (`--alpha-from ... --alpha-key chosen.alpha --calib-summary ...`). Certification rules evaluated offline (`experiments/m7_analysis.py`): local, and stable (no body moved more than its bound when the newest view was added).
- M7 runs: `results/m7_main` (S1, tracked A = 1, test cases in split order, resumable; `--resume` may extend the case list if the run's code is unchanged).
- Heredocs in the Bash tool break on apostrophes and `$`: write edit scripts with the Write tool. A `tail -F` monitor holds the file open on Windows: `mv` of that folder fails (stop the monitor, or poll with grep instead).

## Data
- See `data/README.md`. Never commit data or derived images. `.pt` files from downloads: load with `torch.load(..., weights_only=True)`.
- `data/xvr-data/deepfluoro/subjectNN/` (HF `eigenvivek/xvr-data`, CC BY-NC-ND 4.0).
- `data/deepfluoro_h5/ipcai_2020_full_res_data.h5` (original DeepFluoro, CC BY-NC 4.0).
- `data/pengwin/{images,labels}/NNN.mha` (Zenodo 10927452; 100 cases; checksums verified). Loader `x1nbv.io.pengwin`.

## Provenance
- Every experiment script calls `x1nbv.runlog.start_run(out, config)` first (writes config.yaml + meta.json with commit, dirty flag, seed, timestamp) and `finish_run(out, summary)` last. Commit before launching runs whose numbers will be reported.

## Gotchas
- `wsl ... bash -lc '...'` output contains NUL bytes; strip with `tr -d '\0'`.
- Windows-native `python` (3.12, used only for quick text munging) defaults to cp1252 and CRLF. Always pass `encoding="utf-8", newline="\n"` when writing, or do the work in WSL Python. Repo files are UTF-8 + LF.
- Run all repo scripts from WSL; git in WSL needs `git config --global --add safe.directory /mnt/c/BoneReg` (done).
- Python reading downloaded data: run with `-I` from a directory that is not inside `data/`.
- **Long jobs: launch with the Bash tool's `run_in_background`** (keeps a `wsl.exe` session attached). A job detached with `&` inside `wsl -e bash -lc '...'` dies when WSL stops the idle distro.
- **GPU memory on WSL2 never OOMs, it spills into system RAM and everything slows 10x** (seen in M4/M5: 30 s registrations became 300-700 s). Long experiment scripts set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (before torch loads), `torch.cuda.set_per_process_memory_fraction(0.85)`, and call `torch.cuda.empty_cache()` after each registration. Log `torch.cuda.max_memory_allocated()` per registration (reset the peak first).
- WSL has ~15 GB RAM: never build full-volume float64 coordinate arrays (a refined femur grid crashed WSL, needing `wsl --shutdown`). `fragments.sample_moved` works in slabs.
