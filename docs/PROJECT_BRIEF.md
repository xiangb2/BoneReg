# Project X1: Where to Shoot Next

Identifiability-driven C-arm view planning for multi-fragment 2D/3D registration in pelvic fracture surgery.
Target venue: IEEE Transactions on Medical Imaging (primary) or Medical Image Analysis.

You are Claude Code, acting as the research engineer for this paper. Read this whole file before writing any code. Save it in the repo as `docs/PROJECT_BRIEF.md` and keep it as the source of truth.

---

## 0. Working rules (read first)

1. **Correctness over speed.** Every number that ends up in a table or figure must come from a logged run (config file, random seed, git commit hash, timestamp). Never type a result by hand. Never invent, round up, or "estimate" a result that was not measured.
2. **Milestones are gates.** Work through M0 to M9 in order. For each milestone: implement, write unit tests, run them, and append a short entry to `progress/LOG.md` with the pass/fail evidence (numbers, plots, paths). If a pass criterion fails, debug; if it still fails after reasonable effort, stop and write a clear diagnosis in the log instead of moving on.
3. **Verify APIs from source.** Library APIs change. Before using any function from `nanodrr`, `diffdrr`, `xvr`, or `deepdrr`, open the installed package source and confirm the signature and conventions. Do not rely on memory or on this brief for exact signatures.
4. **Create and maintain `CLAUDE.md`** at the repo root with: coordinate frame conventions, units (mm, rad), pose parameterization, data paths, environment commands, and any gotcha you discover. Update it whenever you learn something that future sessions need.
5. **Compute budget.** Total budget is at most 150 GPU-hours on one rented 24 to 48 GB GPU (RTX 4090, A6000, L40S). Develop and unit-test on CPU or at low resolution first. Before any job longer than 30 minutes, estimate its runtime from a small benchmark and write the estimate in `progress/COMPUTE.md`; after it finishes, log actual GPU-hours there.
6. **Ask the human only when needed:** dataset downloads that require a login or a data use agreement, starting or stopping a paid GPU instance, and scientific decisions that would change the paper's claims. Otherwise decide, and record the decision and its reason in `progress/DECISIONS.md`.
7. **Licenses.** DeepFluoro is CC BY-NC (academic use only). Treat PENGWIN as CC BY-NC-SA (sources disagree). DeepDRR is GPLv3: run it in a separate environment and exchange data only through files; do not import it into the main package. Never commit datasets or derived image data to git.
8. **Code style.** Python 3.11, PyTorch, type hints, small focused modules, YAML configs, deterministic seeds, `pytest` for tests. Prefer clarity over cleverness.

---

## 1. Research question, hypotheses, and contribution

**Clinical problem.** In percutaneous fixation of pelvic and acetabular fractures, surgeons acquire many fluoroscopy shots from different C-arm angles (one series reports a median of 132 shots for iliosacral screws with inlet/outlet/lateral views; another reports 469 cGy·cm² dose-area product per screw). Fracture reduction needs the 6-DoF pose of every fragment, not of one rigid pelvis. View choice today follows fixed protocols (AP, inlet, outlet, Judet obliques) and operator habit.

**Research question.** After each acquired fluoroscopy shot, can we estimate a per-fragment pose posterior from a multi-body differentiable-DRR registration and choose the next C-arm pose that most reduces the worst fragment's predicted target registration error (TRE), so that all fragments reach TRE below 2 mm with fewer shots than standard protocols, and can the predicted errors be calibrated well enough to serve as a stopping rule?

**Hypotheses.**
- H1: The proposed minimax planner needs fewer shots than the fixed clinical protocol and the maximum-angular-separation heuristic to bring every fragment below 2 mm true TRE.
- H2: Minimax-TRE beats whole-model optimal-design criteria (A-, D-, E-optimal, expected information gain) on the worst fragment, with the largest gains for small fragments and fragments that overlap in projection.
- H3: After calibration, the 95% predicted-error bounds achieve empirical coverage between 85% and 99%, and the false-certification rate (planner says all fragments are below 2 mm but at least one is not) is low.
- H4: Full-block Fisher information (all 6K×6K entries, including cross-fragment coupling) outperforms diagonal or block-diagonal approximations.

**Contributions we may claim** (and only these, phrased carefully):
1. Sequential C-arm view planning driven by the registration's own posterior for multi-fragment 2D/3D registration, updated after every shot.
2. A worst-fragment (minimax) selection criterion with fragments coupled through the full joint covariance, compared head to head with whole-model criteria.
3. Prediction of each candidate view's information before acquisition from rendered-image derivatives, using full blocks, with an explicit calibration study of predicted versus true error.
4. A calibrated stopping rule ("all fragments below 2 mm"), reporting shots and dose proxy to certification versus standard clinical views.
5. An evaluation design combining synthetic fracture fluoroscopy from real fracture CTs (PENGWIN) with retrospective view selection from real cadaver fluoroscopy (DeepFluoro), with its limits stated openly.

**Claims we must NOT make** (prior work exists):
- "First to optimize C-arm views for 2D/3D registration accuracy" (Hu et al., MICCAI 2016; Uneri et al. 2014 as analysis).
- "First automatic view selection for multi-body 2D/3D registration" (Vijayan et al., IEEE T-MRB 2024 selects two views once, before reduction, by a global gradient-orientation score with at least 20° separation; not per-bone, not sequential, not uncertainty-based).
- "First Fisher information or Cramér-Rao bound for registration" (Ketcha et al., IEEE TMI 2017; Robinson and Milanfar, IEEE TIP 2004).
- "First uncertainty-aware X-ray view selection" (Thusini et al. 2020, single bone).
- "First multi-fragment fracture 2D/3D registration" (Han et al., MedIA 2021; Han et al., PMB 2020; JHU/Siemens patent US 11,669,984; Grupp et al., TBME 2019 for osteotomy fragments).

**Related work to cite and position against:** Han 2020/2021, Grupp 2019 (TBME, PAO multi-object), Vijayan 2024, Hu 2016, Uneri 2014, Ketcha 2017, Thusini 2020, Killeen 2023 (IJCARS, second view for K-wire), Arrabi 2025 (arXiv 2510.16160), Wu 2026 (arXiv 2603.06852, active view selection for CT reconstruction; argues diagonal Fisher fails for X-ray), Stayman/Gang task-driven CBCT trajectories, FisherRF (arXiv 2311.17874), Danilchenko and Fitzpatrick (TMI 2011, TRE propagation), DiffDRR, DiffPose, PolyPose (arXiv 2505.19256), xvr (Nature 2026), DeepFluoro (Grupp, IPCAI 2020), DeepDRR (Unberath, MICCAI 2018), PENGWIN (arXiv 2504.02382). Clinical numbers: Alemdaroğlu et al., Injury 2014 (median 132 shots); Prost et al., J Orthop Surg Res 2024 (469 cGy·cm² per screw, 10.9% misplacement); Matta reduction criteria (≤1 mm anatomical, 2 to 3 mm imperfect, >3 mm poor).

---

## 2. Environment (M0)

- Main env: Python 3.11, PyTorch 2.10 or newer with CUDA, `nanodrr==0.1.7`, `diffdrr==0.6.1`, `xvreg==0.1.0` (optional, for camera initialization on DeepFluoro), plus `torchio`, `SimpleITK`, `nibabel`, `h5py`, `pydicom`, `roma`, `kornia`, `monai`, `scipy`, `scikit-image`, `pandas`, `matplotlib`, `pyyaml`, `pytest`.
- Separate env `deepdrr-env`: `deepdrr==1.2.2` (needs Linux, NVIDIA GPU, CUDA, cupy, EGL). Used only by `tools/deepdrr_render.py`, which reads a scene file (NIfTI volumes + JSON poses) and writes images (NPY or TIFF).
- Renderer choice: use **nanodrr** (MIT; same author as DiffDRR; about 5x faster in pure PyTorch and about 40x with its fused Triton kernel). Use the Triton backend for registration forward and backward; use the torch backend where double backward or debugging is needed (Triton has no double backward).
- **Known autodiff limits:** forward-mode AD (`torch.func.jacfwd`) fails through these renderers because `grid_sampler_3d` has no forward-AD rule. Reverse-mode `jacrev` works but is slow and memory hungry. Implement Jacobians by batched central finite differences and by gradient-volume rendering (Section 5.4); keep chunked `jacrev` only for unit tests on tiny detectors.
- M0 pass: render the nanodrr DeepFluoro demo subject at 200×200 on GPU; benchmark forward and forward+backward FPS for torch and Triton backends; record numbers in `progress/COMPUTE.md`.

---

## 3. Data (M1)

Create `data/README.md` describing every download, its license, and its local path. Do not commit data.

1. **DeepFluoro via xvr-data** (`huggingface.co/datasets/eigenvivek/xvr-data`, about 4.8 GB): per subject `deepfluoro/subjectNN/volume.nii.gz`, `mask.nii.gz`, `fiducials.pt`, `xrays/NNN.dcm`, `xrays/NNN.pt` (keys `pose`, `intrinsics`), `segmentations/NNN.pt`. Geometry used by xvr and PolyPose: SDD 1020 mm, 1436×1436 detector after a 100 px crop, 0.194 mm pixels, `orientation="PA"`, `reverse_x_axis=True`. Real-image preprocessing as in xvr `read_xray(crop=100, linearize=True)` with the DICOM flips. Exclude the four views xvr flags as questionable (subject01: 003, 050; subject04: 002, 004).
2. **DeepFluoro original HDF5** (`ipcai_2020_full_res_data.h5`, about 2.5 GB, from the DeepFluoroLabeling-IPCAI2020 repo links): needed for left/right femur poses (`cam-to-left-femur-vol`, `cam-to-right-femur-vol`), the `left/right-femur-good-fov` flags, and 2D/3D landmarks (ASIS, FH, GSN, IOF, MOF, SPS, IPS, bilateral). Labels in `vol-seg`: 1 left hemipelvis, 2 right hemipelvis, 3 vertebrae, 4 upper sacrum, 5 left femur, 6 right femur. Camera frame: origin at source, Z points toward the source. If the human must download it manually, ask.
3. **PENGWIN Task 1** (Zenodo 10927452): 100 public training fracture CTs (MHA) with fragment labels: 0 background, 1 to 10 sacrum fragments, 11 to 20 left hipbone fragments, 21 to 30 right hipbone fragments. Fragments under 500 mm³ were omitted by the annotators.
4. **Intact pelvis CTs:** CTPelvic1K dataset6/7 (Zenodo 4588403, CC BY 4.0) and/or TotalSegmentator v3 (Zenodo 6802613, CC BY 4.0; labels sacrum 25, hip_left 77, hip_right 78, femur_left 75, femur_right 76). Use a subset of about 50 to 100 CTs.

M1 pass: (a) render a DRR at the ground-truth pose for every DeepFluoro view; project the 3D landmarks and compare with the 2D landmarks; median reprojection error should be at the level of the ground truth itself (report it; investigate if above about 2 mm at the detector). (b) Loaders return volumes, masks, poses, intrinsics, and landmarks with documented frames. (c) A visual overlay figure for 3 views per subject saved to `figures/sanity/`.

---

## 4. Scenes and simulation

### 4.1 Volume decomposition (exact additive multi-body model)
X-ray line integrals are additive. For a CT with attenuation μ and fragment masks M_k:
- Background μ_B: copy μ, then replace every fragment voxel (masks dilated by 1 voxel) with the soft-tissue attenuation μ_soft (median μ in a 3 to 5 mm shell around the bone).
- Fragment excess attenuation μ_k = (μ − μ_soft) · M_k, cropped to its bounding box plus a 10 mm margin, with the affine adjusted.
- The full DRR at pose ξ is R_v(ξ) = render(μ_B, camera v) + Σ_k render(μ_k, camera v composed with T_k(ξ_k)^{-1}). Moving fragment k by T_k is equivalent to rendering it with the camera moved by T_k^{-1}.
- nanodrr subjects store HU and convert lazily with `hu_to_mu`. Check in the source whether a subject can carry attenuation directly; if not, construct an equivalent input (for example invert the piecewise-linear mapping, or subclass the subject) and document the choice in `CLAUDE.md`.

### 4.2 Fragments and anchor
- PENGWIN: every nonzero label is a fragment. Merge or ignore fragments smaller than about 2 cm³ (they are not identifiable at fluoroscopy resolution); log how many were merged.
- Anchor (gauge): the largest piece of the least injured side, or the main sacral body. The anchor stays fixed; all fragment poses are relative to it.
- Intact CTs: create synthetic fractures by cutting the hip and sacrum masks with 1 to 3 random planes or smooth curved surfaces through clinically typical zones (iliac wing, superior/inferior pubic ramus, acetabular columns, sacral zones). Keep connected components above the minimum volume.

### 4.3 Ground-truth scene sampling
- Per non-anchor fragment: rotation magnitude uniform in [0°, 10°] about a random axis through the fragment centroid, translation uniform in [0, 15] mm in a random direction. These ranges are placeholders; make them configurable and run a sensitivity analysis. Write a TODO in `progress/DECISIONS.md` to justify them from literature.
- C-arm geometry: SDD 1020 mm, 0.194 mm pixels on a 1436 px detector, downsampled to 128 or 256 px for registration and planning. Isocenter at the pelvis centroid; derive the source-to-isocenter distance from DeepFluoro ground-truth poses and use it for synthetic scenes.
- Candidate views: orbital rotation (LAO/RAO about the patient long axis) from −45° to +45° and angular rotation (cranial/caudal) from −45° to +45° in 5° steps (361 candidates). The first shot is near AP. Simulate C-arm repositioning error of 1 to 2° and 2 to 5 mm when the planned view is executed (configurable; also run a no-error setting).

### 4.4 Measurement images (avoid the inverse crime)
Never generate "measured" images with the same renderer and settings used for registration. Two simulators, both used (one as main, one as ablation):
- **DeepDRR** in `deepdrr-env`: 90 kV spectrum, Poisson noise on (photon_count about 1e4), scatter on, optional K-wires/screws; render at full resolution, then downsample.
- **Light simulator** (no DeepDRR): render line integrals with a different sampler and higher sample count, then transmission N0·exp(−p) with N0 in [1e3, 1e5], Poisson plus Gaussian electronic noise, additive scatter as SPR × Gaussian-blurred primary (SPR 0.2 to 1.0, blur 20 to 60 px), detector blur, −log, random gain/offset/gamma, collimation crop. These ranges are suggestions; make them configurable.
Store raw and −log images, camera matrices, and per-fragment ground-truth poses for each case.

### 4.5 Targets for TRE
Per fragment: 200 to 500 decimated surface vertices (marching cubes on M_k), plus anatomical landmarks where available (DeepFluoro), plus optional planned screw-corridor endpoints. Report mean TRE over surface points and max TRE over landmarks.

---

## 5. Method specification

### 5.1 Pose parameterization
Per fragment k: ξ_k = (ω_k, t_k) in R^6, a left perturbation about the fragment pivot c_k (its centroid in world coordinates):
T_k = Pivot(c_k) · exp_SE3(ω_k, t_k) · Pivot(c_k)^{-1} · T_k^0.
Units: radians and millimetres. Use the nanodrr `Registration` pivot construction as a template. For untracked C-arms, each acquired view also has a camera perturbation c_v in R^6 (nuisance).

### 5.2 Loss
gmNCC as in xvr: β·mNCC(global and 9×9 patches, weights 0.5/0.5) + (1 − β)·gradNCC(11×11 patches on Sobel images), β = 0.5, summed over acquired views. Intensity invariant to gain and offset by construction.

### 5.3 Multi-body registration
Coarse to fine over 3 scales (for example 1/8, 1/4, 1/2 of 1436 px); Adam with lr 1e-2 for rotations and 1.0 for translations; reduce-on-plateau (factor 0.1, at most 2 plateaus); anchor fixed; optional camera refinement for untracked views (initialize the camera from an anchor-only rigid registration, xvr style). Multi-start: 4 starts per case (prior mean plus perturbations along the weakest Fisher eigenvectors); keep the lowest loss. Warm-start from the previous estimate after each new shot. Synthetic initialization: ground truth plus a draw from the prior (σ_rot 5°, σ_trans 10 mm). Real initialization: xvr camera pose for the anchor, identity for other bodies.

### 5.4 Jacobians
For view v, J_v = ∂R_v/∂ξ ∈ R^{N × 6K} (plus 6 columns for c_v if untracked). Column block k depends only on the fragment-k render. Two implementations, cross-checked:
- Batched central finite differences (step about 1e-3 rad and 0.1 mm; tune and test), Triton compatible.
- Gradient-volume rendering: rendering is linear in the volume, so ∂R/∂t_j = R[−∂_j μ_k] and ∂R/∂ω_j = R[−((e_j × (x − c_k)) · ∇μ_k)]; precompute ∇μ_k once per fragment; 6 ordinary renders per fragment per view.
- Unit test both against chunked `jacrev` on a 32 to 48 px detector (relative difference below 5%).

### 5.5 Fisher information
- Gaussian model: F_v = J_v^T W_v J_v with W_v = diag(N0 · exp(−p_i)) from Poisson noise propagated through −log (p_i is the line integral).
- NCC-profiled form (matches the loss): with u the standardized DRR and P = (11^T + uu^T)/N the projector onto span{1, u}, the Gauss-Newton Hessian of (1 − NCC) is (1/(N s_R²)) J^T (I − P) J. This equals the profile Fisher information for ξ with unknown gain and offset. Patch NCC: sum the same expression per patch with its own P. Gradient NCC: replace R and J by G·R and G·J (G = Sobel operator). gmNCC: the matching weighted sum.
- Noise scale: estimate σ̂² from residuals at convergence; correct the effective sample count N_eff = N / κ, where κ is the residual autocorrelation area in pixels.
- Untracked camera: effective fragment information by Schur complement, F_v^eff = F_ff − F_fc F_cc^{-1} F_cf. Tracked camera: F_v^eff = F_ff. Report both settings.
- Accumulation: F_t = F_0 + Σ_{acquired v} F_v^eff(ξ̂_t), where F_0 is the prior precision (per fragment diag(1/σ_rot², 1/σ_trans²)), needed because depth is unobservable from one view. Re-linearize at the new estimate after every registration.

### 5.6 Predicted TRE and calibration
- For target q on fragment k: A_q = [−[q − c_k]_×, I_3], Cov_q = A_q Σ_kk A_q^T with Σ = F_t^{-1}. Predicted RMS TRE_q = sqrt(α · tr(Cov_q)); fragment score e_k = max over targets q of RMS TRE_q; a 95% bound is about sqrt(α · χ²_3(0.95) · λ_max(Cov_q)).
- The Cramér-Rao bound is optimistic (estimator bias, model mismatch). Fit one scalar inflation α on held-out calibration cases (synthetic first, then DeepFluoro) so predicted and observed errors agree; report coverage of the 95% bounds, calibration slope, Spearman correlation, and the false-certification rate.

### 5.7 Next-view selection and stopping
v* = argmin over candidate views v not yet acquired of [ max_k e_k((F_t + F_v^eff)^{-1}) + λ_d · dose(v) + λ_m · |Δangle(v_t, v)| ].
dose(v) = 1 per shot (main) or proportional to mean path length through the patient (ablation). Optional ablation: penalty for views where fragments overlap heavily (from projected masks). Stop when max_k e_k ≤ 2 mm (calibrated) or the shot budget (6) is reached.

### 5.8 Baseline policies
1. Fixed clinical protocol: AP, then inlet, outlet, then Judet obliques (iliac and obturator).
2. Random view (average over 10 seeds).
3. Maximum angular separation from all acquired views.
4. Gradient-content heuristic in the spirit of Vijayan 2024: score each candidate by the gradient content of the predicted multi-body DRR; for the two-shot variant, take the top two with at least 20° separation.
5. Whole-model optimal design: A-optimal (sum of target covariance traces), D-optimal (log det F), E-optimal (λ_min of F after scaling rotations by a characteristic length of 50 mm), expected information gain tr(F_v Σ_t) with diagonal (FisherRF-style) and full blocks.
6. Ours: minimax-TRE.
7. Oracle upper bound: picks the view that minimizes the true max-fragment TRE after re-registration (expensive; run on a subset).
8. On DeepFluoro also: PolyPose's published two-view pairs (subject1 [10, 9], subject2 [29, 31], subject3 [17, 22], subject4 [0, 33], subject5 [2, 47], subject6 [9, 7]).

---

## 6. Package layout

```
x1nbv/
  io/          deepfluoro_xvr.py, deepfluoro_h5.py, pengwin.py, ctpelvic1k.py, totalseg.py
  scene/       fragments.py (decomposition, anchor, cropping), fracture_sim.py (cuts, displacements), targets.py
  render/      multibody.py (additive per-fragment nanodrr renders), measure_sim.py (light simulator), deepdrr_bridge.py (file I/O only)
  reg/         pose.py, losses.py, register.py (multiscale, multi-start, camera refinement)
  fisher/      jacobian.py (FD, gradient-volume, jacrev for tests), fisher.py (Gaussian, NCC-profiled, patch, gradient, Schur), tre.py, calibrate.py
  plan/        candidates.py (grid, real pool), criteria.py, policy.py (greedy loop, costs, stopping)
experiments/   synth_pengwin.py, synth_intact.py, deepfluoro_retro.py, ablations.py, figures.py, tables.py
configs/       YAML per experiment
tools/         deepdrr_render.py (runs in deepdrr-env)
tests/         unit tests per module
progress/      LOG.md, COMPUTE.md, DECISIONS.md
results/       one folder per run: config.yaml, seed, commit hash, metrics.csv, logs
figures/, paper/
```

---

## 7. Milestones and pass criteria

- **M0 Environment** (Section 2).
- **M1 Data and geometry** (Section 3).
- **M2 Multi-body renderer.** Pass: (a) at ξ = 0, background plus fragments equals the full render (relative error below 1e-3); (b) translating fragment k by δ matches rendering a CT physically resampled with that fragment moved (NRMSE below 1%); (c) gradient check of the loss with respect to pose.
- **M3 Jacobian and Fisher.** Pass: (a) FD versus jacrev relative difference below 5% on a small detector; gradient-volume versus FD cosine similarity above 0.9 per column; (b) NCC Gauss-Newton Hessian matches a finite-difference Hessian of (1 − NCC) at the optimum; (c) Monte Carlo: add Gaussian noise to a synthetic image 200 times, re-register from ground truth, empirical covariance within about 20% of predicted F^{-1}; (d) runtime per candidate view logged; (e) sanity: a single AP view gives a near-null depth direction.
- **M4 Multi-body registration.** Pass: on 20 synthetic PENGWIN cases with 3 known views, median fragment mTRE below 1 mm without noise and below 2 mm with DeepDRR-like noise. Log success rate versus initial error (capture range).
- **M5 Calibration.** Pass: 95% bound coverage between 85% and 99% on held-out synthetic cases; then measure on DeepFluoro.
- **M6 Planner.** Pass: on a toy scene and 5 synthetic cases, minimax-TRE needs no more shots than random and the fixed protocol; the depth-unobservability sanity behaviour is reproduced.
- **M7 Synthetic study** (Section 8.1 and 8.2).
- **M8 DeepFluoro retrospective** (Section 8.3). Pass: pipeline runs on all 6 specimens and calibration is reported.
- **M9 Packaging:** configs, seeds, scripts that regenerate every table and figure from `results/`, README with license constraints.

---

## 8. Experiments

### 8.1 Main synthetic study
- Cases: about 100 PENGWIN CTs × several displacement draws, plus about 50 to 100 intact CTs with synthetic fractures. Split into calibration (for α) and test sets by patient.
- For each case and each policy: start near AP, run the plan-acquire-register loop up to 6 shots, log per-shot true and predicted per-fragment TRE, the chosen view, runtime.
- Settings: tracked versus untracked C-arm; DeepDRR versus light simulator; with and without repositioning error.
- Primary endpoint: shots needed until true max-fragment TRE ≤ 2 mm (plot as a cumulative "fraction of cases certified versus shots" curve per policy; treat cases not reaching it within budget as censored). Secondary: true per-fragment mTRE after each shot; dose proxy; false-certification rate; success rate; decision time.
- Statistics: paired comparisons across cases (Wilcoxon signed-rank with Holm correction), bootstrap 95% confidence intervals; stratify by fragment volume and projected overlap. Sensitivity thresholds 1 mm and 3 mm.

### 8.2 Ablations
Full-block versus diagonal versus block-diagonal Fisher; with versus without camera Schur complement; with versus without calibration α; prior strength; noise and photon count; number of fragments; FD versus gradient-volume Jacobians; DeepDRR versus light simulator; oracle initialization (separates registration error from planning gain); overlap penalty on/off; displacement range sensitivity.

### 8.3 DeepFluoro retrospective (real images)
- Protocol A: pelvis (labels 1, 2, 3, 4, 7 in xvr-data masks; confirm label 7's meaning) as anchor; left and right femurs as moving bodies; femur errors only on views with good-fov flags.
- Protocol B ("virtual fragments"): left hemipelvis, right hemipelvis, sacrum plus vertebrae as separate bodies, each with the pelvis ground truth (true relative displacement zero). Tests identifiability on real images.
- Candidates are each specimen's real recorded views (about 24 to 111 per specimen, clustered within about 60° orbital and 30° tilt). Start from the view closest to AP. Compare policies, including PolyPose's two-view pairs. Report per specimen. Score true TRE on landmarks and surface points.
- State clearly in the paper that DeepFluoro has no fracture fragments; fracture-displacement conclusions come from the synthetic studies only.

---

## 9. Paper outputs

Figures (generated by `experiments/figures.py` from `results/` only):
1. Method overview (loop: shot, multi-body registration, Fisher information, predicted per-fragment TRE, view scoring, stop).
2. Identifiability illustration: per-fragment uncertainty ellipsoids after AP only versus after the selected second view; heat map of predicted worst-fragment TRE over the 361-candidate grid.
3. Fraction certified versus shots, per policy (main result).
4. True per-fragment TRE versus shot index, stratified by fragment size and overlap.
5. Calibration: predicted versus true TRE scatter, reliability curve, coverage of 95% bounds.
6. Distribution of selected views over the orbital × angular grid.
7. DeepFluoro retrospective results per specimen.
8. Runtime breakdown.

Tables (generated by `experiments/tables.py`): main comparison; ablations; DeepFluoro; runtime and compute.

After M8 only: draft `paper/` in the IEEE TMI LaTeX template with sections Introduction, Related Work (five paragraphs: multi-body trauma registration; views and registration accuracy; registration uncertainty and error bounds; optimal experimental design and active view selection; clinical dose and views), Methods, Experiments, Results, Discussion (including limitations: synthetic fractures, DeepFluoro without fractures, CRB optimism, C-arm repositioning), Conclusion. Insert numbers only through generated tables and macros, never by hand.

---

## 10. Known pitfalls

1. Intensity: log-linearize real images, crop collimation, use NCC-family losses, and keep the Fisher model consistent with the loss (profile out gain and offset).
2. Holes: always render fragments as excess attenuation over a filled background.
3. Gauge: fix the anchor; state whether C-arm poses are tracked or estimated.
4. Coordinate frames: nanodrr uses the volume affine as is (DiffDRR centers volumes by default); DeepFluoro camera Z points toward the source; xvr distinguishes camera-frame and world-frame mTRE. Write every convention into `CLAUDE.md` and test it.
5. Ambiguities: AP versus PA flips (use antipodal starts for the camera), near left-right symmetry of the pelvis, weak femoral rotation about the shaft.
6. Local minima with overlapping fragments: multi-start, coarse to fine, optional per-fragment loss weighting.
7. CRB optimism: calibrate α and report coverage; never let the planner stop on uncalibrated predictions.
8. Inverse crime: measured images must come from a different simulator or settings.
9. Units: rotations and translations differ in scale; use TRE-based criteria in mm.
10. Re-linearize after each registration; flag cases where the planner is confident but residuals are inconsistent (likely a wrong local minimum).
11. AD tooling: no jacfwd; jacrev only in small tests; Triton has no double backward.
12. Licensing: no redistribution of DeepFluoro, PENGWIN, or derived images; DeepDRR stays in its own environment.

---

## 11. First actions

1. Create the repo structure, `CLAUDE.md`, `progress/` files, and the main environment. Run M0.
2. Tell the human which downloads need their action (DeepFluoro HDF5 if a login is required, any GPU rental) and what you can download yourself.
3. Proceed to M1. Report back after each milestone with a short summary: what passed, key numbers, open issues, next step.
