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

## TODO (open)
- [ ] M4: check DeepDRR's voxel-centre convention against nanodrr's before using it for measurements (a half-voxel offset would masquerade as registration error, as in M1).
- [ ] Justify displacement ranges (rotation 0–10°, translation 0–15 mm) from fracture-displacement literature (Section 4.3).
- [ ] Justify C-arm repositioning error (1–2°, 2–5 mm) from literature.
