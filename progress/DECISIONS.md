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

## TODO (open)
- [ ] Justify displacement ranges (rotation 0–10°, translation 0–15 mm) from fracture-displacement literature (Section 4.3).
- [ ] Justify C-arm repositioning error (1–2°, 2–5 mm) from literature.
