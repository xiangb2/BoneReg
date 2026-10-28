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
- `deepdrr-env` (`~/miniforge3/envs/deepdrr-env`, Python 3.10): deepdrr 1.2.2, cupy-cuda12x, **cuda-python 12.x (13.x removed `cuda.cudart` → ImportError)**, **torch from the cu128 index** (PyPI torch is cu130 and needs cuda-bindings ≥ 13), numba (undeclared dependency), numpy < 2. Freeze: `progress/env_deepdrr_freeze.txt`. GPLv3: never import from x1nbv; exchange files only via `tools/deepdrr_render.py`. Imports verified; rendering not yet tested (M4).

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
