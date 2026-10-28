# Decisions

Each entry: date, decision, reason. Scientific decisions that change the paper's claims need human sign-off (marked **[human]**).

## 2026-10-27 — Runtime: WSL2 Ubuntu 24.04 for the main env
- Decision: run all Python (main env `x1`, and later `deepdrr-env`) inside WSL2 Ubuntu on the local RTX 5070 (12 GB, sm_120). Code lives in `C:\BoneReg` (= `/mnt/c/BoneReg` in WSL) so it is visible from Windows.
- Reason: nanodrr's Triton backend is Linux-native (Triton on Windows is an unofficial fork); DeepDRR needs Linux + CUDA + cupy; and a rented cloud GPU will be Linux, so the same commands carry over.
- Consequence: conda envs live in the WSL filesystem (`~/miniforge3/envs/x1`); file I/O to `/mnt/c` goes through 9P (slower for many small files). Revisit if data loading becomes a bottleneck (option: keep data under `~/x1data` in WSL and symlink).

## 2026-10-27 — Local GPU for development and small runs
- Decision: develop, unit-test, and run small/medium jobs on the local RTX 5070 (12 GB). Only rent a 24–48 GB GPU (with human approval) when a job does not fit in memory or would take too long locally.
- Reason: free, already available; the brief's 150 GPU-hour budget is reserved for rented time. Local GPU hours are still logged in `progress/COMPUTE.md`.

## TODO (open)
- [ ] Justify displacement ranges (rotation 0–10°, translation 0–15 mm) from fracture-displacement literature (Section 4.3).
- [ ] Justify C-arm repositioning error (1–2°, 2–5 mm) from literature.
