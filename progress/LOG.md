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

