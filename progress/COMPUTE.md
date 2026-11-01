# Compute log

Budget: at most 150 rented GPU-hours (24–48 GB GPU). Local RTX 5070 (12 GB) hours are logged separately and do not count against the rented budget.

Rule: before any job longer than 30 min, write an estimate here (from a small benchmark); after it finishes, log the actual GPU-hours.

## Running totals
| Machine | GPU-hours used |
|---|---|
| Local RTX 5070 (WSL2) | 16.9 logged through M6 (plus untimed development runs: tests, dry runs, pilots, diagnostics) |
| Rented | 54.5 = 47 (M7, one RunPod pod 4x RTX 5090, 2026-10-29/30) + about 7.5 (oracle-basin ablation, RunPod 1x RTX 5090, 2026-10-31) |

## Benchmarks

### M0 render benchmark (2026-10-27, local RTX 5070, WSL2)
Detector downsampled from 1436 px; SDD 1020 mm; PA view of subject01. fwd+bwd = gradient of a scalar image loss w.r.t. a 6-DoF pose perturbation (nanodrr `Registration`). Timings are noisy across runs (±30%); B=1 fwd+bwd is dominated by fixed per-call overhead.

Source: results/m0_benchmark/benchmark.json (commit 0a062d9, 2026-10-27T23:03:11, NVIDIA GeForce RTX 5070, torch 2.14.1+cu130). Volume subject01 [341, 197, 398] (D,H,W).

| px | n_samples | batch | backend | fwd img/s | fwd+bwd img/s | peak MiB |
|---|---|---|---|---|---|---|
| 128 | 250 | 1 | torch | 1251 | 136 | 514 |
| 128 | 250 | 1 | triton | 3171 | 263 | 371 |
| 128 | 250 | 8 | torch | 2607 | 628 | 1517 |
| 128 | 250 | 8 | triton | 24487 | 1780 | 375 |
| 128 | 500 | 1 | torch | 898 | 147 | 654 |
| 128 | 500 | 1 | triton | 5254 | 274 | 371 |
| 128 | 500 | 8 | torch | 1495 | 361 | 2639 |
| 128 | 500 | 8 | triton | 14773 | 2366 | 375 |
| 200 | 250 | 1 | torch | 836 | 162 | 720 |
| 200 | 250 | 1 | triton | 5253 | 314 | 373 |
| 200 | 250 | 8 | torch | 1219 | 304 | 3165 |
| 200 | 250 | 8 | triton | 12028 | 2232 | 382 |
| 200 | 500 | 1 | torch | 488 | 119 | 1064 |
| 200 | 500 | 1 | triton | 5111 | 301 | 373 |
| 200 | 500 | 8 | torch | 663 | 17 | 5913 |
| 200 | 500 | 8 | triton | 5963 | 1803 | 382 |
| 256 | 250 | 1 | torch | 601 | 96 | 945 |
| 256 | 250 | 1 | triton | 4218 | 229 | 373 |
| 256 | 250 | 8 | torch | 769 | 23 | 4946 |
| 256 | 250 | 8 | triton | 3629 | 1476 | 389 |
| 256 | 500 | 1 | torch | 250 | 58 | 1510 |
| 256 | 500 | 1 | triton | 2173 | 225 | 373 |
| 256 | 500 | 8 | torch | 13 | 3 | 9446 |
| 256 | 500 | 8 | triton | 3636 | 1181 | 389 |

Takeaways: Triton is 5–10x faster than torch for forward and 2–100x for fwd+bwd, with flat memory (~0.4 GB). The torch backend thrashes past ~5 GB on this 12 GB card (B=8 at 256 px). Use Triton for registration and Jacobians; torch only for double-backward and small tests.


## Jobs
| Date | Job | Machine | Estimate (h) | Actual (h) | Notes |
|---|---|---|---|---|---|
| 2026-10-28 | M2 gate `results/m2_multibody` (10 PENGWIN + 6 DeepFluoro; checks a, b, c) | Local RTX 5070 | 0.5 (from a 1+1-case dry run) | 0.06 (03:10:01–03:13:40) | Multi-body render at 256 px, 1 view: median 1.5 ms vs 0.9 ms for the single full CT (`summary.json`, `t_render_*`). |
| 2026-10-28 | M2 body plans `results/m2_pengwin_bodies` (100 label maps) | Local CPU | — | 0.04 (CPU only) | Not counted as GPU time. |
| 2026-10-28 | M3 checks `results/m3_fisher_checks` (10 PENGWIN + 6 DeepFluoro; a, b, d, e) | Local RTX 5070 | 1.5 (2-case dev run ~25 min while sharing the GPU; jacrev at 48 px x2 supersampling dominates) | 1.23 (09:54:39–11:08:19) | All 16 cases. |
| 2026-10-28 | M3 Monte Carlo `results/m3_monte_carlo` (3 PENGWIN; 200 draws gmNCC + 200 NCC at 5% noise, 100 draws at 2/10/20%) | Local RTX 5070 | 6 (float64 registrations 8–12 s each in a 1-case smoke run; 2400 registrations) | 1.86 (11:08:24–12:59:59) | float64 is slow on this consumer GPU (FP64 rate 1/64); Triton float32 cannot resolve the sub-0.01 mm errors (float32 geometry). Only 1 case ran (pengwin004, 4 bodies, 800 registrations, 7–13 s each): the other 9 candidates had a body centroid outside a view. |
| 2026-10-28 | M3 depth diagnostic `results/m3_depth_diagnostic` (6 DeepFluoro x 6 view pairs, 10 PENGWIN x 4) | Local RTX 5070 | 0.25 (2-case dev run 11 s after data caching; DeepFluoro loading dominates) | 0.03 (13:06:54–13:08:34) | |
| 2026-10-28 | M3 Monte Carlo extension `results/m3_monte_carlo_ext` (pengwin002, pengwin008 with out-of-view bodies static; same draws per level) | Local RTX 5070 | 2.5 (2 moving bodies per case vs 4 for pengwin004's 1.86 h) | 1.53 (13:08:36–14:40:33) | 1400 registrations, 2.3–5.6 s each. |
| 2026-10-28 | M3 MC uncertainty `results/m3_mc_uncertainty` (re-derives per-draw msTRE of the logged MC runs) | Local CPU | 0.05 (dev run about 2 min) | 0.01 (14:48:25–14:48:49) | No GPU. |
| 2026-10-28 | M3 MC confirmation `results/m3_monte_carlo_confirm` (pengwin002, gmNCC, 5%, 1000 fresh draws) | Local RTX 5070 | 1.3 (4.3 s per registration in the extension) | 1.13 (14:48:25–15:56:31) | 4.1 s per registration. |
| 2026-10-28 | M4 DeepDRR geometry check `results/m4_deepdrr_geometry` (phantom + PENGWIN 002, 4 views) | Local RTX 5070 | 0.1 (dev runs) | 0.05 (18:53:40-18:56:27) | DeepDRR 0.4-1.5 s per 1436 px view (step 0.1 mm). |
| 2026-10-28 | M4 gate attempt 1 (commit 27a2406; stopped after 1 case, see DECISIONS) | Local RTX 5070 | 3.0 | 0.3 (stopped) | Output kept in `cache/stopped_runs/`, not reported. |
| 2026-10-28 | M4 gate `results/m4_registration` (revised registration; 20 calib cases; 4 conditions at s = 1 + DeepDRR capture ladder of 6 init scales) | Local RTX 5070 | 3.5 (dev check `cache/pilot/m4_p7`: 25-60 s per registration, 9 per case, K up to 6) | 3.25 (19:58:07-23:13:16) | 180 registrations, median 36 s; 20 DeepDRR scenes. |
| 2026-10-28 | M4 analysis `results/m4_analysis` | Local CPU | - | 0.005 (23:13:37-23:13:54) | No GPU. |
| 2026-10-28 | M4 ablation `results/m4_registration_nosearch` | Local RTX 5070 | 1.0 | not run | Replaced by the start-subset analysis of the gate's own registrations (`experiments/m4_analysis.py`, CPU). |
| 2026-10-29 | M5 calibration attempt 1 (commit e1c17b0; stopped after 4 cases, GPU memory spill) | Local RTX 5070 | 3.5 | 1.1 (23:48-00:55) | Not reported; see DECISIONS. |
| 2026-10-29 | M5 calibration `results/m5_calibration` (re-run with memory fixes; 300 MAP registrations + predictions) | Local RTX 5070 | 3.0 (dev: 16-41 s per registration, about 5 min per case incl. DeepDRR) | 2.63 (01:12:53-03:50:56) | |
| 2026-10-29 | M5 analysis `results/m5_analysis` | Local CPU | - | 0.001 | |
| 2026-10-29 | M5 DeepFluoro `results/m5_deepfluoro` (6 specimens x 10 view sets, Protocol B) | Local RTX 5070 | 0.5 (smoke test: 16 s per 2-view registration) | 0.28 (03:54:04-04:10:47) | 57 registrations. |
| 2026-10-29 | M5 DeepFluoro free-sacrum diagnostic `results/m5_deepfluoro_free_sacrum` | Local RTX 5070 | 0.4 | 0.39 (04:15:03-04:38:32) | 57 registrations, 3 free bodies. |
| 2026-10-29 | M5 DeepFluoro analysis `results/m5_deepfluoro_analysis` | Local CPU | - | 0.001 | |
| 2026-10-29 | M6 planner gate attempts 1-2 (out of memory at 6 views; see DECISIONS) | Local RTX 5070 | 2.0 | <= 0.06 and <= 1.0 (04:59-05:03, 05:04-06:05; end times are upper bounds) | Not reported. |
| 2026-10-29 | M6 planner gate `results/m6_planner` (5 dev cases x 13 trajectories x 6 shots, light simulator) | Local RTX 5070 | 2.0 (pilot: about 17 s per shot) | 1.99 (06:05:58-08:05:11) | 65 trajectories, about 2 min each. |
| 2026-10-29 | M6 second-view landscape `results/m6_view_landscape` | Local RTX 5070 | 0.2 | 0.04 (08:05:59-08:08:13) | |
| 2026-10-29 | M7 real-image residual statistics `results/m7_real_residuals` (DeepFluoro Protocol B, 57 views) | Local RTX 5070 | 0.2 | 0.12 (09:00:55-09:08:23) | |
| 2026-10-29 | M7 realism check attempt 1 (A = 1, 3.654; stopped after 1 case to run A = 0.5, 1) | Local RTX 5070 | 1.0 | 0.13 (09:12:33-09:20:20) | Not reported; `cache/stopped_runs/m7_realism_check_attempt1`. |
| 2026-10-29 | M7 realism check `results/m7_realism_check` (6 dev cases x 4 view sets x A = 0.5, 1; original registration) | Local RTX 5070 | 0.8 | 0.53 (09:20:34-09:52:20) | 48 registrations, 4 starts. |
| 2026-10-29 | M7 failure diagnostic `results/m7_failure_diagnostic` (stopped by design after pengwin002) | Local RTX 5070 | 2.5 | 0.13 (09:52:47-10:00:19) | 6 registrations x 2. |
| 2026-10-29 | M7 realism check, MAP in every stage `results/m7_realism_check_map` (2 starts) | Local RTX 5070 | 0.6 | 0.43 (10:00:50-10:26:44) | |
| 2026-10-29 | M7 failure diagnostic, MAP registration `results/m7_failure_diagnostic_map` (15 gross failures) | Local RTX 5070 | 0.4 | 0.26 (10:27:29-10:42:49) | |
| 2026-10-29 | M7 realism check with body hop: out of memory (64 px search batch), then untempered run stopped | Local RTX 5070 | - | 0.2 (10:48:33-10:49:30, 10:50:38-11:01:23) | Not reported; `cache/stopped_runs/m7_realism_check_hop_*`. |
| 2026-10-29 | M7 realism check, tempered registration `results/m7_realism_check_temper4` (4 starts, body hop, temper 4) | Local RTX 5070 | 0.8 | 0.75 (11:01:42-11:46:36) | 56 s per registration. |
| 2026-10-29 | M7 planner pilots `cache/pilot/m7_p1`, `m7_p2` (2 dev cases x 3 policies, A = 1) | Local RTX 5070 | 0.7 | 0.64 (pilot 1 38 min; pilot 2 30 min) | 31-81 s per registration (1-6 views), 4 s per planning step. |
| 2026-10-29 | M7 calibration `results/m7_calibration` (30 calib cases x 5 view sets, light_real A = 1, M7 registration) | Local RTX 5070 | 2.5 (pilot: about 45 s per 1-3 view cold-start registration) | 1.94 (13:00:25-14:57:08) | 150 registrations; first launch stopped before it started (wrong start set), not reported. |
| 2026-10-29 | M7 S1 main, first 20 test cases `results/m7_main` (10 policies incl. random x 5, budget 6, A = 1) | Local RTX 5070 | 15 (pilot 2: 31-81 s per registration, about 45 unique registrations per case) | 4.1 (15:04-19:09, 3 cases) | Resumable; second 20 cases later. Closed at 3 cases (scope restored with rented GPUs, DECISIONS); actual logged when closed. |
| 2026-10-29 | M7 DeepFluoro Protocol B re-run `results/m7_deepfluoro_protocolB` (M7 registration, 57 registrations) | Local RTX 5070 | 0.5 (smoke test: 15-19 s per registration) | 0.34 (19:09:12-19:29:53) | |
| 2026-10-29 | M7 S4 attempt 1 (crashed in the gradient policy on subject01; DECISIONS) | Local RTX 5070 | 4 | 0.1 (19:29:56-19:36) | Not reported; `cache/stopped_runs/m7_deepfluoro_planning_crash1`. |
| 2026-10-29 | M7 real-image diagnostic `results/m7_deepfluoro_protocolB_search` (M7 registration with M5's 4 starts incl. translation search; post hoc) | Local RTX 5070 | 0.6 (Protocol B re-run 0.34 h with 2 starts) | 0.51 (23:58:40-00:29:21) | After S4. |
| 2026-10-29 | M7 S4 DeepFluoro planning `results/m7_deepfluoro_planning` (5 specimens x 4 draws, 9 trajectories, budget 5) | Local RTX 5070 | 4 (smoke test: 17 s per registration; about 30 unique registrations per specimen and draw) | 4.3 (19:39:17-23:58:04, attempt 2 at 9d2d20f) | |
| 2026-10-29 | M7 rented runs: S1 cases 4-60, S2 and S3 (15 cases each), hardware check (pengwin031) | Rented (4-8 GPUs, RTX 4090/5090 class) | 50-90 GPU-hours (about 130 h of single jobs at the local pace: S1 about 90 min per case, S2 about 125, S3 about 50; 2-3 jobs per GPU); refined by the benchmark | pod 2026-10-29 23:50 UTC to its termination after the last job (2026-10-30 11:27 UTC): about 11.7 h x 4 GPUs = 47 GPU-hours (about $56) for all rented work (this row, the S2 dev check and the S2 re-run). Jobs: S1 57 cases 110.2 job-hours (median 114 min per case), S2 first run 29.8 (122), S3 14.9 (58), hardware check 2.7; 88 jobs, 0 failed attempts; 6 jobs per GPU, launch-bound| RunPod pod, 4x RTX 5090 (driver 595.91, 60 vCPU, 251 GB RAM, $4.80/h), started 2026-10-29 23:50:36 UTC; queue launched 23:57:43 UTC with 4 jobs per GPU (GPUs 85-100% busy). No separate dev benchmark (cost): speed judged from the first jobs. Setup = the steps of tools/cloud/setup.sh run in parallel by hand (env; PENGWIN via aria2c, md5 verified, only the 60 test cases extracted). Code 6d5cc7f (study code = b8f2d20). |
| 2026-10-30 | M7 S2 dev check (untracked fix; DECISIONS): 4 dev cases x old/new code, policy fixed, budget 4 | Rented (same pod, next to the queue) | about 1.3 GPU-hours of jobs (8 jobs x 10 min), no extra pod time | | Diagnostic; `cache/devcheck`. |
| 2026-10-30 | M7 S2 re-run `results/m7_untracked_v2_parts` (15 test cases, fixed untracked registration) | Rented (same pod; second queue, at most 5 jobs per GPU in total) | 30 job-hours (S2 first run: 63-170 min per case at 4 jobs per GPU); about 2 h more pod time (8 GPU-hours) after the first queue | 31.3 job-hours (05:35-11:27 UTC, median 121 min per case, 15 jobs, 0 failed); pod time after the first queue ended (10:39 UTC): 0.8 h (3 GPU-hours), counted in the pod total above| |
| 2026-10-30 | M7 oracle-start ablation `results/m7_oracle` (first 30 test cases, S1 setting, 10 policies, random x 3; DECISIONS) | Local RTX 5070 | 18 (dev pilot: 10-35 s per registration with one start; about 35 min per case) | 20.6 (2026-10-30 08:50:42 to 10-31 05:28:33; 41 min per case) | Commit 959fd89. |
| 2026-10-31 | Wrong-basin diagnostic attempt 1 (stopped at pengwin051: TRE check tolerance; LOG) | Local RTX 5070 | - | <= 0.64 (05:33:15-06:11; end time is an upper bound) | Not reported; `cache/stopped_runs/m7_oracle_failure_diagnostic_partial`. |
| 2026-10-31 | Wrong-basin diagnostic `results/m7_oracle_failure_diagnostic` (112 failing registrations, oracle and S1) | Local RTX 5070 | 1.3 (16 of about 105 registrations in 11 min) | 1.29 (06:11:44-07:29:14) | Commit e67a5d3. |
| 2026-10-31 | M7 oracle-basin ablation `results/m7_oracle_basin_parts` (first 30 test cases, S1 setting, 10 policies, random x 3; DECISIONS 2026-10-31) | Rented: RunPod 1x RTX 5090 ($1.23/h incl. disk; driver 595.91, 13.6 CPU cores, 125 GB RAM) | About 4 h of pod time, about $5: setup 0.75 h (env 24 min, data 33 min in parallel, tests 6 min); queue about 3.3 h (30 jobs, 6 per GPU, about 40 min per job; dev pilot on the pod: 7-14 s per registration alone, 1.6 min for 7 registrations vs 3.3 min for the oracle-start pilot on the RTX 5070) | Queue 6.47 h (13:46:33-20:15:01 UTC; 30 jobs ok, 0 failed; 33-126 min per job at 6 per GPU, 36.9 job-hours); pod about 7.5 h from creation (13:01) to termination by the human (results verified at 20:24 UTC, md5 of all 240 part files equal), about $9 | Pod created about 13:01 UTC; queue launched 13:46:33 UTC. Code fae36e4. Underestimate: jobs took 1.6x the pilot-based 40 min (cases with 4-5 bodies and 6-view registrations dominate; the pilot used budget 4). |
| 2026-10-31 | Projected-overlap analysis `results/m7_overlap` (60 S1 scenes rebuilt, clinical-view renders at 128 px) | Local RTX 5070 | 0.3 (smoke test: 16 s per case) | 0.27 (about 16 min) | Ran next to nothing else. |
| 2026-10-31 | Certificate ablation `results/m7_certificate_ablation` (posterior recomputed at the 4086 unique S1 registrations, 3 bound variants) | Local RTX 5070 | 1.6 (smoke test: 68 registrations of pengwin031 in 1.9 min incl. scene build) | about 1.5 (18:00-19:3x local, 60 cases) | Resumable per case. |
| 2026-10-31 | M7 S5 persistent model error (`results/m7_segerror_parts`, 15 test cases, 5 policies, random x 3; DECISIONS 2026-11-01) | Local RTX 5070, 2 jobs on the GPU (tools/cloud/queue.py) | about 8-10 h wall clock (S3 took about 58 job-minutes per case on rented GPUs) | 9.0 h wall clock (2026-10-31 23:10 CDT to 2026-11-01 07:12 CST), 1068 job-minutes (35-114 per case) | code d140444 (13 parts at 03403b1, no study-code change) |
