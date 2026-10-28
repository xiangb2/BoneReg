# Data

Nothing under `data/` except this file is committed. Do not redistribute any dataset or any image derived from one (DRRs, overlays, simulated fluoroscopy).

| Dataset | Source | License | Local path | Size | Status |
|---|---|---|---|---|---|
| DeepFluoro (xvr-data preprocessed) | HuggingFace `eigenvivek/xvr-data`, folder `deepfluoro/` | CC BY-NC-ND 4.0 (HF card). Original DeepFluoro: CC BY-NC 4.0. Academic use only, no derivatives redistributed. | `data/xvr-data/deepfluoro/subject01..06` | 4.0 GB | Downloaded 2026-10-27 (366 views: 111/104/24/48/55/24) |
| DeepFluoro original HDF5 (`ipcai_2020_full_res_data.h5`) | JHU Data Archive, doi:10.7281/T1/IFSXNV/EAN9GH (linked from github.com/rg2/DeepFluoroLabeling-IPCAI2020) | CC BY-NC 4.0 | `data/deepfluoro_h5/ipcai_2020_full_res_data.h5` | 2.5 GB | Downloaded manually by the human 2026-10-27 (site blocks scripted downloads) |
| PENGWIN Task 1 (train) | Zenodo 10927452 (`PENGWIN_CT_train_images_part1/2.zip`, `PENGWIN_CT_train_labels.zip`) | Zenodo lists CC BY 4.0; other sources say CC BY-NC-SA. We treat it as **CC BY-NC-SA**. | `data/pengwin/images/NNN.mha`, `data/pengwin/labels/NNN.mha` (zips in `data/pengwin/zips/`) | 7.6 GB zipped | Downloaded 2026-10-27, md5 verified, 100 cases extracted |
| CTPelvic1K (dataset6/7) | Zenodo 4588403 | CC BY 4.0 | `data/ctpelvic1k/` | 8.8 + 6.0 GB | Not downloaded. Check overlap with PENGWIN (both from Beijing Jishuitan?) and whether CLINIC cases are fractured before using as "intact". |
| TotalSegmentator v3.0.0 | Zenodo 6802613 (record 22688904), single 37.4 GB zip | CC BY 4.0 | `data/totalseg/` | 37.4 GB | Not downloaded (needed for the intact-CT study, M7) |

## Checksums (from Zenodo)
- `PENGWIN_CT_train_labels.zip` md5 77b3a29d528c719a917e6f90eb9b20d4
- `PENGWIN_CT_train_images_part1.zip` md5 1d7cd8dc537ba12c61165f1be3e86022
- `PENGWIN_CT_train_images_part2.zip` md5 308a619a9c24fbcfbd197127c4cb39fb

## Manual download instructions (DeepFluoro HDF5)
1. Open https://doi.org/10.7281/T1/IFSXNV/EAN9GH in a browser (JHU Data Archive).
2. Download `ipcai_2020_full_res_data.h5` (about 2.5 GB), accepting the archive's terms if asked.
3. Save it as `C:\BoneReg\data\deepfluoro_h5\ipcai_2020_full_res_data.h5`.

## Notes
- xvr views flagged as questionable and excluded from evaluation: subject01 003, 050; subject04 002, 004.
- `.pt` files: load with `torch.load(path, weights_only=True)`.
