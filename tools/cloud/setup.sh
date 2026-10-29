#!/bin/bash
# Set up a rented Linux GPU machine for the M7 PENGWIN studies. Run from the repo root on the remote:
#   bash tools/cloud/setup.sh
# Steps (each skipped when already done): check the NVIDIA driver (torch 2.14.1+cu130 needs CUDA 13,
# driver >= 580); install miniforge and the x1 env with the pinned versions (tools/cloud/requirements_x1.txt
# = progress/env_x1_freeze.txt with its one local-path entry pinned); download PENGWIN Task 1 from
# Zenodo 10927452 (md5 checked, as data/README.md) and extract it to data/pengwin/{images,labels};
# check torch + CUDA + Triton; run the unit tests (DeepFluoro tests skip without that data).
# Only PENGWIN is needed here; DeepFluoro runs stay on the local machine.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
CONDA=${CONDA:-$HOME/miniforge3}
PY=$CONDA/envs/x1/bin/python

echo "== GPU"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$drv" -lt 580 ]; then
  echo "NVIDIA driver $drv < 580: torch 2.14.1+cu130 needs CUDA 13. Pick a machine with a newer driver."
  exit 1
fi
nproc; free -g | head -2; df -h "$REPO" | tail -1

echo "== env"
if [ ! -x "$CONDA/bin/conda" ]; then
  curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA"
fi
if [ ! -x "$PY" ]; then
  "$CONDA/bin/conda" create -y -q -n x1 -c conda-forge python=3.11.18
fi
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r tools/cloud/requirements_x1.txt
"$PY" -m pip check || true

echo "== PENGWIN"
mkdir -p data/pengwin/zips data/pengwin/images data/pengwin/labels
BASE=https://zenodo.org/records/10927452/files
for entry in PENGWIN_CT_train_labels.zip:77b3a29d528c719a917e6f90eb9b20d4 \
             PENGWIN_CT_train_images_part1.zip:1d7cd8dc537ba12c61165f1be3e86022 \
             PENGWIN_CT_train_images_part2.zip:308a619a9c24fbcfbd197127c4cb39fb; do
  z=${entry%%:*}; md5=${entry##*:}; f=data/pengwin/zips/$z
  if [ -f "$f.ok" ]; then continue; fi
  # Zenodo gives about 1.5 MB/s per connection: use 8 parallel ranges (aria2c) when possible (75 MB/s on RunPod)
  command -v aria2c > /dev/null || { [ "$(id -u)" = 0 ] && apt-get update -qq && apt-get install -y -qq aria2 > /dev/null; } || true
  if command -v aria2c > /dev/null; then
    aria2c -q -x 8 -s 8 -k 20M --max-tries=10 --retry-wait=5 -d "$(dirname "$f")" -o "$z" "$BASE/$z?download=1"
  else
    curl -fL --retry 5 --retry-delay 10 -C - -o "$f" "$BASE/$z?download=1"
  fi
  got=$(md5sum "$f" | cut -d" " -f1)
  if [ "$got" != "$md5" ]; then echo "md5 mismatch for $z ($got); delete it and rerun"; exit 1; fi
  touch "$f.ok"
done
# extract with Python (isolated mode, run from the repo root, not from inside data/)
"$PY" -I - "$REPO/data/pengwin" <<'EOF'
import shutil, sys, zipfile
from pathlib import Path
root = Path(sys.argv[1])
n = 0
for z, sub in (("PENGWIN_CT_train_images_part1.zip", "images"), ("PENGWIN_CT_train_images_part2.zip", "images"),
               ("PENGWIN_CT_train_labels.zip", "labels")):
    with zipfile.ZipFile(root / "zips" / z) as f:
        for info in f.infolist():
            name = Path(info.filename).name
            if not name.endswith(".mha") or len(name) != 7:
                continue
            out = root / sub / name
            if out.exists() and out.stat().st_size == info.file_size:
                continue
            with f.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
            n += 1
print(f"extracted {n} files;", len(list((root / "images").glob("*.mha"))), "images,", len(list((root / "labels").glob("*.mha"))), "labels")
EOF

echo "== check"
PYTHONPATH=$REPO "$PY" -c "import torch, triton, nanodrr; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0)); x = torch.randn(1000, device='cuda'); print('cuda ok', float(x.sum()) == float(x.sum()))"
echo "== tests"
PYTHONPATH=$REPO "$PY" -m pytest -q -p no:cacheprovider 2>&1 | tail -5 || true
echo "setup done"
