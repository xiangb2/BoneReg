#!/bin/bash
# Local GPU plan after the scope restoration (DECISIONS, "M7 scope restored with rented GPUs"):
# pause S1 (results/m7_main) after its 3rd case and close the run at 3 cases, then the DeepFluoro
# Protocol B re-run with the M7 registration, then S4 (DeepFluoro real-view planning).
set -u
cd /mnt/c/BoneReg
PY="env PYTHONPATH=/mnt/c/BoneReg $HOME/miniforge3/envs/x1/bin/python -W ignore"
REG="--n-starts 2 --search-starts none --select map_polished --coarse-prior --body-hop --temper 4"
CAL="--alpha-from results/m7_calibration_analysis/summary.json --alpha-key chosen.alpha --calib-summary results/m7_calibration_analysis/summary.json"
S1="--policies minimax aopt dopt eopt eig_full eig_diag fixed max_angle gradient random --random-seeds 5 --budget 6 --noise-amplitude 1.0"

until [ "$(grep -c "registrations," results/m7_main/stdout.log)" -ge 3 ]; do
  if ! pgrep -f "[e]xperiments/m7_study.py" > /dev/null; then echo "S1 not running before case 3 finished"; exit 1; fi
  sleep 30
done
pkill -f "[e]xperiments/m7_study.py"; sleep 10
if pgrep -f "[e]xperiments/m7_study.py" > /dev/null; then echo "S1 still running"; exit 1; fi
echo "S1 paused at $(date +%T) with $(ls results/m7_main/cases | grep -c _traj.csv) finished cases"
$PY experiments/m7_study.py --out results/m7_main --split test --n-cases 3 $S1 $CAL $REG --restart-from-prior --resume 2>&1 \
  | grep --line-buffered -v Warn >> results/m7_main/stdout.log
if [ ! -f results/m7_main/summary.json ]; then echo "closing S1 failed"; exit 1; fi
echo "S1 closed at $(date +%T)"

mkdir -p results/m7_deepfluoro_protocolB
$PY experiments/m5_deepfluoro.py --out results/m7_deepfluoro_protocolB --alpha-from results/m5_analysis/summary.json $REG 2>&1 \
  | grep --line-buffered -v Warn > results/m7_deepfluoro_protocolB/stdout.log
if [ ! -f results/m7_deepfluoro_protocolB/summary.json ]; then echo "Protocol B re-run failed"; exit 1; fi
echo "Protocol B re-run done at $(date +%T)"

mkdir -p results/m7_deepfluoro_planning
$PY experiments/m7_deepfluoro_planning.py --out results/m7_deepfluoro_planning --alpha-source results/m7_deepfluoro_protocolB/per_body.csv \
  --calib-summary results/m7_calibration_analysis/summary.json $REG --restart-from-prior 2>&1 \
  | grep --line-buffered -v Warn > results/m7_deepfluoro_planning/stdout.log
if [ ! -f results/m7_deepfluoro_planning/summary.json ]; then echo "S4 failed"; exit 1; fi
echo "S4 done at $(date +%T)"
