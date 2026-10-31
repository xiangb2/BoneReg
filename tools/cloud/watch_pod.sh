#!/bin/bash
# Local (WSL): copy the pod's result parts and job logs every --interval seconds; exit with a message
# when a job attempt fails or the queue finishes (after a final copy). Usage: bash tools/cloud/watch_pod.sh [host] [interval]
# PARTS (env) = the results/ part folders to copy (default: the M7 studies); LOGS (env) = the local log copy.
HOST=${1:-x1pod}
INTERVAL=${2:-1800}
PARTS=${PARTS:-"m7_main_parts m7_untracked_parts m7_noise05_parts m7_hwcheck_parts"}
LOGS=${LOGS:-cache/cloud_logs}
REMOTE=/workspace/BoneReg
cd /mnt/c/BoneReg
mkdir -p "$LOGS"
sync_back() {
  for p in $PARTS; do rsync -a "$HOST:$REMOTE/results/$p" results/ 2>/dev/null; done
  rsync -a "$HOST:$REMOTE/cloud_logs/" "$LOGS/" 2>/dev/null
}
seen=0
while true; do
  sync_back
  q=$LOGS/queue.out
  failed=$(grep -c FAILED "$q" 2>/dev/null)
  done_jobs=$(grep -c "FAILED\|rc 0" "$q" 2>/dev/null)
  if [ "${failed:-0}" -gt "$seen" ]; then
    echo "$(date +%T) job attempt failed:"; grep FAILED "$q" | tail -3; exit 2
  fi
  if grep -q "queue finished" "$q" 2>/dev/null; then
    sync_back; echo "$(date +%T) queue finished: $(grep -c 'rc 0' "$q") jobs ok, ${failed:-0} failed attempts"; exit 0
  fi
  if ! ssh -o ConnectTimeout=20 "$HOST" true 2>/dev/null; then echo "$(date +%T) pod unreachable"; exit 3; fi
  sleep "$INTERVAL"
done
