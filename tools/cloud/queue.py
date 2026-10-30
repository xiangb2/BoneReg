"""Run shell jobs on the GPUs of one machine, several workers per GPU, longest first (M7 cloud runs).

Jobs file (`tools/cloud/make_jobs.py`): one job per line, tab-separated
    <job id>  <estimated minutes>  <done path>  <command>
(# starts a comment). A job is skipped when its done path exists (the study driver writes summary.json
last), so the queue can be restarted after a failure; the commands carry --resume. Each job runs in the
repo root with CUDA_VISIBLE_DEVICES = its worker's GPU and --threads CPU threads; its output goes to
<log dir>/<job id>.log and <log dir>/status.csv gets one row per attempt (job, GPU, start, end, exit
code). A failed job is retried --retries times. Create <log dir>/STOP to let running jobs finish and
start no new ones. --max-total-per-gpu N (a second queue next to a running one): a job starts on a GPU
only while fewer than N experiment processes (python running experiments/..., counted from /proc by
their CUDA_VISIBLE_DEVICES, whichever queue started them) use it, so the GPU memory stays bounded.

Launch detached so it survives the SSH session:
    setsid nohup python tools/cloud/queue.py jobs.tsv --per-gpu 3 > cloud_logs/queue.out 2>&1 &
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import threading
import time
from pathlib import Path


def read_jobs(path: Path) -> list[dict]:
    jobs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        jid, est, done, cmd = line.split("\t", 3)
        jobs.append({"id": jid, "est": float(est), "done": done, "cmd": cmd})
    ids = [j["id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate job ids")
    return sorted(jobs, key=lambda j: -j["est"])


def running_on(gpu: int) -> int:
    """Python processes running an experiments/ script with CUDA_VISIBLE_DEVICES = gpu (from any queue)."""
    tag, n = f"CUDA_VISIBLE_DEVICES={gpu}".encode(), 0
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().split(b"\0")
            if not cmd or not cmd[0].endswith(b"python") or not any(b"experiments/" in a for a in cmd[1:]):
                continue
            env = (p / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        n += tag in env
    return n


def gpu_indices(spec: str | None) -> list[int]:
    if spec:
        return [int(g) for g in spec.split(",")]
    out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    return [int(x) for x in out.split()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU indices (default: all)")
    ap.add_argument("--per-gpu", type=int, default=2, help="concurrent jobs per GPU")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per job (OMP/MKL)")
    ap.add_argument("--log-dir", default="cloud_logs")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--max-total-per-gpu", type=int, default=0,
                    help="start a job only while fewer than this many experiment processes (any queue) use its GPU; 0 = off")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    logs = root / args.log_dir
    logs.mkdir(parents=True, exist_ok=True)
    pending = [j for j in read_jobs(Path(args.jobs)) if not (root / j["done"]).exists()]
    gpus = gpu_indices(args.gpus)
    lock = threading.Lock()
    status = logs / "status.csv"
    if not status.exists():
        status.write_text("job,gpu,attempt,start,end,seconds,returncode\n", encoding="utf-8")
    attempts: dict[str, int] = {}
    print(f"{len(pending)} jobs, GPUs {gpus}, {args.per_gpu} per GPU", flush=True)

    cap = args.max_total_per_gpu
    gpu_locks = {g: threading.Lock() for g in gpus}

    def worker(gpu: int) -> None:
        while True:
            if (logs / "STOP").exists():
                return
            with gpu_locks[gpu]:  # one start at a time per GPU (the capacity check sees the previous start)
                while cap > 0 and running_on(gpu) >= cap:
                    with lock:
                        if not pending or (logs / "STOP").exists():
                            return
                    time.sleep(30)
                with lock:
                    if not pending:
                        return
                    job = pending.pop(0)
                    attempts[job["id"]] = attempts.get(job["id"], 0) + 1
                    n = attempts[job["id"]]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                           OPENBLAS_NUM_THREADS=str(args.threads))
                t0 = time.time()
                log = open(logs / f"{job['id']}.log", "a", encoding="utf-8")
                log.write(f"\n== attempt {n} on GPU {gpu} at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{job['cmd']}\n")
                log.flush()
                before = running_on(gpu) if cap > 0 else 0
                proc = subprocess.Popen(job["cmd"], shell=True, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                for _ in range(60 if cap > 0 else 0):  # hold the GPU until the job's interpreter is visible
                    if proc.poll() is not None or running_on(gpu) > before:
                        break
                    time.sleep(1.0)
            rc = proc.wait()
            log.close()
            t1 = time.time()
            with lock:
                with open(status, "a", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerow([job["id"], gpu, n, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
                                            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t1)), round(t1 - t0), rc])
                ok = rc == 0 and (root / job["done"]).exists()
                print(f"{job['id']} gpu {gpu} attempt {n}: rc {rc}, {(t1 - t0) / 60:.1f} min{'' if ok else ' FAILED'}", flush=True)
                if not ok and n <= args.retries:
                    pending.insert(0, job)

    threads = [threading.Thread(target=worker, args=(g,)) for _ in range(args.per_gpu) for g in gpus]  # longest jobs spread over GPUs
    for t in threads:
        t.start()
        time.sleep(2.0)  # stagger CUDA context creation and data loading
    for t in threads:
        t.join()
    print("queue finished" + (" (STOP)" if (logs / "STOP").exists() else ""), flush=True)


if __name__ == "__main__":
    main()
