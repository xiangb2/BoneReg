"""M0: render the DeepFluoro subject01 volume with nanodrr and benchmark backends.

Measures forward and forward+backward (gradient w.r.t. a 6-DoF pose perturbation)
throughput for the torch and Triton backends at several detector sizes, checks that
the two backends agree, and saves a rendered image for visual inspection.

Usage (WSL):
    python experiments/m0_benchmark.py --volume data/xvr-data/deepfluoro/subject01/volume.nii.gz \
        --out results/m0_benchmark
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from nanodrr.camera import make_rt_inv
from nanodrr.data import Subject
from nanodrr.drr import DRR
from nanodrr.registration import Registration

# DeepFluoro C-arm geometry (brief Section 3.1): SDD 1020 mm, 1436 px at 0.194 mm after crop.
SDD = 1020.0
FULL_PX = 1436
FULL_SPACING = 0.194
SID = 800.0  # placeholder source-to-isocenter distance for M0 only; M1 derives it from GT poses


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "no-commit"


def make_drr(height: int, device: torch.device) -> DRR:
    spacing = FULL_SPACING * FULL_PX / height
    return DRR.from_carm_intrinsics(SDD, spacing, spacing, 0.0, 0.0, height, height, device=device, dtype=torch.float32)


def time_fn(fn, n_warmup: int, n_iter: int) -> float:
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_iter


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--volume", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[128, 200, 256])
    p.add_argument("--n-samples", type=int, nargs="+", default=[250, 500])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    p.add_argument("--n-iter", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    subject = Subject.from_filepath(args.volume).to(device)
    _ = subject.image  # build the mu cache once

    rot = torch.zeros(1, 3, device=device)
    xyz = torch.tensor([[0.0, -SID, 0.0]], device=device)  # PA: source posterior of isocenter
    rt_inv = make_rt_inv(rot, xyz, orientation="PA", isocenter=subject.isocenter)

    # Visual check + backend agreement at 200 px
    drr = make_drr(200, device)
    with torch.no_grad():
        img_torch = drr(subject, rt_inv, n_samples=500, backend="torch")
        img_triton = drr(subject, rt_inv, n_samples=500, backend="triton")
    rel = ((img_torch - img_triton).norm() / img_torch.norm()).item()
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(img_torch[0, 0].cpu(), cmap="gray")
    axs[0].set_title("torch")
    axs[1].imshow(img_triton[0, 0].cpu(), cmap="gray")
    axs[1].set_title("triton")
    im = axs[2].imshow((img_torch - img_triton)[0, 0].cpu(), cmap="RdBu")
    axs[2].set_title(f"diff (rel L2 {rel:.2e})")
    plt.colorbar(im, ax=axs[2])
    for a in axs:
        a.axis("off")
    fig.savefig(out / "m0_render_200px.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for size in args.sizes:
        drr = make_drr(size, device)
        for n_samples in args.n_samples:
            for B in args.batch:
                rt_b = rt_inv.expand(B, -1, -1).contiguous()
                for backend in ["torch", "triton"]:
                    torch.cuda.reset_peak_memory_stats()

                    def fwd():
                        with torch.no_grad():
                            drr(subject, rt_b, n_samples=n_samples, backend=backend)

                    reg = Registration(subject, rt_b, drr.k_inv, drr.sdd, size, size).to(device)

                    def fwd_bwd():
                        img = reg(n_samples=n_samples, backend=backend)
                        loss = img.square().mean()
                        loss.backward()
                        reg.zero_grad(set_to_none=True)

                    try:
                        t_f = time_fn(fwd, 3, args.n_iter)
                        t_fb = time_fn(fwd_bwd, 3, args.n_iter)
                        mem = torch.cuda.max_memory_allocated() / 2**20
                        status = "ok"
                    except torch.OutOfMemoryError:
                        t_f = t_fb = float("nan")
                        mem = float("nan")
                        status = "oom"
                        torch.cuda.empty_cache()
                    row = dict(
                        size=size,
                        n_samples=n_samples,
                        batch=B,
                        backend=backend,
                        fwd_ms=1e3 * t_f,
                        fwd_bwd_ms=1e3 * t_fb,
                        fwd_images_per_s=B / t_f,
                        fwd_bwd_images_per_s=B / t_fb,
                        peak_mem_mib=mem,
                        status=status,
                    )
                    rows.append(row)
                    print(json.dumps(row))

    meta = dict(
        volume=args.volume,
        volume_shape=list(subject.image.shape),
        seed=args.seed,
        commit=git_commit(),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        host=platform.node(),
        torch_vs_triton_rel_l2_200px=rel,
        sid_placeholder=SID,
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "benchmark.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
