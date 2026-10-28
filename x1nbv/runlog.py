"""Provenance for every run: config, seed, git commit, timestamp (brief rule 0.1)."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    # rstrip only: `git status --porcelain` lines start with a significant space (" M file")
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL).rstrip()
    except Exception:
        return "unknown"


def run_metadata(seed: int | None = None) -> dict[str, Any]:
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    dirty_files = [line[3:] for line in dirty.splitlines()] if dirty not in ("", "unknown") else []
    code_dirty = [f for f in dirty_files if f.endswith((".py", ".yaml", ".yml", ".toml"))]
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(dirty) if dirty != "unknown" else None,
        "dirty_files": dirty_files,
        "code_dirty": bool(code_dirty),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": seed,
        "host": platform.node(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def start_run(out_dir: str | Path, config: dict[str, Any], seed: int | None = None) -> Path:
    """Create the run folder and write config.yaml + meta.json before any work starts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    meta = run_metadata(seed)
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def finish_run(out_dir: str | Path, summary: dict[str, Any]) -> None:
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
