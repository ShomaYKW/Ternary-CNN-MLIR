"""Environment record stored next to every benchmark result."""
import datetime as dt
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Dict, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _run(cmd: list, cwd: Optional[Path] = None) -> Optional[str]:
    """Run a command, return stripped stdout, or None on any failure (missing tool, non-zero exit)."""
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    except Exception:
        return None


def _read(path: str) -> Optional[str]:
    try:
        return Path(path).read_text().strip()
    except Exception:
        return None


def _cpu_model() -> Optional[str]:
    info = _read("/proc/cpuinfo")
    if info:
        for line in info.splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def collect(pipeline: Optional[str] = None) -> Dict[str, object]:
    """Snapshot of hardware, OS, scheduler, software and compiler settings."""
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    try:
        import torch
        torch_version = torch.__version__
    except Exception:
        torch_version = None

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        # hardware / OS
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "cpu_affinity": affinity,                         # expect [0] when run under `taskset -c 0`
        "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "kernel": platform.release(),
        # scheduler (Slurm)
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
        # threading knobs that could affect numpy / runtime
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        # software
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch_version,
        "mlir_opt_version": _run(["mlir-opt", "--version"]),
        "git_commit": _run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO),
        "git_dirty": bool(_run(["git", "status", "--porcelain"], cwd=REPO)),
        # compiler
        "pipeline": pipeline,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(collect(), indent=2))