from __future__ import annotations

import time
from typing import Callable

from .models import JobRecord, LogicalGPU


def run_job(
    job: JobRecord,
    gpu: LogicalGPU,
    on_complete: Callable[[str, bool], None],
) -> None:
    """
    Simulate a GPU workload on the assigned logical GPU:
      1. Allocate ~required_mem_mb of VRAM on the assigned CUDA stream.
      2. Run a short matmul burst so SM utilisation registers in NVML.
      3. Hold the allocation for expected_runtime_s, then release.

    Designed to run in a thread pool. Calls on_complete(job_id, success)
    when done regardless of outcome.
    """
    success = True
    try:
        _execute(job, gpu)
    except Exception:
        success = False
    finally:
        on_complete(job.job_id, success)


def _execute(job: JobRecord, gpu: LogicalGPU) -> None:
    try:
        import torch
    except ImportError:
        time.sleep(job.expected_runtime_s)
        return

    if not torch.cuda.is_available() or gpu.stream is None:
        # CPU fallback for test environments without a GPU
        time.sleep(job.expected_runtime_s)
        return

    with torch.cuda.stream(gpu.stream):
        # Allocate the requested VRAM slice (float32 = 4 bytes per element)
        n_floats = (job.required_mem_mb * 1024 * 1024) // 4
        buf = torch.empty(n_floats, dtype=torch.float32, device="cuda")

        # Short matmul burst — makes SM utilisation visible in NVML
        side = min(2048, max(256, int(n_floats ** 0.5)))
        a = torch.randn(side, side, device="cuda")
        b = torch.randn(side, side, device="cuda")
        for _ in range(5):
            c = torch.mm(a, b)
        gpu.stream.synchronize()

        # Hold the allocation for the job's expected lifetime
        hold_s = max(0.0, job.expected_runtime_s - 0.5)
        time.sleep(hold_s)

        # Explicit release before on_complete() updates free_mem accounting
        del buf, a, b, c
        torch.cuda.empty_cache()
