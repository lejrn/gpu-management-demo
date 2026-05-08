from __future__ import annotations

import threading
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .models import JobRecord, JobStatus, LogicalGPU


class GPUBroker:
    """Thread-safe multi-tenant GPU job broker with best-fit bin-packing."""

    def __init__(self, n_gpus: int = 4, mem_per_gpu_mb: int = 1536):
        self._lock = threading.Lock()
        self.jobs: Dict[str, JobRecord] = {}
        self._queue: List[str] = []  # ordered job IDs (FIFO within priority)
        self.gpus: Dict[str, LogicalGPU] = self._init_gpus(n_gpus, mem_per_gpu_mb)

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _init_gpus(n: int, mem_mb: int) -> Dict[str, LogicalGPU]:
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
        except ImportError:
            cuda_ok = False

        gpus: Dict[str, LogicalGPU] = {}
        for i in range(n):
            gid = f"lg-{i}"
            stream = torch.cuda.Stream() if cuda_ok else None
            gpus[gid] = LogicalGPU(gpu_id=gid, total_mem_mb=mem_mb, stream=stream)
        return gpus

    # ------------------------------------------------------------------ public

    def submit(self, job: JobRecord) -> None:
        with self._lock:
            self.jobs[job.job_id] = job
            self._queue.append(job.job_id)

    def try_schedule(self) -> Optional[Tuple[JobRecord, LogicalGPU]]:
        """
        Walk the queue in order; assign the first job that fits a GPU using
        best-fit (least remaining free memory that still satisfies the request).
        Returns (job, gpu) with state already mutated, or None.
        """
        with self._lock:
            for job_id in self._queue:
                job = self.jobs[job_id]
                gpu = self._best_fit(job.required_mem_mb)
                if gpu is not None:
                    self._queue.remove(job_id)
                    gpu.free_mem_mb -= job.required_mem_mb
                    gpu.running_jobs.append(job_id)
                    job.status = JobStatus.RUNNING
                    job.assigned_gpu = gpu.gpu_id
                    job.started_at = datetime.utcnow()
                    return job, gpu
        return None

    def complete_job(self, job_id: str, success: bool = True) -> None:
        with self._lock:
            job = self.jobs[job_id]
            gpu = self.gpus[job.assigned_gpu]
            gpu.free_mem_mb += job.required_mem_mb
            if job_id in gpu.running_jobs:
                gpu.running_jobs.remove(job_id)
            job.status = JobStatus.COMPLETED if success else JobStatus.FAILED
            job.completed_at = datetime.utcnow()

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued job. Running jobs cannot be preempted."""
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None or job.status != JobStatus.QUEUED:
                return False
            self._queue.remove(job_id)
            job.status = JobStatus.CANCELLED
            job.completed_at = datetime.utcnow()
            return True

    def queue_depth(self) -> int:
        with self._lock:
            return len(self._queue)

    def queued_job_ids(self) -> List[str]:
        with self._lock:
            return list(self._queue)

    # ----------------------------------------------------------------- private

    def _best_fit(self, required_mem_mb: int) -> Optional[LogicalGPU]:
        """Least-waste GPU that still has enough free memory."""
        candidates = [g for g in self.gpus.values() if g.free_mem_mb >= required_mem_mb]
        if not candidates:
            return None
        return min(candidates, key=lambda g: g.free_mem_mb)
