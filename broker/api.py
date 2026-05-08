from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .models import JobRecord, JobStatus, JobSubmitRequest, LogicalGPUView
from .scheduler import GPUBroker
from .telemetry import get_nvml_metrics
from . import worker as worker_mod

N_GPUS = int(os.getenv("GPU_BROKER_N_GPUS", "4"))
MEM_PER_GPU_MB = int(os.getenv("GPU_BROKER_MEM_MB", "1536"))
SCHEDULE_INTERVAL = 0.5  # seconds between scheduling attempts

broker = GPUBroker(n_gpus=N_GPUS, mem_per_gpu_mb=MEM_PER_GPU_MB)

_DASHBOARD = Path(__file__).parent.parent / "dashboard" / "index.html"


# ------------------------------------------------------------------ lifecycle

async def _scheduler_loop() -> None:
    """Continuously pull schedulable jobs and dispatch them to the thread pool."""
    while True:
        result = broker.try_schedule()
        if result is not None:
            job, gpu = result
            asyncio.create_task(_run_job_async(job, gpu))
        await asyncio.sleep(SCHEDULE_INTERVAL)


async def _run_job_async(job: JobRecord, gpu) -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(
        None,
        worker_mod.run_job,
        job,
        gpu,
        broker.complete_job,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_scheduler_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


# ------------------------------------------------------------------ app

app = FastAPI(
    title="mini-gpu-broker",
    description="Multi-tenant GPU scheduling demo on a single RTX 4060",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ routes

@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(_DASHBOARD)


@app.post("/jobs", response_model=JobRecord, status_code=202)
async def submit_job(req: JobSubmitRequest) -> JobRecord:
    """Submit a new job to the queue."""
    job = JobRecord(
        required_mem_mb=req.required_mem_mb,
        expected_runtime_s=req.expected_runtime_s,
        label=req.label,
    )
    broker.submit(job)
    return job


@app.get("/jobs", response_model=List[JobRecord])
async def list_jobs() -> List[JobRecord]:
    """List all jobs (queued, running, and historical)."""
    return list(broker.jobs.values())


@app.get("/jobs/{job_id}", response_model=JobRecord)
async def get_job(job_id: str) -> JobRecord:
    job = broker.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.delete("/jobs/{job_id}")
async def cancel_job(job_id: str) -> Dict[str, str]:
    """Cancel a queued job. Running jobs cannot be preempted."""
    ok = broker.cancel_job(job_id)
    if not ok:
        raise HTTPException(
            status_code=409,
            detail="Job is not in queued state — only queued jobs can be cancelled",
        )
    return {"status": "cancelled", "job_id": job_id}


@app.get("/gpus", response_model=List[LogicalGPUView])
async def list_gpus() -> List[LogicalGPUView]:
    """List all logical GPU slices with current memory and job assignments."""
    return [g.to_view() for g in broker.gpus.values()]


@app.get("/metrics")
async def get_metrics() -> Dict[str, Any]:
    """Aggregated broker stats + live NVML readings from the physical GPU."""
    jobs = list(broker.jobs.values())
    completed = [j for j in jobs if j.status == JobStatus.COMPLETED]
    durations = [
        (j.completed_at - j.started_at).total_seconds()
        for j in completed
        if j.started_at and j.completed_at
    ]
    return {
        "broker": {
            "total_submitted": len(jobs),
            "queued": broker.queue_depth(),
            "running": sum(1 for j in jobs if j.status == JobStatus.RUNNING),
            "completed": len(completed),
            "failed": sum(1 for j in jobs if j.status == JobStatus.FAILED),
            "cancelled": sum(1 for j in jobs if j.status == JobStatus.CANCELLED),
            "avg_runtime_s": round(sum(durations) / len(durations), 2) if durations else 0.0,
            "throughput_jobs_per_min": round(len(completed) / max(1, sum(durations) / 60), 1) if durations else 0.0,
        },
        "physical_gpu": get_nvml_metrics(),
        "logical_gpus": [g.to_view().model_dump() for g in broker.gpus.values()],
        "timestamp": datetime.utcnow().isoformat(),
    }
