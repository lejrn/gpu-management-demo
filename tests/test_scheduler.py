"""Unit tests for GPUBroker scheduling logic (no GPU required)."""
from __future__ import annotations

import pytest

from broker.models import JobRecord, JobStatus
from broker.scheduler import GPUBroker


def make_job(mem_mb: int, runtime_s: float = 2.0, label: str = "") -> JobRecord:
    return JobRecord(required_mem_mb=mem_mb, expected_runtime_s=runtime_s, label=label)


@pytest.fixture()
def broker() -> GPUBroker:
    """Two logical GPUs with 512 MB each, no real CUDA streams."""
    b = GPUBroker(n_gpus=2, mem_per_gpu_mb=512)
    for gpu in b.gpus.values():
        gpu.stream = None  # CPU fallback
    return b


# ── submission & basic scheduling ──────────────────────────────────────────

def test_submit_enqueues(broker: GPUBroker) -> None:
    job = make_job(128)
    broker.submit(job)
    assert broker.queue_depth() == 1
    assert job.job_id in broker.jobs


def test_schedule_assigns_gpu(broker: GPUBroker) -> None:
    job = make_job(128)
    broker.submit(job)
    result = broker.try_schedule()
    assert result is not None
    assigned_job, gpu = result
    assert assigned_job.status == JobStatus.RUNNING
    assert assigned_job.assigned_gpu is not None
    assert broker.queue_depth() == 0


def test_schedule_empty_queue_returns_none(broker: GPUBroker) -> None:
    assert broker.try_schedule() is None


# ── best-fit bin-packing ────────────────────────────────────────────────────

def test_best_fit_prefers_tightest_gpu(broker: GPUBroker) -> None:
    """
    lg-0 has 256 MB used (256 free), lg-1 is empty (512 free).
    A 200 MB job should be placed on lg-0 (tightest fit).
    """
    # Artificially occupy half of lg-0
    broker.gpus["lg-0"].free_mem_mb = 256
    broker.gpus["lg-0"].running_jobs = ["dummy"]

    job = make_job(200)
    broker.submit(job)
    _, gpu = broker.try_schedule()
    assert gpu.gpu_id == "lg-0"


def test_job_too_large_stays_queued(broker: GPUBroker) -> None:
    job = make_job(600)  # exceeds 512 MB per GPU
    broker.submit(job)
    assert broker.try_schedule() is None
    assert broker.queue_depth() == 1


def test_multiple_jobs_pack_onto_gpus(broker: GPUBroker) -> None:
    # Two 256 MB jobs should each land on a separate GPU (both fit)
    j1, j2 = make_job(256, label="a"), make_job(256, label="b")
    broker.submit(j1)
    broker.submit(j2)
    r1 = broker.try_schedule()
    r2 = broker.try_schedule()
    assert r1 is not None and r2 is not None
    # They must go to different GPUs
    assert r1[1].gpu_id != r2[1].gpu_id


# ── completion & memory release ─────────────────────────────────────────────

def test_complete_releases_memory(broker: GPUBroker) -> None:
    job = make_job(256)
    broker.submit(job)
    _, gpu = broker.try_schedule()
    assert gpu.free_mem_mb == 512 - 256

    broker.complete_job(job.job_id, success=True)
    assert gpu.free_mem_mb == 512
    assert job.status == JobStatus.COMPLETED
    assert job.completed_at is not None


def test_failed_job_releases_memory(broker: GPUBroker) -> None:
    job = make_job(128)
    broker.submit(job)
    broker.try_schedule()
    broker.complete_job(job.job_id, success=False)
    assert job.status == JobStatus.FAILED
    # memory must be returned even on failure
    gpu = broker.gpus[job.assigned_gpu]
    assert gpu.free_mem_mb == 512


# ── cancellation ────────────────────────────────────────────────────────────

def test_cancel_queued_job(broker: GPUBroker) -> None:
    job = make_job(128)
    broker.submit(job)
    ok = broker.cancel_job(job.job_id)
    assert ok is True
    assert job.status == JobStatus.CANCELLED
    assert broker.queue_depth() == 0


def test_cancel_running_job_fails(broker: GPUBroker) -> None:
    job = make_job(128)
    broker.submit(job)
    broker.try_schedule()  # now running
    ok = broker.cancel_job(job.job_id)
    assert ok is False
    assert job.status == JobStatus.RUNNING


def test_cancel_nonexistent_job_fails(broker: GPUBroker) -> None:
    assert broker.cancel_job("does-not-exist") is False


# ── queue ordering ──────────────────────────────────────────────────────────

def test_fifo_ordering(broker: GPUBroker) -> None:
    """Jobs should be scheduled in submission order when both fit."""
    j1, j2 = make_job(128, label="first"), make_job(128, label="second")
    broker.submit(j1)
    broker.submit(j2)
    r1, _ = broker.try_schedule()
    r2, _ = broker.try_schedule()
    assert r1.label == "first"
    assert r2.label == "second"
