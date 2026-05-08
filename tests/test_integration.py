"""
Integration tests for the FastAPI broker API.
Workers are patched to return immediately so tests run without a GPU.
"""
from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from broker.api import app, broker


@pytest.fixture(autouse=True)
def reset_broker():
    """Clear broker state between tests."""
    broker.jobs.clear()
    broker._queue.clear()
    for gpu in broker.gpus.values():
        gpu.free_mem_mb = gpu.total_mem_mb
        gpu.running_jobs.clear()
        gpu.stream = None
    yield


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


# ── job submission ──────────────────────────────────────────────────────────

def test_submit_job_returns_202(client: TestClient) -> None:
    resp = client.post("/jobs", json={"required_mem_mb": 128, "expected_runtime_s": 1.0})
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "queued"
    assert "job_id" in body


def test_submit_invalid_mem_rejected(client: TestClient) -> None:
    # 32 MB is below the minimum of 64
    resp = client.post("/jobs", json={"required_mem_mb": 32, "expected_runtime_s": 1.0})
    assert resp.status_code == 422


def test_submit_excessive_runtime_rejected(client: TestClient) -> None:
    resp = client.post("/jobs", json={"required_mem_mb": 128, "expected_runtime_s": 999.0})
    assert resp.status_code == 422


# ── job retrieval ───────────────────────────────────────────────────────────

def test_get_job(client: TestClient) -> None:
    resp = client.post("/jobs", json={"required_mem_mb": 128, "expected_runtime_s": 1.0})
    job_id = resp.json()["job_id"]

    resp2 = client.get(f"/jobs/{job_id}")
    assert resp2.status_code == 200
    assert resp2.json()["job_id"] == job_id


def test_get_unknown_job_404(client: TestClient) -> None:
    assert client.get("/jobs/nonexistent").status_code == 404


def test_list_jobs(client: TestClient) -> None:
    client.post("/jobs", json={"required_mem_mb": 128, "expected_runtime_s": 1.0})
    client.post("/jobs", json={"required_mem_mb": 256, "expected_runtime_s": 2.0})
    resp = client.get("/jobs")
    assert resp.status_code == 200
    assert len(resp.json()) == 2


# ── gpu listing ─────────────────────────────────────────────────────────────

def test_list_gpus(client: TestClient) -> None:
    resp = client.get("/gpus")
    assert resp.status_code == 200
    gpus = resp.json()
    assert len(gpus) == len(broker.gpus)
    for g in gpus:
        assert "gpu_id" in g
        assert "free_mem_mb" in g
        assert g["free_mem_mb"] == g["total_mem_mb"]  # all idle after reset


# ── cancellation ────────────────────────────────────────────────────────────

def test_cancel_queued_job(client: TestClient) -> None:
    resp = client.post("/jobs", json={"required_mem_mb": 128, "expected_runtime_s": 1.0})
    job_id = resp.json()["job_id"]

    cancel = client.delete(f"/jobs/{job_id}")
    assert cancel.status_code == 200
    assert cancel.json()["status"] == "cancelled"

    # status should reflect cancellation
    status = client.get(f"/jobs/{job_id}").json()["status"]
    assert status == "cancelled"


# ── metrics ─────────────────────────────────────────────────────────────────

def test_metrics_shape(client: TestClient) -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert "broker" in body
    assert "physical_gpu" in body
    assert "logical_gpus" in body
    assert "timestamp" in body
