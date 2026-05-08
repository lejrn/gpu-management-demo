from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobSubmitRequest(BaseModel):
    required_mem_mb: int = Field(..., ge=64, le=1536, description="GPU memory needed (MB)")
    expected_runtime_s: float = Field(..., ge=0.5, le=30.0, description="Expected wall-clock duration (s)")
    label: Optional[str] = Field(None, max_length=64)


class JobRecord(BaseModel):
    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    required_mem_mb: int
    expected_runtime_s: float
    label: Optional[str] = None
    status: JobStatus = JobStatus.QUEUED
    assigned_gpu: Optional[str] = None
    submitted_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    model_config = {"use_enum_values": True}


class LogicalGPUView(BaseModel):
    gpu_id: str
    total_mem_mb: int
    free_mem_mb: int
    used_mem_mb: int
    utilization_pct: float
    running_jobs: List[str]


@dataclass
class LogicalGPU:
    gpu_id: str
    total_mem_mb: int
    stream: object  # torch.cuda.Stream, or None on CPU-only systems
    free_mem_mb: int = 0
    running_jobs: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.free_mem_mb == 0:
            self.free_mem_mb = self.total_mem_mb

    @property
    def used_mem_mb(self) -> int:
        return self.total_mem_mb - self.free_mem_mb

    @property
    def utilization_pct(self) -> float:
        return round(self.used_mem_mb / self.total_mem_mb * 100, 1)

    def to_view(self) -> LogicalGPUView:
        return LogicalGPUView(
            gpu_id=self.gpu_id,
            total_mem_mb=self.total_mem_mb,
            free_mem_mb=self.free_mem_mb,
            used_mem_mb=self.used_mem_mb,
            utilization_pct=self.utilization_pct,
            running_jobs=list(self.running_jobs),
        )
