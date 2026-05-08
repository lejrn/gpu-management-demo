# mini-gpu-broker

A miniature GPU-cloud control plane that schedules multi-tenant jobs onto a pool of **logical GPU slices** carved out of a single physical GPU — with live NVML telemetry and a Gantt dashboard.

Built as a portfolio demo for Nebius-style GPU infrastructure engineering.

---

## What it does

| Component | What it shows |
|---|---|
| **REST API** (`/jobs`, `/gpus`, `/metrics`) | Control-plane design, clear separation of concerns |
| **Best-fit bin-packer** | Core scheduling algorithm used by real GPU clouds |
| **Logical GPU slices** | Multi-tenant sharing via CUDA streams + soft memory caps |
| **NVML telemetry** | Real SM util, VRAM, temperature, power from the physical GPU |
| **Live Gantt dashboard** | Job timeline across logical GPUs, auto-refreshed every second |

The 4 logical GPUs are simulated on a single physical card (e.g. RTX 4060 8 GB). Each slice gets a dedicated `torch.cuda.Stream` and a soft memory budget enforced in the scheduler. This mirrors how MIG / MPS partitioning works conceptually, without requiring MIG-capable hardware.

```
┌─────────────────────────── RTX 4060 8 GB ──────────────────────────────┐
│  lg-0 (1536 MB)  │  lg-1 (1536 MB)  │  lg-2 (1536 MB)  │  lg-3 (1536 MB) │
│  stream-0        │  stream-1        │  stream-2        │  stream-3       │
└────────────────────────────────────────────────────────────────────────┘
              ↑ scheduled by GPUBroker using best-fit bin-packing
```

---

## Quick start

```bash
pip install -r requirements.txt

# Start the broker
uvicorn broker.api:app --reload

# Open the dashboard
open http://localhost:8000          # or xdg-open on Linux

# In another terminal — submit a burst of 20 jobs
python examples/submit.py

# Run tests (no GPU required)
pytest
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `GPU_BROKER_N_GPUS` | `4` | Number of logical GPU slices |
| `GPU_BROKER_MEM_MB` | `1536` | VRAM budget per slice (MB) |

---

## Architecture

```
broker/
  models.py      — Pydantic job/GPU models + internal LogicalGPU dataclass
  scheduler.py   — GPUBroker: thread-safe FIFO queue + best-fit bin-packer
  worker.py      — Executes jobs: allocates VRAM, runs matmul burst, sleeps
  telemetry.py   — Thin pynvml wrapper; returns zeros if NVML unavailable
  api.py         — FastAPI app; asyncio scheduler loop dispatches to threadpool

dashboard/
  index.html     — Vanilla JS: polls /metrics + /jobs, renders Gantt + table

examples/
  submit.py      — Bursts N jobs, polls until all complete, prints summary
```

### Scheduling policy: best-fit bin-packing

Given a job requiring `R` MB, the scheduler picks the logical GPU with the **least free memory that still satisfies R** — minimising waste and maximising the chance that a future large job will find a contiguous slot.

```python
candidates = [g for g in gpus if g.free_mem_mb >= required_mb]
return min(candidates, key=lambda g: g.free_mem_mb)
```

Extension points noted in code but not implemented (keeping scope tight):
- **Gang scheduling**: hold jobs until N GPUs have simultaneous capacity (multi-slice jobs).
- **Preemption**: checkpoint and evict a low-priority running job to free memory.
- **Priority queues**: weight by job memory × expected runtime.

---

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/jobs` | Submit a job |
| `GET` | `/jobs` | List all jobs |
| `GET` | `/jobs/{id}` | Get job status |
| `DELETE` | `/jobs/{id}` | Cancel a queued job |
| `GET` | `/gpus` | List logical GPU slices |
| `GET` | `/metrics` | Broker stats + NVML readings |
| `GET` | `/` | Live dashboard |

### Submit a job

```bash
curl -X POST http://localhost:8000/jobs \
  -H 'Content-Type: application/json' \
  -d '{"required_mem_mb": 512, "expected_runtime_s": 5.0, "label": "my-job"}'
```

```json
{
  "job_id": "a3f9c1b2",
  "required_mem_mb": 512,
  "expected_runtime_s": 5.0,
  "label": "my-job",
  "status": "queued",
  "assigned_gpu": null,
  "submitted_at": "2025-01-01T12:00:00"
}
```

---

## Tests

```bash
pytest -v
```

The test suite runs without a GPU — workers fall back to `time.sleep()` when CUDA is unavailable. The scheduler unit tests cover: best-fit packing, memory release on completion/failure, FIFO ordering, and cancellation.
