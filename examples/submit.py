"""
Burst submitter — fires 20 jobs with varied memory and runtime requirements,
then polls until all complete and prints a summary.

Usage:
    python examples/submit.py [--url http://localhost:8000] [--jobs 20]
"""
from __future__ import annotations

import argparse
import random
import time
from datetime import datetime
from typing import Any, Dict, List

import httpx

PROFILES = [
    {"label": "small-matmul",  "required_mem_mb": 128, "expected_runtime_s": 3.0},
    {"label": "medium-matmul", "required_mem_mb": 256, "expected_runtime_s": 5.0},
    {"label": "large-matmul",  "required_mem_mb": 512, "expected_runtime_s": 8.0},
    {"label": "xl-matmul",     "required_mem_mb": 768, "expected_runtime_s": 10.0},
]


def submit_burst(base_url: str, n_jobs: int) -> List[str]:
    job_ids: List[str] = []
    with httpx.Client(base_url=base_url, timeout=10) as client:
        for i in range(n_jobs):
            profile = random.choice(PROFILES)
            # add slight jitter so runtimes don't all align perfectly
            payload = {
                **profile,
                "label": f"{profile['label']}-{i:02d}",
                "expected_runtime_s": profile["expected_runtime_s"] + random.uniform(-0.5, 1.5),
            }
            resp = client.post("/jobs", json=payload)
            resp.raise_for_status()
            job_id = resp.json()["job_id"]
            job_ids.append(job_id)
            print(f"  submitted {job_id}  mem={payload['required_mem_mb']}MB  "
                  f"runtime≈{payload['expected_runtime_s']:.1f}s  label={payload['label']}")
            time.sleep(0.05)  # small stagger so the Gantt looks natural
    return job_ids


def poll_until_done(base_url: str, job_ids: List[str], poll_interval: float = 1.0) -> List[Dict[str, Any]]:
    terminal = {"completed", "failed", "cancelled"}
    print(f"\nWaiting for {len(job_ids)} jobs to finish…")
    with httpx.Client(base_url=base_url, timeout=10) as client:
        while True:
            resp = client.get("/jobs")
            resp.raise_for_status()
            all_jobs = {j["job_id"]: j for j in resp.json()}
            relevant = [all_jobs[jid] for jid in job_ids if jid in all_jobs]
            done  = sum(1 for j in relevant if j["status"] in terminal)
            run   = sum(1 for j in relevant if j["status"] == "running")
            queue = sum(1 for j in relevant if j["status"] == "queued")
            print(f"\r  queued={queue}  running={run}  done={done}/{len(job_ids)}", end="", flush=True)
            if done == len(job_ids):
                print()
                return relevant
            time.sleep(poll_interval)


def print_summary(jobs: List[Dict[str, Any]]) -> None:
    print("\n── Summary " + "─" * 50)
    durations = []
    for j in jobs:
        if j["started_at"] and j["completed_at"]:
            s = datetime.fromisoformat(j["started_at"].replace("Z", "+00:00"))
            e = datetime.fromisoformat(j["completed_at"].replace("Z", "+00:00"))
            dur = (e - s).total_seconds()
            durations.append(dur)

    completed = sum(1 for j in jobs if j["status"] == "completed")
    failed    = sum(1 for j in jobs if j["status"] == "failed")
    print(f"  total:     {len(jobs)}")
    print(f"  completed: {completed}")
    print(f"  failed:    {failed}")
    if durations:
        print(f"  avg wall:  {sum(durations)/len(durations):.2f}s")
        print(f"  max wall:  {max(durations):.2f}s")
        print(f"  min wall:  {min(durations):.2f}s")
    print("─" * 62)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",  default="http://localhost:8000", help="Broker base URL")
    parser.add_argument("--jobs", default=20, type=int, help="Number of jobs to submit")
    args = parser.parse_args()

    print(f"Submitting {args.jobs} jobs to {args.url}\n")
    job_ids = submit_burst(args.url, args.jobs)
    jobs = poll_until_done(args.url, job_ids)
    print_summary(jobs)


if __name__ == "__main__":
    main()
