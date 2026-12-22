"""Pydantic v2 wire & simulation schemas for Orbital Inference Simulator (v0.1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class WorkloadRequest(BaseModel):
    """Single LLM inference request loaded from a real production trace."""

    req_id: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    model_tier: str = "70B-class"


class GPUProfile(BaseModel):
    """Orbital GPU node throughput and power-throttling profile (Starcloud-1 class)."""

    prefill_tok_s: float = 1500.0
    decode_tok_s: float = 25.0
    eclipse_throttle_factor: float = 0.5
    max_concurrent_slots: int = 2


OutcomeStatus = Literal["completed", "blackout_timeout", "mid_gen_los_drop"]


class RequestOutcome(BaseModel):
    """Execution trace of a single request for reproducible analysis & visualization."""

    req_id: str
    arrival_s: float
    assigned_sat: str | None = None
    status: OutcomeStatus
    retries: int = 0
    queue_wait_s: float = 0.0
    compute_s: float = 0.0
    end_to_end_s: float | None = None
    wasted_gpu_s: float = 0.0
    t_los_at_dispatch_s: int | None = None
    in_eclipse_at_dispatch: bool = False


class ExperimentSummary(BaseModel):
    """Aggregate metrics for a (dataset, policy) run."""

    dataset: str
    policy: str
    total_requests: int
    completed: int
    blackout_timeouts: int
    mid_gen_los_drops: int
    completion_rate_pct: float
    blackout_failure_pct: float
    mid_gen_los_drop_pct: float
    median_latency_s: float | None = None
    p95_latency_s: float | None = None
    total_wasted_gpu_s: float = Field(ge=0.0)
    total_retries: int = Field(ge=0)
