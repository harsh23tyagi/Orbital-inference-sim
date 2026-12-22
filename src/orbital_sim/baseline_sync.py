"""Terrestrial synchronous L7 load-balancer baselines on a real LEO constellation.

Implements two standard cloud load-balancing policies with zero orbital-mechanics awareness:
1. round_robin_blind: Cycles across all 18 orbital GPU endpoints (no visibility awareness).
2. least_loaded_health_checked: Routes only to currently visible satellites with lowest queue
   depth (standard L7 health checks), but has no knowledge of T_LOS or eclipse throttling.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from orbital_sim.orbit import ConstellationEngine
from orbital_sim.schemas import (
    ExperimentSummary,
    GPUProfile,
    RequestOutcome,
    WorkloadRequest,
)

BaselinePolicy = Literal["round_robin_blind", "least_loaded_health_checked"]

# Standard terrestrial HTTP client retry schedule: 5s connect timeout + 3 backoff retries
CONNECT_TIMEOUT_S = 5.0
RETRY_BACKOFFS_S = (1.0, 2.0, 4.0)


def _compute_duration_s(req: WorkloadRequest, gpu: GPUProfile, in_eclipse: bool) -> float:
    """Estimate prefill + decode runtime on a single orbital GPU node."""
    decode_rate = gpu.decode_tok_s * (gpu.eclipse_throttle_factor if in_eclipse else 1.0)
    prefill_s = req.prompt_tokens / gpu.prefill_tok_s
    decode_s = req.output_tokens / decode_rate
    return prefill_s + decode_s


def _slot_available_at(slot_free_times: list[float], now_s: float) -> tuple[int, float]:
    """Return (slot_index, earliest_start_s) for a satellite's concurrent GPU slots."""
    earliest_idx = min(range(len(slot_free_times)), key=lambda i: slot_free_times[i])
    return earliest_idx, max(now_s, slot_free_times[earliest_idx])


def _queue_depth(slot_free_times: list[float], now_s: float) -> float:
    """Proxy for terrestrial least-loaded metric: remaining queued work across GPU slots."""
    return sum(max(0.0, t - now_s) for t in slot_free_times)


def run_terrestrial_baseline(
    engine: ConstellationEngine,
    dataset_name: str,
    requests: list[WorkloadRequest],
    policy: BaselinePolicy,
    gpu: GPUProfile | None = None,
) -> tuple[ExperimentSummary, list[RequestOutcome]]:
    """Replay a real LLM workload through a synchronous terrestrial L7 load balancer."""
    gpu = gpu or GPUProfile()
    sat_ids = engine.sat_ids
    slot_free: dict[str, list[float]] = {sid: [0.0] * gpu.max_concurrent_slots for sid in sat_ids}
    rr_cursor = 0
    outcomes: list[RequestOutcome] = []

    for req in requests:
        t_cur = req.arrival_s
        assigned_sat: str | None = None
        retries = 0

        # Attempt initial dispatch + up to 3 terrestrial HTTP retries with backoff
        for attempt in range(1 + len(RETRY_BACKOFFS_S)):
            t_int = min(engine.duration_s, int(round(t_cur)))
            if policy == "round_robin_blind":
                cand = sat_ids[rr_cursor % len(sat_ids)]
                rr_cursor += 1
                snap = engine.snapshot(cand, t_int)
                if snap.visible:
                    assigned_sat = cand
                    break
            else:
                vis = engine.visible_satellites(t_int)
                if vis:
                    # Standard terrestrial least-loaded L7 LB: lowest queue, ignores T_LOS & eclipse
                    best = min(vis, key=lambda s: (_queue_depth(slot_free[s.sat_id], t_cur), s.sat_id))
                    assigned_sat = best.sat_id
                    break

            # Endpoint unreachable -> TCP connect timeout + exponential backoff retry
            if attempt < len(RETRY_BACKOFFS_S):
                retries += 1
                t_cur += CONNECT_TIMEOUT_S + RETRY_BACKOFFS_S[attempt]

        if assigned_sat is None:
            outcomes.append(
                RequestOutcome(
                    req_id=req.req_id,
                    arrival_s=req.arrival_s,
                    assigned_sat=None,
                    status="blackout_timeout",
                    retries=retries,
                )
            )
            continue

        # Request reached a visible satellite — schedule on its GPU slots
        dispatch_t_int = min(engine.duration_s, int(round(t_cur)))
        snap = engine.snapshot(assigned_sat, dispatch_t_int)
        slot_idx, start_s = _slot_available_at(slot_free[assigned_sat], t_cur)
        queue_wait_s = max(0.0, start_s - t_cur)
        rtt_s = (snap.rtt_ms or 6.0) / 1000.0
        compute_s = _compute_duration_s(req, gpu, snap.in_eclipse)
        finish_s = start_s + compute_s + rtt_s

        # Synchronous streaming contract: satellite must remain visible until finish_s
        los_deadline_s = dispatch_t_int + snap.t_los_s
        if finish_s <= los_deadline_s:
            slot_free[assigned_sat][slot_idx] = start_s + compute_s
            outcomes.append(
                RequestOutcome(
                    req_id=req.req_id,
                    arrival_s=req.arrival_s,
                    assigned_sat=assigned_sat,
                    status="completed",
                    retries=retries,
                    queue_wait_s=round(queue_wait_s, 3),
                    compute_s=round(compute_s, 3),
                    end_to_end_s=round(finish_s - req.arrival_s, 3),
                    wasted_gpu_s=0.0,
                    t_los_at_dispatch_s=snap.t_los_s,
                    in_eclipse_at_dispatch=snap.in_eclipse,
                )
            )
        else:
            # LOS severed the synchronous TCP stream mid-generation!
            # GPU still burned compute from start_s until LOS (or 0 if LOS happened while queued).
            burned_s = max(0.0, min(compute_s, los_deadline_s - start_s))
            if burned_s > 0.0:
                slot_free[assigned_sat][slot_idx] = start_s + burned_s
            outcomes.append(
                RequestOutcome(
                    req_id=req.req_id,
                    arrival_s=req.arrival_s,
                    assigned_sat=assigned_sat,
                    status="mid_gen_los_drop",
                    retries=retries,
                    queue_wait_s=round(queue_wait_s, 3),
                    compute_s=round(compute_s, 3),
                    end_to_end_s=None,
                    wasted_gpu_s=round(burned_s, 3),
                    t_los_at_dispatch_s=snap.t_los_s,
                    in_eclipse_at_dispatch=snap.in_eclipse,
                )
            )

    total = len(outcomes)
    completed = sum(1 for o in outcomes if o.status == "completed")
    blackout_to = sum(1 for o in outcomes if o.status == "blackout_timeout")
    los_drops = sum(1 for o in outcomes if o.status == "mid_gen_los_drop")
    latencies = [o.end_to_end_s for o in outcomes if o.end_to_end_s is not None]

    summary = ExperimentSummary(
        dataset=dataset_name,
        policy=policy,
        total_requests=total,
        completed=completed,
        blackout_timeouts=blackout_to,
        mid_gen_los_drops=los_drops,
        completion_rate_pct=round(100.0 * completed / total, 2) if total else 0.0,
        blackout_failure_pct=round(100.0 * blackout_to / total, 2) if total else 0.0,
        mid_gen_los_drop_pct=round(100.0 * los_drops / total, 2) if total else 0.0,
        median_latency_s=round(float(np.median(latencies)), 2) if latencies else None,
        p95_latency_s=round(float(np.percentile(latencies, 95)), 2) if latencies else None,
        total_wasted_gpu_s=round(sum(o.wasted_gpu_s for o in outcomes), 2),
        total_retries=sum(o.retries for o in outcomes),
    )
    return summary, outcomes
