"""Ground-Orbit-Mesh (GoM) orbital execution planner (SatRouter) & LOS revival engine."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np

from orbital_sim.baseline_sync import CONNECT_TIMEOUT_S, RETRY_BACKOFFS_S
from orbital_sim.cluster import CellClusterHeuristics
from orbital_sim.dtn_outbox import ResponseStore, SQLiteResponseStore
from orbital_sim.ephemeris_feed import OrbitalDataIngestionFactory
from orbital_sim.gom_schemas import (
    CellCluster,
    ClusterNeighbor,
    HexClusterPlan,
    classify_priority,
)
from orbital_sim.gossip import GossipBus
from orbital_sim.ground_lb import GroundMegaLB, RegionalGoMLB
from orbital_sim.orbit import GroundNetwork
from orbital_sim.resp_registry import InMemoryRespRegistryBus, ResponseRegistry
from orbital_sim.schemas import (
    ExperimentSummary,
    GPUProfile,
    RequestOutcome,
    WorkloadRequest,
)

GoMMode = Literal["gom_lb_only", "gom_full"]


class SatRouter:
    """Decides single-node vs. 2-3 stage Hex-Cell Laser ISL pipeline execution."""

    def __init__(
        self,
        min_prompt_tokens: int = 800,
        min_est_output_tokens: int = 350,
        min_queue_wait_s: float = 10.0,
        max_extra_partners: int = 2,
        two_stage_speedup: float = 1.6,
        three_stage_speedup: float = 2.1,
    ) -> None:
        self.min_prompt_tokens = min_prompt_tokens
        self.min_est_output_tokens = min_est_output_tokens
        self.min_queue_wait_s = min_queue_wait_s
        self.max_extra_partners = max_extra_partners
        self.two_stage_speedup = two_stage_speedup
        self.three_stage_speedup = three_stage_speedup

    def _should_pipeline(
        self,
        req: WorkloadRequest,
        est_output_tokens: int,
        entry_queue_wait_s: float = 0.0,
    ) -> bool:
        """Zero-peeking gate: pipeline only when dispatch-time signals indicate a heavy/queued job."""
        # Never peek at req.output_tokens (unknown at dispatch). Trigger Hex-Cell pipelining if:
        # 1. Long input context (prefill-heavy prompt >= 800 tokens), OR
        # 2. Rolling P75 predicts a long decode (>= 350 output tokens), OR
        # 3. Entry satellite is under burst queue pressure (>= 10s wait) and needs speed to beat LOS.
        return (
            req.prompt_tokens >= self.min_prompt_tokens
            or est_output_tokens >= self.min_est_output_tokens
            or entry_queue_wait_s >= self.min_queue_wait_s
        )

    def _select_pipeline_partners(
        self,
        cluster: CellCluster,
        queue_view: dict[str, float] | None = None,
    ) -> list[ClusterNeighbor]:
        """Pick up to max_extra_partners sunlit, lowest-queue Laser ISL neighbors."""
        ranked = CellClusterHeuristics.rank_neighbors_for_request(cluster, queue_view)
        # Keep only sunlit partners so a 0.5x battery-throttled node never bottlenecks the pipeline
        sunlit = [nbr for nbr in ranked if not nbr.in_eclipse]
        return sunlit[: self.max_extra_partners]

    def plan_execution(
        self,
        req: WorkloadRequest,
        entry_sat_id: str,
        cluster: CellCluster,
        est_output_tokens: int,
        queue_view: dict[str, float] | None = None,
        entry_queue_wait_s: float = 0.0,
        enable_pipeline: bool = True,
    ) -> HexClusterPlan:
        """Return a 1-, 2-, or 3-stage HexClusterPlan for executing req in orbit."""
        if not enable_pipeline or not self._should_pipeline(req, est_output_tokens, entry_queue_wait_s):
            return HexClusterPlan(
                entry_sat_id=entry_sat_id,
                neighbor_sat_ids=[],
                pipeline_stages=1,
                speedup_factor=1.0,
                isl_overhead_ms=0.0,
            )

        partners = self._select_pipeline_partners(cluster, queue_view)
        if not partners:
            return HexClusterPlan(
                entry_sat_id=entry_sat_id,
                neighbor_sat_ids=[],
                pipeline_stages=1,
                speedup_factor=1.0,
                isl_overhead_ms=0.0,
            )

        stages = 1 + len(partners)
        speedup = self.two_stage_speedup if stages == 2 else self.three_stage_speedup
        isl_overhead_ms = round(2.0 * sum(p.one_way_ms for p in partners), 2)
        return HexClusterPlan(
            entry_sat_id=entry_sat_id,
            neighbor_sat_ids=[p.sat_id for p in partners],
            pipeline_stages=stages,
            speedup_factor=speedup,
            isl_overhead_ms=isl_overhead_ms,
        )


def _raw_compute_s(req: WorkloadRequest, gpu: GPUProfile, in_eclipse: bool) -> float:
    """Single-satellite prefill + decode runtime accounting for eclipse battery throttle."""
    decode_rate = gpu.decode_tok_s * (gpu.eclipse_throttle_factor if in_eclipse else 1.0)
    return (req.prompt_tokens / gpu.prefill_tok_s) + (req.output_tokens / decode_rate)


def _find_next_global_aos(ground_network: GroundNetwork, start_t_s: int) -> int | None:
    """Scan forward to the earliest second when ANY of the 4 ground stations sees a satellite."""
    for t_s in range(max(0, start_t_s), ground_network.duration_s + 1):
        if ground_network.visible_links(t_s):
            return t_s
    return None


def _try_isl_relay(
    ground_network: GroundNetwork,
    entry_sat_id: str,
    finish_t_int: int,
) -> tuple[str, str | None, float] | None:
    """Fast Revival (Tier 1): check if entry_sat or any Laser ISL neighbor sees ANY station now.

    Returns (delivery_station, relay_sat_id_or_None, extra_latency_s) if reachable, else None.
    """
    vis_links = ground_network.visible_links(finish_t_int)
    if not vis_links:
        return None

    # Map sat_id -> best (lowest total_rtt_ms) active GroundLink at finish_t_int
    best_link_by_sat = {}
    for lk in vis_links:
        sid = lk.snapshot.sat_id
        if sid not in best_link_by_sat or lk.total_rtt_ms < best_link_by_sat[sid].total_rtt_ms:
            best_link_by_sat[sid] = lk

    # Case A: entry_sat itself is now visible to a DIFFERENT ground station (0 ISL hops!)
    if entry_sat_id in best_link_by_sat:
        lk = best_link_by_sat[entry_sat_id]
        return lk.station_name, None, lk.total_rtt_ms / 1000.0

    # Case B: relay over 1 Laser ISL hop to a neighbor that currently sees a ground station
    best_relay: tuple[str, str, float] | None = None
    for nbr in ground_network.neighbors(entry_sat_id, finish_t_int):
        if nbr.neighbor_id in best_link_by_sat:
            lk = best_link_by_sat[nbr.neighbor_id]
            extra_s = (nbr.one_way_ms + lk.total_rtt_ms) / 1000.0
            if best_relay is None or extra_s < best_relay[2]:
                best_relay = (lk.station_name, nbr.neighbor_id, extra_s)
    return best_relay


def run_gom_simulation(
    ground_network: GroundNetwork,
    tle_path: Path,
    dataset_name: str,
    requests: list[WorkloadRequest],
    mode: GoMMode = "gom_full",
    gpu: GPUProfile | None = None,
    response_store: ResponseStore | None = None,
    resp_registry: ResponseRegistry | None = None,
) -> tuple[ExperimentSummary, list[RequestOutcome], dict]:
    """Replay a real LLM workload through Ground-Orbit-Mesh (gom_lb_only or gom_full)."""
    gpu = gpu or GPUProfile()
    owns_store = response_store is None
    store = response_store or SQLiteResponseStore(":memory:")
    registry = resp_registry or InMemoryRespRegistryBus()

    # 1. Initialize active-active US & EU Regional GoM LBs sharing one 1s GossipBus
    pipeline = OrbitalDataIngestionFactory.create(mode="offline", tle_path=tle_path)
    gossip_bus = GossipBus(sync_interval_s=1.0, ttl_s=5.0)
    us_lb = RegionalGoMLB(
        region="US",
        ephemeris_pipeline=pipeline,
        ground_network=ground_network,
        gossip_bus=gossip_bus,
        lb_core=GroundMegaLB(gpu=gpu),
    )
    eu_lb = RegionalGoMLB(
        region="EU",
        ephemeris_pipeline=pipeline,
        ground_network=ground_network,
        gossip_bus=gossip_bus,
        lb_core=GroundMegaLB(gpu=gpu),
    )
    lbs = (us_lb, eu_lb)
    sat_router = SatRouter()

    # Physical GPU slot clocks on each satellite (ground truth for real queue contention)
    phys_slots: dict[str, list[float]] = {
        sid: [0.0] * gpu.max_concurrent_slots for sid in ground_network.sat_ids
    }

    outcomes: list[RequestOutcome] = []
    pipeline_accelerated = 0
    ingress_buffered = 0

    try:
        for idx, req in enumerate(requests):
            # Alternate incoming traffic between US and EU Anycast edge regions
            lb = lbs[idx % 2]
            t_cur = req.arrival_s
            decision = None
            retries = 0

            # 2. Ingress Dispatch (LBRouter)
            if mode == "gom_lb_only":
                # Sync HTTP baseline retry contract (no async global ingress buffer)
                for attempt in range(1 + len(RETRY_BACKOFFS_S)):
                    decision = lb.route_request(req, now_s=t_cur)
                    if decision is not None:
                        break
                    if attempt < len(RETRY_BACKOFFS_S):
                        retries += 1
                        t_cur += CONNECT_TIMEOUT_S + RETRY_BACKOFFS_S[attempt]
            else:
                # Full GoM: if global 5.2% ocean blackout hits, buffer until next global AOS
                decision = lb.route_request(req, now_s=t_cur)
                if decision is None:
                    next_t = _find_next_global_aos(ground_network, int(math.ceil(t_cur)))
                    if next_t is not None:
                        ingress_buffered += 1
                        t_cur = float(next_t)
                        decision = lb.route_request(req, now_s=t_cur)

            if decision is None:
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

            # 3. Register client webhook in RespRegistryBus & plan Hex-Cell execution via SatRouter
            registry.register(
                req.req_id,
                client_webhook="https://client.local/webhooks/gom",
                ingress_station=decision.station_name,
            )

            dispatch_t_int = min(ground_network.duration_s, int(round(t_cur)))
            slots = phys_slots[decision.sat_id]
            slot_idx = min(range(len(slots)), key=lambda i: slots[i])
            start_s = max(t_cur, slots[slot_idx])
            queue_wait_s = max(0.0, start_s - t_cur)

            cluster = lb.cluster_heuristics.get_cluster(decision.sat_id, dispatch_t_int)
            est_out = lb.lb_core.estimator.estimate_output_tokens()
            plan = sat_router.plan_execution(
                req=req,
                entry_sat_id=decision.sat_id,
                cluster=cluster,
                est_output_tokens=est_out,
                queue_view=lb._merged_queue_view,
                entry_queue_wait_s=queue_wait_s,
                enable_pipeline=(mode == "gom_full"),
            )
            if plan.pipeline_stages > 1:
                pipeline_accelerated += 1

            # 4. Execute LLM workload in orbit on physical GPU slot
            raw_comp_s = _raw_compute_s(req, gpu, decision.in_eclipse)
            compute_s = (raw_comp_s / plan.speedup_factor) + (plan.isl_overhead_ms / 1000.0)
            rtt_s = decision.total_rtt_ms / 1000.0
            finish_s = start_s + compute_s + rtt_s
            los_deadline_s = dispatch_t_int + decision.t_los_s

            # 5. Delivery / 2-Tier LOS Revival
            if finish_s <= los_deadline_s:
                # Tier 0 (Direct): finished before ingress LOS
                slots[slot_idx] = start_s + compute_s
                registry.deliver(
                    req_id=req.req_id,
                    response_payload=f'{{"output_tokens":{req.output_tokens}}}',
                    delivery_mode="direct",
                    delivery_station=decision.station_name,
                    delivered_t_s=finish_s,
                )
                lb.record_completion(req.output_tokens)
                outcomes.append(
                    RequestOutcome(
                        req_id=req.req_id,
                        arrival_s=req.arrival_s,
                        assigned_sat=decision.sat_id,
                        status="completed",
                        retries=retries,
                        queue_wait_s=round(queue_wait_s, 3),
                        compute_s=round(compute_s, 3),
                        end_to_end_s=round(finish_s - req.arrival_s, 3),
                        wasted_gpu_s=0.0,
                        t_los_at_dispatch_s=decision.t_los_s,
                        in_eclipse_at_dispatch=decision.in_eclipse,
                    )
                )
                continue

            if mode == "gom_lb_only":
                # Sync HTTP contract without revival -> stream severed at ingress LOS
                burned_s = max(0.0, min(compute_s, los_deadline_s - start_s))
                if burned_s > 0.0:
                    slots[slot_idx] = start_s + burned_s
                outcomes.append(
                    RequestOutcome(
                        req_id=req.req_id,
                        arrival_s=req.arrival_s,
                        assigned_sat=decision.sat_id,
                        status="mid_gen_los_drop",
                        retries=retries,
                        queue_wait_s=round(queue_wait_s, 3),
                        compute_s=round(compute_s, 3),
                        end_to_end_s=None,
                        wasted_gpu_s=round(burned_s, 3),
                        t_los_at_dispatch_s=decision.t_los_s,
                        in_eclipse_at_dispatch=decision.in_eclipse,
                    )
                )
                continue

            # Full GoM: satellite finishes generation in orbit (zero wasted GPU compute!)
            slots[slot_idx] = start_s + compute_s
            finish_t_int = min(ground_network.duration_s, int(math.ceil(finish_s)))

            # Tier 1 Revival (Fast Path): Laser ISL relay (or new ground station already in view)
            relay = _try_isl_relay(ground_network, decision.sat_id, finish_t_int)
            if relay is not None:
                delivery_station, relay_sat_id, extra_s = relay
                delivered_t_s = finish_s + extra_s
                registry.deliver(
                    req_id=req.req_id,
                    response_payload=f'{{"output_tokens":{req.output_tokens}}}',
                    delivery_mode="isl_relay",
                    delivery_station=delivery_station,
                    delivered_t_s=delivered_t_s,
                    revival_wait_s=extra_s,
                    relay_sat_id=relay_sat_id,
                )
                lb.record_completion(req.output_tokens)
                outcomes.append(
                    RequestOutcome(
                        req_id=req.req_id,
                        arrival_s=req.arrival_s,
                        assigned_sat=decision.sat_id,
                        status="completed",
                        retries=retries,
                        queue_wait_s=round(queue_wait_s, 3),
                        compute_s=round(compute_s, 3),
                        end_to_end_s=round(delivered_t_s - req.arrival_s, 3),
                        wasted_gpu_s=0.0,
                        t_los_at_dispatch_s=decision.t_los_s,
                        in_eclipse_at_dispatch=decision.in_eclipse,
                    )
                )
                continue

            # Tier 2 Revival (Fallback): persist in SQLite ResponseStore & flush at next global AOS
            payload_bytes = max(256, req.output_tokens * 4 + 200)
            priority = classify_priority(req.output_tokens)
            store.enqueue(
                sat_id=decision.sat_id,
                req_id=req.req_id,
                priority=priority,
                payload_bytes=payload_bytes,
                created_t_s=finish_s,
                ttl_s=5700.0,  # 1 full ~95-min LEO orbit
                payload_json=f'{{"output_tokens":{req.output_tokens}}}',
            )
            aos = ground_network.next_aos(decision.sat_id, after_t_s=finish_t_int)
            if aos is not None:
                flushed = store.flush(
                    sat_id=decision.sat_id,
                    now_t_s=float(aos.aos_t_s),
                    station_name=aos.station_name,
                )
                flushed_req_ids = {b.req_id for b in flushed}
                if req.req_id in flushed_req_ids:
                    delivered_t_s = float(aos.aos_t_s) + (aos.fiber_rtt_ms / 1000.0)
                    registry.deliver(
                        req_id=req.req_id,
                        response_payload=f'{{"output_tokens":{req.output_tokens}}}',
                        delivery_mode="dtn_revival",
                        delivery_station=aos.station_name,
                        delivered_t_s=delivered_t_s,
                        revival_wait_s=max(0.0, delivered_t_s - finish_s),
                    )
                    lb.record_completion(req.output_tokens)
                    outcomes.append(
                        RequestOutcome(
                            req_id=req.req_id,
                            arrival_s=req.arrival_s,
                            assigned_sat=decision.sat_id,
                            status="completed",
                            retries=retries,
                            queue_wait_s=round(queue_wait_s, 3),
                            compute_s=round(compute_s, 3),
                            end_to_end_s=round(delivered_t_s - req.arrival_s, 3),
                            wasted_gpu_s=0.0,
                            t_los_at_dispatch_s=decision.t_los_s,
                            in_eclipse_at_dispatch=decision.in_eclipse,
                        )
                    )
                    continue

            # If no AOS occurs before the simulation horizon ends, record honestly as unrevived
            outcomes.append(
                RequestOutcome(
                    req_id=req.req_id,
                    arrival_s=req.arrival_s,
                    assigned_sat=decision.sat_id,
                    status="mid_gen_los_drop",
                    retries=retries,
                    queue_wait_s=round(queue_wait_s, 3),
                    compute_s=round(compute_s, 3),
                    end_to_end_s=None,
                    wasted_gpu_s=round(compute_s, 3),
                    t_los_at_dispatch_s=decision.t_los_s,
                    in_eclipse_at_dispatch=decision.in_eclipse,
                )
            )

        total = len(outcomes)
        completed = sum(1 for o in outcomes if o.status == "completed")
        blackout_to = sum(1 for o in outcomes if o.status == "blackout_timeout")
        los_drops = sum(1 for o in outcomes if o.status == "mid_gen_los_drop")
        latencies = [o.end_to_end_s for o in outcomes if o.end_to_end_s is not None]

        summary = ExperimentSummary(
            dataset=dataset_name,
            policy=mode,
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
        diagnostics = {
            "delivery_counts": registry.delivery_counts(),
            "pipeline_accelerated": pipeline_accelerated,
            "ingress_buffered": ingress_buffered,
            "dtn_store_stats": store.stats(),
        }
        return summary, outcomes, diagnostics
    finally:
        if owns_store:
            store.close()
