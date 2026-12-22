"""Ephemeris-aware Ground Mega Load Balancer for Ground-Orbit-Mesh (GoM).

Combines:
- 3C.2: RollingLengthEstimator (adaptive P75 output-token predictor, zero peeking)
- 3C.3: GroundMegaLB (pass-window filter + eclipse/queue/T_LOS composite scorer)
"""

from __future__ import annotations

from collections import deque
from datetime import datetime

import numpy as np

from orbital_sim.cluster import CellClusterHeuristics
from orbital_sim.ephemeris_feed import EphemerisIngestionPipeline, TLERecord
from orbital_sim.gom_schemas import RoutingDecision
from orbital_sim.gossip import GossipBus, GossipHeartbeat
from orbital_sim.orbit import GroundLink, GroundNetwork
from orbital_sim.schemas import GPUProfile, WorkloadRequest


class RollingLengthEstimator:
    """Sliding-window percentile estimator for unpredictable LLM output lengths."""

    def __init__(
        self,
        window_size: int = 50,
        percentile: float = 75.0,
        cold_start_tokens: int = 300,
        min_samples: int = 5,
    ) -> None:
        self.window_size = window_size
        self.percentile = percentile
        self.cold_start_tokens = cold_start_tokens
        self.min_samples = min_samples
        self._history: deque[int] = deque(maxlen=window_size)

    def record_completion(self, output_tokens: int) -> None:
        """Record actual generated tokens after a request finishes."""
        if output_tokens > 0:
            self._history.append(int(output_tokens))

    def estimate_output_tokens(self, max_tokens: int | None = None) -> int:
        """Return P75 output-token estimate, optionally capped by client max_tokens."""
        if len(self._history) < self.min_samples:
            est = self.cold_start_tokens
        else:
            est = int(round(float(np.percentile(self._history, self.percentile))))

        if max_tokens is not None and max_tokens > 0:
            return min(est, max_tokens)
        return est


class GroundMegaLB:
    """Ephemeris-aware L7 router selecting the best (Ground Station, Satellite) pair."""

    def __init__(
        self,
        gpu: GPUProfile | None = None,
        estimator: RollingLengthEstimator | None = None,
        safety_margin_s: float = 15.0,
        eclipse_penalty_s: float = 10.0,
        t_los_bonus_weight: float = 0.05,
        cluster_bonus_s: float = 1.5,
    ) -> None:
        self.gpu = gpu or GPUProfile()
        self.estimator = estimator or RollingLengthEstimator()
        self.safety_margin_s = safety_margin_s
        self.eclipse_penalty_s = eclipse_penalty_s
        self.t_los_bonus_weight = t_los_bonus_weight
        self.cluster_bonus_s = cluster_bonus_s

    def record_completion(self, output_tokens: int) -> None:
        """Update rolling output-length estimator after a request finishes."""
        self.estimator.record_completion(output_tokens)

    def select_route(
        self,
        req: WorkloadRequest,
        links: list[GroundLink],
        sat_queue_waits: dict[str, float] | None = None,
        sat_cluster_capacities: dict[str, float] | None = None,
    ) -> RoutingDecision | None:
        """Pick the optimal (station, satellite) link from currently visible links."""
        if not links:
            return None

        waits = sat_queue_waits or {}
        capacities = sat_cluster_capacities or {}
        est_out = self.estimator.estimate_output_tokens()

        safe_candidates: list[RoutingDecision] = []
        risky_candidates: list[RoutingDecision] = []

        for link in links:
            snap = link.snapshot
            q_wait = waits.get(snap.sat_id, 0.0)
            decode_rate = self.gpu.decode_tok_s * (
                self.gpu.eclipse_throttle_factor if snap.in_eclipse else 1.0
            )
            est_compute_s = (req.prompt_tokens / self.gpu.prefill_tok_s) + (est_out / decode_rate)
            rtt_s = link.total_rtt_ms / 1000.0
            est_total_s = q_wait + est_compute_s + rtt_s + self.safety_margin_s
            fits = snap.t_los_s >= est_total_s

            ecl_pen = self.eclipse_penalty_s if snap.in_eclipse else 0.0
            cluster_cap = capacities.get(snap.sat_id, 0.0)
            score = (
                q_wait
                + est_compute_s
                + rtt_s
                + ecl_pen
                - (self.t_los_bonus_weight * min(snap.t_los_s, 600))
                - (self.cluster_bonus_s * cluster_cap)
            )

            decision = RoutingDecision(
                station_name=link.station_name,
                sat_id=snap.sat_id,
                t_los_s=snap.t_los_s,
                total_rtt_ms=link.total_rtt_ms,
                in_eclipse=snap.in_eclipse,
                est_total_s=round(est_total_s, 3),
                fits_pass_window=fits,
                score=round(score, 3),
            )
            if fits:
                safe_candidates.append(decision)
            else:
                risky_candidates.append(decision)

        if safe_candidates:
            return min(safe_candidates, key=lambda d: (d.score, d.sat_id))

        # All visible satellites are setting -> best-effort: maximize remaining T_LOS
        return max(risky_candidates, key=lambda d: (d.t_los_s, -d.score))


class RegionalGoMLB:
    """Active-active regional GoM Edge Load Balancer (e.g., US Region LB / EU Region LB)."""

    def __init__(
        self,
        region: str,
        ephemeris_pipeline: EphemerisIngestionPipeline,
        ground_network: GroundNetwork,
        gossip_bus: GossipBus,
        lb_core: GroundMegaLB | None = None,
        sat_slot_capacities: dict[str, int] | None = None,
        cluster_heuristics: CellClusterHeuristics | None = None,
    ) -> None:
        self.region = region
        self.ephemeris_pipeline = ephemeris_pipeline
        self.ground_network = ground_network
        self.gossip_bus = gossip_bus
        self.lb_core = lb_core or GroundMegaLB()
        self.cluster_heuristics = cluster_heuristics or CellClusterHeuristics(self.ground_network)

        # 1. Hydrate local TLE cache from ingestion pipeline
        self._tle_records: list[TLERecord] = self.ephemeris_pipeline.load_records()
        # 2. Private per-satellite GPU slot finish times (supports heterogeneous fleets)
        default_slots = self.lb_core.gpu.max_concurrent_slots
        overrides = sat_slot_capacities or {}
        self._own_slots: dict[str, list[float]] = {
            sid: [0.0] * max(1, overrides.get(sid, default_slots))
            for sid in self.ground_network.sat_ids
        }
        # 3. Merged global queue view (sat_id -> total_queue_wait_s) from GossipBus
        self._merged_queue_view: dict[str, float] = {}

    def ephemeris_stale(self, now_utc: datetime, max_age_hours: float = 48.0) -> bool:
        """Check whether the locally cached TLE snapshot exceeds LEO drag threshold."""
        return self.ephemeris_pipeline.is_stale(self._tle_records, now_utc, max_age_hours)

    def sync_from_gossip(self, now_s: float) -> dict[str, float]:
        """Refresh merged global queue view (own 0s lag + peer 1s lag, decayed by age)."""
        self._merged_queue_view = self.gossip_bus.get_queue_view(self.region, now_s)
        return self._merged_queue_view

    def reserve_and_publish(
        self,
        sat_id: str,
        est_compute_s: float,
        now_s: float,
    ) -> GossipHeartbeat:
        """Reserve earliest GPU slot on sat_id and publish updated wait to GossipBus."""
        if sat_id not in self._own_slots:
            raise KeyError(f"Unknown satellite ID: {sat_id}")

        slots = self._own_slots[sat_id]
        earliest_idx = min(range(len(slots)), key=lambda i: slots[i])
        slots[earliest_idx] = max(now_s, slots[earliest_idx]) + max(0.0, est_compute_s)

        own_wait_s = max(0.0, min(slots) - now_s)
        return self.gossip_bus.publish(self.region, sat_id, own_wait_s, now_s)

    def route_request(self, req: WorkloadRequest, now_s: float) -> RoutingDecision | None:
        """Select best (Ground Station, Satellite Cluster) and publish updated load to GossipBus."""
        # 1. Sync global queue view (own 0s lag + peer 1s lag, decayed by age)
        queue_view = self.sync_from_gossip(now_s)

        # 2. Query live SGP4 RF links across all ground stations
        t_int = min(self.ground_network.duration_s, max(0, int(round(now_s))))
        links = self.ground_network.visible_links(t_int)
        if not links:
            return None  # Global ocean blackout

        # 3. Lookup O(1) cached Hex-Cell cluster capacity for each visible satellite
        cluster_caps = {
            lk.snapshot.sat_id: self.cluster_heuristics.get_cluster(
                lk.snapshot.sat_id, t_int
            ).cluster_capacity
            for lk in links
        }

        # 4. Score & select best (station, sat) pair
        decision = self.lb_core.select_route(
            req,
            links,
            sat_queue_waits=queue_view,
            sat_cluster_capacities=cluster_caps,
        )
        if decision is None:
            return None

        # 5. Estimate compute (zero future peeking) & reserve slot + push GossipHeartbeat
        gpu = self.lb_core.gpu
        est_out = self.lb_core.estimator.estimate_output_tokens()
        decode_rate = gpu.decode_tok_s * (
            gpu.eclipse_throttle_factor if decision.in_eclipse else 1.0
        )
        est_compute_s = (req.prompt_tokens / gpu.prefill_tok_s) + (est_out / decode_rate)
        self.reserve_and_publish(decision.sat_id, est_compute_s, now_s)

        # 6. Return routing decision
        return decision

    def record_completion(self, output_tokens: int) -> None:
        """Update Rolling P75 output-length estimator after a request finishes."""
        self.lb_core.record_completion(output_tokens)
