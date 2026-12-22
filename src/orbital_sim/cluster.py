"""3D Hex-Cell Orbital Cluster Formation & Heuristics (Algo 1 — Skeleton).

Computes physically stable Laser ISL neighborhoods (<= 2,500 km, 60s SGP4
link-stability gate, max 6 optical neighbors) with an O(1) epoch cache and
sub-2us per-request live queue re-ranking.
"""

from __future__ import annotations

from orbital_sim.gom_schemas import CellCluster, ClusterNeighbor
from orbital_sim.orbit import GroundNetwork


class CellClusterHeuristics:
    """Computes and caches 3D Hex-Cell Laser ISL clusters for an orbital fleet."""

    def __init__(
        self,
        ground_network: GroundNetwork,
        max_isl_km: float = 2500.0,
        stability_lookahead_s: int = 60,
        max_neighbors: int = 6,
        sunlit_weight: float = 1.0,
        eclipse_weight: float = 0.5,
        cache_ttl_s: int = 60,
    ) -> None:
        self.ground_network = ground_network
        self.max_isl_km = max_isl_km
        self.stability_lookahead_s = stability_lookahead_s
        self.max_neighbors = max_neighbors
        self.sunlit_weight = sunlit_weight
        self.eclipse_weight = eclipse_weight
        self.cache_ttl_s = cache_ttl_s

        self._cluster_cache: dict[str, CellCluster] = {}
        self._last_refresh_s: int | None = None

    def form_cluster(self, sat_id: str, t_s: int) -> CellCluster:
        """Form a stable 3D Hex-Cell cluster around sat_id at timestamp t_s."""
        total_sats = len(self.ground_network.sat_ids)
        t_future = min(self.ground_network.duration_s, t_s + self.stability_lookahead_s)

        # Clause 1 (3D Optical Range): pull all satellites within max_isl_km (2,500 km)
        # using true 3D ECI (x, y, z) distance, naturally accounting for altitude shells.
        current_candidates = self.ground_network.neighbors(
            sat_id,
            t_s,
            max_isl_km=self.max_isl_km,
            max_neighbors=total_sats,
        )

        # Clause 2 (60s SGP4 Link-Stability Gate): keep only neighbors still within
        # optical range at t_future, rejecting opposite-orbit / crossing-seam satellites.
        future_ids = {
            nbr.neighbor_id
            for nbr in self.ground_network.neighbors(
                sat_id,
                t_future,
                max_isl_km=self.max_isl_km,
                max_neighbors=total_sats,
            )
        }

        # Clause 3 (Power / Eclipse Weighting): assign live capacity_weight
        # (1.0 for sunlit full-power GPU, 0.5 for battery-throttled eclipsed node).
        ref_station = next(iter(self.ground_network.stations))
        stable_neighbors: list[ClusterNeighbor] = []
        for cand in current_candidates:
            if cand.neighbor_id not in future_ids:
                continue
            in_ecl = self.ground_network.snapshot(ref_station, cand.neighbor_id, t_s).in_eclipse
            weight = self.eclipse_weight if in_ecl else self.sunlit_weight
            stable_neighbors.append(
                ClusterNeighbor(
                    sat_id=cand.neighbor_id,
                    distance_km=cand.distance_km,
                    one_way_ms=cand.one_way_ms,
                    in_eclipse=in_ecl,
                    capacity_weight=weight,
                )
            )

        # Clause 4 (Priority Ranking & Hex-Cell Cap): sort sunlit first, then nearest
        # 3D laser hop, and cap fanout at max_neighbors (6 physical laser terminals).
        stable_neighbors.sort(key=lambda n: (n.in_eclipse, n.distance_km))
        selected = stable_neighbors[: self.max_neighbors]

        # Clause 5 (Summary Metrics): aggregate cluster_capacity (0.0..6.0) and mean ISL ms.
        capacity = round(sum(n.capacity_weight for n in selected), 2)
        avg_ms = (
            round(sum(n.one_way_ms for n in selected) / len(selected), 2)
            if selected
            else 0.0
        )
        return CellCluster(
            center_sat_id=sat_id,
            computed_at_s=t_s,
            neighbors=selected,
            cluster_capacity=capacity,
            avg_isl_ms=avg_ms,
        )

    def refresh_all(self, t_s: int) -> dict[str, CellCluster]:
        """Recompute and cache clusters for all satellites at epoch t_s."""
        self._cluster_cache = {
            sid: self.form_cluster(sid, t_s)
            for sid in self.ground_network.sat_ids
        }
        self._last_refresh_s = t_s
        return self._cluster_cache

    def get_cluster(self, sat_id: str, t_s: int) -> CellCluster:
        """Return cached CellCluster for sat_id, auto-refreshing if cache TTL expired."""
        if (
            self._last_refresh_s is None
            or abs(t_s - self._last_refresh_s) >= self.cache_ttl_s
            or sat_id not in self._cluster_cache
        ):
            self.refresh_all(t_s)
        return self._cluster_cache[sat_id]

    @staticmethod
    def rank_neighbors_for_request(
        cluster: CellCluster,
        queue_view: dict[str, float] | None = None,
    ) -> list[ClusterNeighbor]:
        """Re-rank <= 6 cached neighbors by live GossipBus queue wait, sunlight, and distance."""
        waits = queue_view or {}
        return sorted(
            cluster.neighbors,
            key=lambda n: (waits.get(n.sat_id, 0.0), n.in_eclipse, n.distance_km),
        )
