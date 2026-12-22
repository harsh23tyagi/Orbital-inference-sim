"""Unit tests for CellClusterHeuristics (C1.3 — Algo 1)."""

from datetime import datetime, timezone
from pathlib import Path

from orbital_sim.cluster import CellClusterHeuristics
from orbital_sim.gom_schemas import CellCluster, ClusterNeighbor
from orbital_sim.orbit import GroundNetwork

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class _FakeNet:
    """Minimal deterministic stub to test 60s stability rejection & eclipse weights."""

    def __init__(self) -> None:
        self.sat_ids = ["SAT-CENTER", "SAT-STABLE-SUN", "SAT-STABLE-ECL", "SAT-SEAM-DROP"]
        self.stations = {"Ashburn-VA": None}
        self.duration_s = 600

    def neighbors(self, sat_id: str, t_s: int, max_isl_km: float = 2500.0, max_neighbors: int = 6):
        from orbital_sim.orbit import NeighborLink

        if t_s == 100:
            return [
                NeighborLink("SAT-SEAM-DROP", 600.0, 2.0),  # close at t=100, gone at t=160
                NeighborLink("SAT-STABLE-ECL", 900.0, 3.0),
                NeighborLink("SAT-STABLE-SUN", 1200.0, 4.0),
            ][:max_neighbors]
        # At t_future=160, SAT-SEAM-DROP has flown past 2,500 km optical range
        return [
            NeighborLink("SAT-STABLE-ECL", 910.0, 3.04),
            NeighborLink("SAT-STABLE-SUN", 1210.0, 4.04),
        ][:max_neighbors]

    def snapshot(self, station_name: str, sat_id: str, t_s: int):
        from orbital_sim.orbit import SatSnapshot

        return SatSnapshot(
            sat_id=sat_id,
            t_s=t_s,
            pos_eci_km=(7000.0, 0.0, 0.0),
            elevation_deg=30.0,
            slant_range_km=900.0,
            visible=True,
            t_los_s=200,
            rtt_ms=6.0,
            in_eclipse=(sat_id == "SAT-STABLE-ECL"),
        )


def test_stability_gate_rejects_seam_drop_and_weights_eclipse():
    heuristics = CellClusterHeuristics(_FakeNet())  # type: ignore[arg-type]
    cluster = heuristics.form_cluster("SAT-CENTER", t_s=100)

    # SAT-SEAM-DROP rejected; sunlit node ranked ahead of closer eclipsed node
    assert [n.sat_id for n in cluster.neighbors] == ["SAT-STABLE-SUN", "SAT-STABLE-ECL"]
    assert cluster.cluster_capacity == 1.5  # 1.0 sunlit + 0.5 eclipsed
    assert cluster.avg_isl_ms == 3.5  # mean(4.0, 3.0)


def test_rank_neighbors_for_request_uses_live_queue_view():
    cluster = CellCluster(
        center_sat_id="SAT-CENTER",
        computed_at_s=100,
        neighbors=[
            ClusterNeighbor(sat_id="SAT-A", distance_km=800.0, one_way_ms=2.67, in_eclipse=False, capacity_weight=1.0),
            ClusterNeighbor(sat_id="SAT-B", distance_km=1200.0, one_way_ms=4.0, in_eclipse=False, capacity_weight=1.0),
        ],
        cluster_capacity=2.0,
        avg_isl_ms=3.34,
    )
    # SAT-A has 20s queue, SAT-B is idle -> SAT-B jumps to #1 for this request
    ranked = CellClusterHeuristics.rank_neighbors_for_request(cluster, {"SAT-A": 20.0})
    assert [n.sat_id for n in ranked] == ["SAT-B", "SAT-A"]


def test_real_constellation_cluster_cache_and_ttl_refresh():
    net = GroundNetwork(
        tle_path=DATA_DIR / "constellation_tle.txt",
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=600,
        step_s=10,
    )
    heuristics = CellClusterHeuristics(net, cache_ttl_s=60)
    sat0 = net.sat_ids[0]

    c1 = heuristics.get_cluster(sat0, t_s=100)
    assert c1.computed_at_s == 100
    assert len(c1.neighbors) <= 6
    assert all(n.distance_km <= 2500.0 for n in c1.neighbors)

    # Within 60s TTL -> serves cached snapshot (computed_at_s stays 100)
    c2 = heuristics.get_cluster(sat0, t_s=130)
    assert c2.computed_at_s == 100

    # Past 60s TTL -> auto-refreshes at t=170
    c3 = heuristics.get_cluster(sat0, t_s=170)
    assert c3.computed_at_s == 170
