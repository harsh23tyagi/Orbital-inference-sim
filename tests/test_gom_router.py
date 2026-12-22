"""Unit tests for SatRouter (Hex-Cell pipeline planning)."""

from datetime import datetime, timezone
from pathlib import Path

from orbital_sim.gom_router import SatRouter, run_gom_simulation
from orbital_sim.gom_schemas import CellCluster, ClusterNeighbor
from orbital_sim.orbit import GroundNetwork
from orbital_sim.schemas import WorkloadRequest
from orbital_sim.workload import load_workload

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _sample_cluster() -> CellCluster:
    return CellCluster(
        center_sat_id="SAT-ENTRY",
        computed_at_s=600,
        neighbors=[
            ClusterNeighbor(sat_id="SAT-SUN-1", distance_km=900.0, one_way_ms=3.0, in_eclipse=False, capacity_weight=1.0),
            ClusterNeighbor(sat_id="SAT-SUN-2", distance_km=1200.0, one_way_ms=4.0, in_eclipse=False, capacity_weight=1.0),
            ClusterNeighbor(sat_id="SAT-ECL-1", distance_km=600.0, one_way_ms=2.0, in_eclipse=True, capacity_weight=0.5),
        ],
        cluster_capacity=2.5,
        avg_isl_ms=3.0,
    )


def test_sat_router_skips_pipeline_for_light_request():
    router = SatRouter()
    light_req = WorkloadRequest(req_id="r-light", arrival_s=0.0, prompt_tokens=200, output_tokens=100)
    plan = router.plan_execution(light_req, "SAT-ENTRY", _sample_cluster(), est_output_tokens=200)
    assert plan.pipeline_stages == 1
    assert plan.speedup_factor == 1.0
    assert plan.neighbor_sat_ids == []


def test_sat_router_recruits_sunlit_partners_and_skips_eclipsed():
    router = SatRouter()
    heavy_req = WorkloadRequest(req_id="r-heavy", arrival_s=0.0, prompt_tokens=1200, output_tokens=500)
    # SAT-SUN-1 has 15s queue, SAT-SUN-2 is idle -> SAT-SUN-2 ranked first; SAT-ECL-1 excluded
    plan = router.plan_execution(
        heavy_req,
        "SAT-ENTRY",
        _sample_cluster(),
        est_output_tokens=300,
        queue_view={"SAT-SUN-1": 15.0},
    )
    assert plan.pipeline_stages == 3
    assert plan.speedup_factor == 2.1
    assert plan.neighbor_sat_ids == ["SAT-SUN-2", "SAT-SUN-1"]
    assert plan.isl_overhead_ms == 14.0  # 2 * (4.0 + 3.0)


def test_gom_full_significantly_outperforms_gom_lb_only_on_burstgpt():
    tle_path = DATA_DIR / "constellation_tle.txt"
    net = GroundNetwork(
        tle_path=tle_path,
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=7200,
        step_s=1,
    )
    ds, reqs = load_workload(DATA_DIR / "burstgpt_slice.json", horizon_s=7000.0)

    lb_only, _, _ = run_gom_simulation(net, tle_path, ds, reqs, mode="gom_lb_only")
    full, _, diag = run_gom_simulation(net, tle_path, ds, reqs, mode="gom_full")

    assert lb_only.completed + lb_only.blackout_timeouts + lb_only.mid_gen_los_drops == 500
    assert full.completed + full.blackout_timeouts + full.mid_gen_los_drops == 500
    assert full.completion_rate_pct > lb_only.completion_rate_pct
    assert full.completion_rate_pct >= 95.0
    assert diag["pipeline_accelerated"] > 0
