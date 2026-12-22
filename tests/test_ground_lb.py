"""Unit tests for RollingLengthEstimator and GroundMegaLB (3C.4)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from orbital_sim.ephemeris_feed import OrbitalDataIngestionFactory
from orbital_sim.gossip import GossipBus
from orbital_sim.ground_lb import GroundMegaLB, RegionalGoMLB, RollingLengthEstimator
from orbital_sim.orbit import GroundLink, GroundNetwork, SatSnapshot
from orbital_sim.schemas import WorkloadRequest

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_link(
    station: str,
    sat_id: str,
    t_los_s: int,
    in_eclipse: bool = False,
    fiber_rtt_ms: float = 0.0,
    radio_rtt_ms: float = 6.0,
) -> GroundLink:
    snap = SatSnapshot(
        sat_id=sat_id,
        t_s=100,
        pos_eci_km=(7000.0, 0.0, 0.0),
        elevation_deg=35.0,
        slant_range_km=900.0,
        visible=True,
        t_los_s=t_los_s,
        rtt_ms=radio_rtt_ms,
        in_eclipse=in_eclipse,
    )
    return GroundLink(station_name=station, fiber_rtt_ms=fiber_rtt_ms, snapshot=snap)


def test_rolling_estimator_cold_start_and_adaptation():
    est = RollingLengthEstimator(window_size=10, percentile=75.0, cold_start_tokens=300, min_samples=5)
    assert est.estimate_output_tokens() == 300
    assert est.estimate_output_tokens(max_tokens=150) == 150

    for tok in [400, 600, 800, 1000, 1200]:
        est.record_completion(tok)
    assert est.estimate_output_tokens() == 1000  # 75th percentile of [400..1200]


def test_ground_lb_avoids_setting_satellite_trap():
    lb = GroundMegaLB()
    req = WorkloadRequest(req_id="r1", arrival_s=0.0, prompt_tokens=600, output_tokens=250)

    setting_sat = _make_link("Ashburn-VA", "SAT-SETTING", t_los_s=5, fiber_rtt_ms=0.0)
    rising_sat = _make_link("Frankfurt-DE", "SAT-RISING", t_los_s=320, fiber_rtt_ms=85.0)

    decision = lb.select_route(req, [setting_sat, rising_sat])
    assert decision is not None
    assert decision.sat_id == "SAT-RISING"
    assert decision.station_name == "Frankfurt-DE"
    assert decision.fits_pass_window is True


def test_ground_lb_prefers_sunlit_over_eclipsed_when_tied():
    lb = GroundMegaLB()
    req = WorkloadRequest(req_id="r2", arrival_s=0.0, prompt_tokens=500, output_tokens=300)

    eclipsed = _make_link("Ashburn-VA", "SAT-ECLIPSE", t_los_s=300, in_eclipse=True)
    sunlit = _make_link("Ashburn-VA", "SAT-SUNLIT", t_los_s=300, in_eclipse=False)

    decision = lb.select_route(req, [eclipsed, sunlit])
    assert decision is not None
    assert decision.sat_id == "SAT-SUNLIT"
    assert decision.in_eclipse is False


def test_ground_lb_blackout_and_risky_fallback():
    lb = GroundMegaLB()
    req = WorkloadRequest(req_id="r3", arrival_s=0.0, prompt_tokens=500, output_tokens=300)

    # Global blackout -> None
    assert lb.select_route(req, []) is None

    # All visible satellites setting (< est_total_s) -> picks largest T_LOS as best-effort
    s1 = _make_link("Ashburn-VA", "SAT-A", t_los_s=8)
    s2 = _make_link("Oregon-US", "SAT-B", t_los_s=20)
    decision = lb.select_route(req, [s1, s2])
    assert decision is not None
    assert decision.sat_id == "SAT-B"
    assert decision.fits_pass_window is False


def test_regional_gom_lb_init_hydrates_ephemeris_and_slots():
    tle_path = DATA_DIR / "constellation_tle.txt"
    pipeline = OrbitalDataIngestionFactory.create(mode="offline", tle_path=tle_path)
    net = GroundNetwork(
        tle_path=tle_path,
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=600,
        step_s=10,
    )
    bus = GossipBus()
    us_lb = RegionalGoMLB(
        region="US",
        ephemeris_pipeline=pipeline,
        ground_network=net,
        gossip_bus=bus,
    )

    assert us_lb.region == "US"
    assert len(us_lb._tle_records) == 18
    assert len(us_lb._own_slots) == 18
    assert all(len(slots) == 2 and slots == [0.0, 0.0] for slots in us_lb._own_slots.values())
    assert us_lb._merged_queue_view == {}

    oldest_epoch = min(r.epoch_utc for r in us_lb._tle_records)
    assert us_lb.ephemeris_stale(oldest_epoch + timedelta(hours=6)) is False
    assert us_lb.ephemeris_stale(oldest_epoch + timedelta(hours=72)) is True


def test_regional_gom_lb_supports_heterogeneous_slot_capacities():
    tle_path = DATA_DIR / "constellation_tle.txt"
    pipeline = OrbitalDataIngestionFactory.create(mode="offline", tle_path=tle_path)
    net = GroundNetwork(
        tle_path=tle_path,
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=600,
        step_s=10,
    )
    sat_edge, sat_rack, sat_default = net.sat_ids[0], net.sat_ids[1], net.sat_ids[2]
    us_lb = RegionalGoMLB(
        region="US",
        ephemeris_pipeline=pipeline,
        ground_network=net,
        gossip_bus=GossipBus(),
        sat_slot_capacities={sat_edge: 1, sat_rack: 8},
    )

    assert len(us_lb._own_slots[sat_edge]) == 1
    assert len(us_lb._own_slots[sat_rack]) == 8
    assert len(us_lb._own_slots[sat_default]) == 2  # fallback default


def test_regional_lb_reserve_publish_and_cross_region_sync_with_decay():
    tle_path = DATA_DIR / "constellation_tle.txt"
    pipeline = OrbitalDataIngestionFactory.create(mode="offline", tle_path=tle_path)
    net = GroundNetwork(
        tle_path=tle_path,
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=600,
        step_s=10,
    )
    bus = GossipBus(sync_interval_s=1.0, ttl_s=5.0)
    us_lb = RegionalGoMLB(region="US", ephemeris_pipeline=pipeline, ground_network=net, gossip_bus=bus)
    eu_lb = RegionalGoMLB(region="EU", ephemeris_pipeline=pipeline, ground_network=net, gossip_bus=bus)
    sat_a = net.sat_ids[0]

    # Request 1 @ t=100s (20s compute) -> slots [120, 0] -> wait 0s
    hb1 = us_lb.reserve_and_publish(sat_a, est_compute_s=20.0, now_s=100.0)
    assert hb1.queue_wait_s == 0.0

    # Request 2 @ t=102s (25s compute) -> slots [120, 127] -> wait 18s
    hb2 = us_lb.reserve_and_publish(sat_a, est_compute_s=25.0, now_s=102.0)
    assert hb2.queue_wait_s == 18.0

    # Request 3 @ t=105s (15s compute) -> slots [135, 127] -> wait 22s
    hb3 = us_lb.reserve_and_publish(sat_a, est_compute_s=15.0, now_s=105.0)
    assert hb3.queue_wait_s == 22.0

    # At t=105.5s: US sees own write decayed by 0.5s (21.5s); EU still hasn't received 1s heartbeat
    assert us_lb.sync_from_gossip(now_s=105.5) == {sat_a: 21.5}
    assert eu_lb.sync_from_gossip(now_s=105.5) == {}

    # At t=106.0s: EU sees US heartbeat decayed by 1.0s (21.0s remaining)
    assert eu_lb.sync_from_gossip(now_s=106.0) == {sat_a: 21.0}


def test_ground_lb_cluster_bonus_prefers_clustered_satellite():
    req = WorkloadRequest(req_id="r-cluster", arrival_s=0.0, prompt_tokens=600, output_tokens=300)
    isolated = _make_link("Ashburn-VA", "SAT-ISOLATED", t_los_s=200, fiber_rtt_ms=0.0)
    clustered = _make_link("Frankfurt-DE", "SAT-CLUSTERED", t_los_s=200, fiber_rtt_ms=85.0)
    caps = {"SAT-ISOLATED": 0.0, "SAT-CLUSTERED": 3.0}

    # With default cluster_bonus_s=1.5 -> -4.5s edge overcomes 85ms transatlantic fiber
    lb_with_bonus = GroundMegaLB(cluster_bonus_s=1.5)
    d1 = lb_with_bonus.select_route(req, [isolated, clustered], sat_cluster_capacities=caps)
    assert d1 is not None and d1.sat_id == "SAT-CLUSTERED"

    # With cluster_bonus_s=0.0 -> isolated Ashburn node wins on lower RTT
    lb_no_bonus = GroundMegaLB(cluster_bonus_s=0.0)
    d2 = lb_no_bonus.select_route(req, [isolated, clustered], sat_cluster_capacities=caps)
    assert d2 is not None and d2.sat_id == "SAT-ISOLATED"


def test_multi_region_us_eu_lbs_route_around_busy_sat_via_gossip():
    tle_path = DATA_DIR / "constellation_tle.txt"
    pipeline = OrbitalDataIngestionFactory.create(mode="offline", tle_path=tle_path)
    net = GroundNetwork(
        tle_path=tle_path,
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=1500,
        step_s=1,
    )
    bus = GossipBus(sync_interval_s=1.0, ttl_s=5.0)
    us_lb = RegionalGoMLB(region="US", ephemeris_pipeline=pipeline, ground_network=net, gossip_bus=bus)
    eu_lb = RegionalGoMLB(region="EU", ephemeris_pipeline=pipeline, ground_network=net, gossip_bus=bus)

    # At t=1200s, Frankfurt sees 2 satellites (STARLINK-5059 & STARLINK-3631)
    req1 = WorkloadRequest(req_id="us-1", arrival_s=1200.0, prompt_tokens=1500, output_tokens=400)
    req2 = WorkloadRequest(req_id="us-2", arrival_s=1200.2, prompt_tokens=1500, output_tokens=400)
    d1 = us_lb.route_request(req1, now_s=1200.0)
    d2 = us_lb.route_request(req2, now_s=1200.2)
    assert d1 is not None and d2 is not None
    # Both requests land on the #1 satellite, filling its 2 GPU slots (~13s wait published)
    assert d1.sat_id == d2.sat_id
    saturated_sat = d1.sat_id

    # After 1.1s gossip sync lag, EU LB sees saturated_sat's queue and routes to a different sat
    req3 = WorkloadRequest(req_id="eu-1", arrival_s=1201.3, prompt_tokens=1500, output_tokens=400)
    d3 = eu_lb.route_request(req3, now_s=1201.3)
    assert d3 is not None
    assert d3.sat_id != saturated_sat
