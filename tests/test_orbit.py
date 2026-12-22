"""Unit tests for the real SGP4 ConstellationEngine."""

from datetime import datetime, timezone
from pathlib import Path

from orbital_sim.orbit import ConstellationEngine, GroundNetwork

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_constellation_engine_loads_and_propagates():
    engine = ConstellationEngine(
        tle_path=DATA_DIR / "constellation_tle.txt",
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=3600,
        step_s=10,
    )
    assert len(engine.sat_ids) == 18

    stats = engine.summary_stats()
    assert 0.0 < stats["avg_single_sat_visibility_pct"] < 30.0
    assert 0.0 <= stats["avg_single_sat_eclipse_pct"] <= 55.0

    # Verify snapshot fields & T_LOS consistency
    for t_s in range(0, 3600, 300):
        for snap in engine.visible_satellites(t_s):
            assert snap.visible is True
            assert snap.elevation_deg >= engine.ground_station.min_elevation_deg
            assert snap.t_los_s >= 0
            assert snap.rtt_ms is not None and 3.0 <= snap.rtt_ms <= 25.0


def test_ground_network_visible_links_and_next_aos():
    net = GroundNetwork(
        tle_path=DATA_DIR / "constellation_tle.txt",
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=3600,
        step_s=10,
    )
    stats = net.summary_stats()
    single_stats = net.engines["Ashburn-VA"].summary_stats()
    assert stats["num_stations"] == 4
    # Global 4-station coverage must strictly exceed single-station Ashburn coverage
    assert stats["global_any_visible_pct"] > single_stats["constellation_any_visible_pct"]

    # Verify visible_links returns valid active GroundLink objects
    links = net.visible_links(600)
    assert len(links) >= 1
    for link in links:
        assert link.snapshot.visible is True
        assert link.total_rtt_ms >= link.fiber_rtt_ms

    # Verify next_aos finds the exact earliest future contact across all 4 stations
    target_sat = net.sat_ids[0]
    aos = net.next_aos(target_sat, after_t_s=0)
    assert aos is not None
    assert aos.station_name in net.stations
    if aos.aos_t_s <= net.duration_s:
        snap_at_aos = net.snapshot(aos.station_name, target_sat, aos.aos_t_s)
        assert snap_at_aos.visible is True
        # If AOS is strictly after start, satellite must not be visible at ANY station 1 step earlier
        if aos.aos_t_s >= net.step_s:
            prev_t = aos.aos_t_s - net.step_s
            assert all(not net.snapshot(st, target_sat, prev_t).visible for st in net.stations)
