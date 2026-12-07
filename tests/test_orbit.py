"""Unit tests for the real SGP4 ConstellationEngine."""

from datetime import datetime, timezone
from pathlib import Path

from orbital_sim.orbit import ConstellationEngine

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
