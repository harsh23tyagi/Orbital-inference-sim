"""Unit tests for OrbitalDataIngestionFactory and OfflineIngestionPipeline."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orbital_sim.ephemeris_feed import (
    OfflineIngestionPipeline,
    OrbitalDataIngestionFactory,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_factory_creates_offline_pipeline_and_loads_real_tles():
    pipeline = OrbitalDataIngestionFactory.create(
        mode="offline",
        tle_path=DATA_DIR / "constellation_tle.txt",
    )
    assert isinstance(pipeline, OfflineIngestionPipeline)

    records = pipeline.load_records()
    assert len(records) == 18
    assert all(r.line1.startswith("1 ") and r.line2.startswith("2 ") for r in records)
    assert all(r.epoch_utc.tzinfo == timezone.utc for r in records)


def test_staleness_detection_for_leo_drag():
    pipeline = OrbitalDataIngestionFactory.create(
        mode="offline",
        tle_path=DATA_DIR / "constellation_tle.txt",
    )
    records = pipeline.load_records()
    oldest_epoch = min(r.epoch_utc for r in records)

    # 12 hours after oldest epoch -> fresh
    assert pipeline.is_stale(records, now_utc=oldest_epoch + timedelta(hours=12), max_age_hours=48.0) is False
    # 72 hours after oldest epoch -> stale
    assert pipeline.is_stale(records, now_utc=oldest_epoch + timedelta(hours=72), max_age_hours=48.0) is True


def test_live_mode_raises_not_implemented():
    with pytest.raises(NotImplementedError):
        OrbitalDataIngestionFactory.create(
            mode="live",
            tle_path=DATA_DIR / "constellation_tle.txt",
        )
