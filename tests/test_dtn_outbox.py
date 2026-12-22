"""Unit tests for ResponseStore and SQLiteResponseStore (WAL DTN revival)."""

from pathlib import Path

from orbital_sim.dtn_outbox import SQLiteResponseStore
from orbital_sim.gom_schemas import classify_priority


def test_sqlite_wal_mode_enabled_on_disk(tmp_path: Path):
    db_file = tmp_path / "sat_outbox.db"
    store = SQLiteResponseStore(db_file)
    try:
        assert store.journal_mode() == "wal"
    finally:
        store.close()


def test_priority_fifo_flush_ordering():
    store = SQLiteResponseStore(":memory:")
    try:
        store.enqueue("SAT-1", "req-p2", priority=2, payload_bytes=4000, created_t_s=10.0)
        store.enqueue("SAT-1", "req-p1", priority=1, payload_bytes=1200, created_t_s=12.0)
        store.enqueue("SAT-1", "req-p0-late", priority=0, payload_bytes=300, created_t_s=20.0)
        store.enqueue("SAT-1", "req-p0-early", priority=0, payload_bytes=300, created_t_s=15.0)

        flushed = store.flush("SAT-1", now_t_s=100.0, station_name="Frankfurt-DE")
        assert [b.req_id for b in flushed] == [
            "req-p0-early",
            "req-p0-late",
            "req-p1",
            "req-p2",
        ]
        assert all(b.flushed_station == "Frankfurt-DE" for b in flushed)
        assert store.pending_count("SAT-1") == 0
    finally:
        store.close()


def test_ttl_expiration_and_byte_budget_cap():
    store = SQLiteResponseStore(":memory:")
    try:
        # Stale P0 bundle (expires at t=50)
        store.enqueue("SAT-2", "req-stale", priority=0, payload_bytes=200, created_t_s=10.0, ttl_s=40.0)
        # Fresh P0 (300B) and heavy P2 (5000B)
        store.enqueue("SAT-2", "req-p0-ok", priority=0, payload_bytes=300, created_t_s=20.0, ttl_s=600.0)
        store.enqueue("SAT-2", "req-p2-big", priority=2, payload_bytes=5000, created_t_s=25.0, ttl_s=600.0)

        # Short pass with only 1,000 byte budget at t=100s
        flushed = store.flush("SAT-2", now_t_s=100.0, station_name="Svalbard-NO", max_bytes=1000)
        assert [b.req_id for b in flushed] == ["req-p0-ok"]
        assert store.pending_count("SAT-2") == 1  # req-p2-big still safely queued

        st = store.stats()
        assert st["expired"] == 1
        assert st["flushed"] == 1
        assert st["pending"] == 1
        assert st["total_flushed_bytes"] == 300

        # Next pass has full budget -> req-p2-big flushes cleanly
        flushed_next = store.flush("SAT-2", now_t_s=500.0, station_name="Ashburn-VA", max_bytes=10_000)
        assert [b.req_id for b in flushed_next] == ["req-p2-big"]
        assert store.pending_count("SAT-2") == 0
    finally:
        store.close()


def test_classify_priority_tiers():
    assert classify_priority(64) == 0
    assert classify_priority(128) == 0
    assert classify_priority(256) == 1
    assert classify_priority(1024) == 2
