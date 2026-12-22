"""Pluggable Delay-Tolerant Networking (DTN) ResponseStore & SQLite WAL adapter.

Defines the abstract ResponseStore contract so Ground-Orbit-Mesh (GoM) can run
on any persistent store-and-forward backend (SQLite WAL, RocksDB, LMDB, Redis,
or NASA ION SDR) without changing routing or revival logic.
"""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path

from orbital_sim.gom_schemas import DTNBundle, PriorityTier


class ResponseStore(ABC):
    """Abstract store-carry-forward priority store for orbital LLM response revival."""

    @abstractmethod
    def enqueue(
        self,
        sat_id: str,
        req_id: str,
        priority: PriorityTier,
        payload_bytes: int,
        created_t_s: float,
        ttl_s: float = 1800.0,
        payload_json: str = "{}",
    ) -> DTNBundle:
        """Persist a completed response bundle on sat_id during a blackout."""

    @abstractmethod
    def flush(
        self,
        sat_id: str,
        now_t_s: float,
        station_name: str,
        max_bytes: int = 50_000_000,
    ) -> list[DTNBundle]:
        """Expire stale bundles and flush pending bundles in P0 -> P1 -> P2 order at AOS."""

    @abstractmethod
    def pending_count(self, sat_id: str | None = None) -> int:
        """Return count of currently pending bundles (for one satellite or entire fleet)."""

    @abstractmethod
    def stats(self) -> dict:
        """Return aggregate store telemetry (pending, flushed, expired, flushed bytes)."""

    def close(self) -> None:
        """Optional cleanup hook for file/network-backed adapters."""


class SQLiteResponseStore(ResponseStore):
    """Crash-safe SQLite WAL reference implementation of ResponseStore."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self._seq = 0
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS bundles (
                bundle_id       TEXT PRIMARY KEY,
                sat_id          TEXT NOT NULL,
                req_id          TEXT NOT NULL,
                priority        INTEGER NOT NULL,
                payload_bytes   INTEGER NOT NULL,
                payload_json    TEXT NOT NULL,
                created_t_s     REAL NOT NULL,
                expires_t_s     REAL NOT NULL,
                status          TEXT NOT NULL,
                flushed_t_s     REAL,
                flushed_station TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_bundles_flush
                ON bundles (sat_id, status, priority, created_t_s);
            """
        )
        self._conn.commit()

    def journal_mode(self) -> str:
        """Return active SQLite journal mode (e.g., 'wal' on disk, 'memory' in-memory)."""
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def enqueue(
        self,
        sat_id: str,
        req_id: str,
        priority: PriorityTier,
        payload_bytes: int,
        created_t_s: float,
        ttl_s: float = 1800.0,
        payload_json: str = "{}",
    ) -> DTNBundle:
        self._seq += 1
        bundle = DTNBundle(
            bundle_id=f"b-{self._seq:05d}",
            sat_id=sat_id,
            req_id=req_id,
            priority=priority,
            payload_bytes=payload_bytes,
            payload_json=payload_json,
            created_t_s=created_t_s,
            expires_t_s=created_t_s + ttl_s,
            status="pending",
        )
        self._conn.execute(
            """
            INSERT INTO bundles (
                bundle_id, sat_id, req_id, priority, payload_bytes,
                payload_json, created_t_s, expires_t_s, status,
                flushed_t_s, flushed_station
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bundle.bundle_id,
                bundle.sat_id,
                bundle.req_id,
                bundle.priority,
                bundle.payload_bytes,
                bundle.payload_json,
                bundle.created_t_s,
                bundle.expires_t_s,
                bundle.status,
                bundle.flushed_t_s,
                bundle.flushed_station,
            ),
        )
        self._conn.commit()
        return bundle

    def flush(
        self,
        sat_id: str,
        now_t_s: float,
        station_name: str,
        max_bytes: int = 50_000_000,
    ) -> list[DTNBundle]:
        # 1. Expire stale bundles past TTL
        self._conn.execute(
            """
            UPDATE bundles
               SET status = 'expired'
             WHERE sat_id = ? AND status = 'pending' AND expires_t_s < ?
            """,
            (sat_id, now_t_s),
        )

        # 2. Pull remaining pending bundles in strict P0 -> P1 -> P2 (FIFO within tier)
        rows = self._conn.execute(
            """
            SELECT * FROM bundles
             WHERE sat_id = ? AND status = 'pending'
             ORDER BY priority ASC, created_t_s ASC, bundle_id ASC
            """,
            (sat_id,),
        ).fetchall()

        flushed: list[DTNBundle] = []
        used_bytes = 0
        flushed_ids: list[str] = []

        for row in rows:
            size = int(row["payload_bytes"])
            if used_bytes + size > max_bytes:
                continue
            used_bytes += size
            flushed_ids.append(str(row["bundle_id"]))
            flushed.append(
                DTNBundle(
                    bundle_id=str(row["bundle_id"]),
                    sat_id=str(row["sat_id"]),
                    req_id=str(row["req_id"]),
                    priority=int(row["priority"]),  # type: ignore[arg-type]
                    payload_bytes=size,
                    payload_json=str(row["payload_json"]),
                    created_t_s=float(row["created_t_s"]),
                    expires_t_s=float(row["expires_t_s"]),
                    status="flushed",
                    flushed_t_s=now_t_s,
                    flushed_station=station_name,
                )
            )

        if flushed_ids:
            placeholders = ",".join("?" for _ in flushed_ids)
            self._conn.execute(
                f"""
                UPDATE bundles
                   SET status = 'flushed', flushed_t_s = ?, flushed_station = ?
                 WHERE bundle_id IN ({placeholders})
                """,
                [now_t_s, station_name, *flushed_ids],
            )
        self._conn.commit()
        return flushed

    def pending_count(self, sat_id: str | None = None) -> int:
        if sat_id is None:
            row = self._conn.execute("SELECT COUNT(*) FROM bundles WHERE status = 'pending'").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM bundles WHERE sat_id = ? AND status = 'pending'",
                (sat_id,),
            ).fetchone()
        return int(row[0]) if row else 0

    def stats(self) -> dict:
        counts = {"pending": 0, "flushed": 0, "expired": 0}
        for row in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM bundles GROUP BY status"):
            counts[str(row["status"])] = int(row["cnt"])

        flushed_bytes_row = self._conn.execute(
            "SELECT COALESCE(SUM(payload_bytes), 0) FROM bundles WHERE status = 'flushed'"
        ).fetchone()
        by_prio = {0: 0, 1: 0, 2: 0}
        for row in self._conn.execute(
            "SELECT priority, COUNT(*) AS cnt FROM bundles WHERE status = 'flushed' GROUP BY priority"
        ):
            by_prio[int(row["priority"])] = int(row["cnt"])

        return {
            **counts,
            "total_flushed_bytes": int(flushed_bytes_row[0]) if flushed_bytes_row else 0,
            "flushed_by_priority": by_prio,
        }

    def close(self) -> None:
        self._conn.close()
