"""Orbital TLE Ephemeris Ingestion Pipeline & Factory.

Top-layer component of Ground-Orbit-Mesh (Diagram 1): feeds validated,
staleness-checked TLE snapshots to active-active regional GoM Load Balancers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

IngestionMode = Literal["offline", "live"]


@dataclass(frozen=True)
class TLERecord:
    """Single validated 3-line TLE entry with parsed UTC epoch."""

    sat_id: str
    line1: str
    line2: str
    epoch_utc: datetime


def _parse_tle_epoch(line1: str) -> datetime:
    """Parse standard NORAD Line 1 epoch (cols 18:32 -> YYDDD.DDDDDDDD) into UTC datetime."""
    epoch_str = line1[18:32].strip()
    yy = int(epoch_str[:2])
    year = 2000 + yy if yy < 57 else 1900 + yy
    day_of_year = float(epoch_str[2:])
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day_of_year - 1.0)


class EphemerisIngestionPipeline(ABC):
    """Abstract base pipeline for ingesting and validating orbital TLE data."""

    @abstractmethod
    def fetch_raw_tle(self) -> str:
        """Acquire raw 3-line TLE text from the configured source."""

    def parse_tle(self, raw_text: str) -> list[TLERecord]:
        """Validate 3-line TLE blocks and parse Line 1 epoch into UTC datetime."""
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        records: list[TLERecord] = []
        for i in range(0, len(lines) - 2, 3):
            name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
            if not (l1.startswith("1 ") and l2.startswith("2 ")):
                continue
            records.append(
                TLERecord(
                    sat_id=name,
                    line1=l1,
                    line2=l2,
                    epoch_utc=_parse_tle_epoch(l1),
                )
            )
        if not records:
            raise ValueError("No valid 3-line TLE blocks found in input.")
        return records

    def load_records(self) -> list[TLERecord]:
        """Fetch raw TLE text and return parsed TLERecord entries."""
        return self.parse_tle(self.fetch_raw_tle())

    def snapshot_age_hours(self, records: list[TLERecord], now_utc: datetime) -> float:
        """Return age in hours of the oldest TLE epoch relative to now_utc."""
        if not records:
            raise ValueError("Cannot compute snapshot age of empty TLE record list.")
        now = now_utc.astimezone(timezone.utc)
        oldest = min(r.epoch_utc for r in records)
        return round(max(0.0, (now - oldest).total_seconds() / 3600.0), 2)

    def is_stale(
        self,
        records: list[TLERecord],
        now_utc: datetime,
        max_age_hours: float = 48.0,
    ) -> bool:
        """Return True if TLE snapshot exceeds LEO drag staleness threshold."""
        return self.snapshot_age_hours(records, now_utc) > max_age_hours


class OfflineIngestionPipeline(EphemerisIngestionPipeline):
    """Deterministic local-file TLE ingestion for reproducible benchmarks & tests."""

    def __init__(self, tle_path: Path) -> None:
        self.tle_path = Path(tle_path)

    def fetch_raw_tle(self) -> str:
        """Read frozen TLE snapshot from local disk."""
        if not self.tle_path.exists():
            raise FileNotFoundError(f"TLE snapshot not found: {self.tle_path}")
        return self.tle_path.read_text(encoding="utf-8")


class OrbitalDataIngestionFactory:
    """Factory creating orbital ephemeris ingestion pipelines by mode."""

    @staticmethod
    def create(
        mode: IngestionMode,
        *,
        tle_path: Path,
        source_url: str | None = None,
    ) -> EphemerisIngestionPipeline:
        """Return an EphemerisIngestionPipeline for the requested ingestion mode."""
        if mode == "offline":
            return OfflineIngestionPipeline(tle_path=tle_path)
        if mode == "live":
            raise NotImplementedError("LiveIngestionPipeline is deferred to a future milestone.")
        raise ValueError(f"Unsupported ingestion mode: {mode}")
