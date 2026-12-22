"""Soft-state 1-second Gossip Bus for active-active regional GoM Load Balancers.

Models realistic cross-region load propagation lag (sync_interval_s = 1.0s)
and crash-safe soft-state expiry (ttl_s = 5.0s) using relative queue_wait_s
durations so heartbeats remain immune to wall-clock skew.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GossipHeartbeat:
    """Single regional load-state heartbeat for one orbital GPU node."""

    region: str
    sat_id: str
    queue_wait_s: float
    published_at_s: float


class GossipBus:
    """In-memory soft-state gossip mesh connecting active-active regional LBs."""

    def __init__(self, sync_interval_s: float = 1.0, ttl_s: float = 5.0) -> None:
        self.sync_interval_s = sync_interval_s
        self.ttl_s = ttl_s
        self._records: dict[tuple[str, str], GossipHeartbeat] = {}

    def publish(
        self,
        region: str,
        sat_id: str,
        queue_wait_s: float,
        now_s: float,
    ) -> GossipHeartbeat:
        """Record a regional LB's latest estimated GPU wait on sat_id."""
        hb = GossipHeartbeat(
            region=region,
            sat_id=sat_id,
            queue_wait_s=max(0.0, float(queue_wait_s)),
            published_at_s=float(now_s),
        )
        self._records[(region, sat_id)] = hb
        return hb

    def get_queue_view(self, reader_region: str, now_s: float) -> dict[str, float]:
        """Return reader_region's local RAM view of sat_id -> decayed remaining queue_wait_s."""
        totals: dict[str, float] = {}
        for hb in self._records.values():
            age_s = now_s - hb.published_at_s
            if age_s < 0.0 or age_s > self.ttl_s:
                continue
            if hb.region != reader_region and age_s < self.sync_interval_s:
                continue  # Peer heartbeat still in flight across Earth fiber
            remaining_s = max(0.0, hb.queue_wait_s - age_s)
            if remaining_s > 0.0:
                totals[hb.sat_id] = totals.get(hb.sat_id, 0.0) + remaining_s
        return {sid: round(val, 3) for sid, val in totals.items()}

    def purge_expired(self, now_s: float) -> int:
        """Remove heartbeats older than ttl_s and return the number purged."""
        expired_keys = [
            key
            for key, hb in self._records.items()
            if (now_s - hb.published_at_s) > self.ttl_s
        ]
        for key in expired_keys:
            del self._records[key]
        return len(expired_keys)

    def active_count(self, now_s: float) -> int:
        """Return count of currently live (unexpired) heartbeat records."""
        return sum(
            1
            for hb in self._records.values()
            if 0.0 <= (now_s - hb.published_at_s) <= self.ttl_s
        )
