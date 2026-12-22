"""Ground-Orbit-Mesh (GoM) protocol wire contracts (Pydantic v2).

Kept separate from experiment/benchmark schemas (schemas.py) so GoM's
protocol messages remain self-contained and directly referenceable as the
wire specification for Paper B-1.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BundleStatus = Literal["pending", "flushed", "expired"]
PriorityTier = Literal[0, 1, 2]  # 0 = P0 (urgent/short), 1 = P1 (standard), 2 = P2 (heavy/batch)
DeliveryMode = Literal["direct", "isl_relay", "dtn_revival"]


def classify_priority(output_tokens: int) -> PriorityTier:
    """Assign DTN flush priority tier from generated response size."""
    if output_tokens <= 128:
        return 0  # P0: short interactive answer -> flushes first at AOS
    if output_tokens <= 512:
        return 1  # P1: standard conversational response -> flushes second
    return 2  # P2: heavy/long-tail response -> flushes last


class DTNBundle(BaseModel):
    """RFC 9171-inspired store-carry-forward response bundle persisted on an orbital node."""

    bundle_id: str
    sat_id: str
    req_id: str
    priority: PriorityTier
    payload_bytes: int = Field(ge=0)
    payload_json: str = "{}"
    created_t_s: float
    expires_t_s: float
    status: BundleStatus = "pending"
    flushed_t_s: float | None = None
    flushed_station: str | None = None


class RoutingDecision(BaseModel):
    """Output of the ephemeris-aware Ground Mega Load Balancer for one request."""

    station_name: str
    sat_id: str
    t_los_s: int = Field(ge=0)
    total_rtt_ms: float = Field(ge=0.0)
    in_eclipse: bool
    est_total_s: float = Field(ge=0.0)
    fits_pass_window: bool
    score: float


class ClusterNeighbor(BaseModel):
    """Single stable Laser ISL neighbor inside an orbital Hex-Cell cluster."""

    sat_id: str
    distance_km: float = Field(ge=0.0)
    one_way_ms: float = Field(ge=0.0)
    in_eclipse: bool
    capacity_weight: float = Field(ge=0.0)


class CellCluster(BaseModel):
    """Cached Hex-Cell neighborhood around a center/entry orbital GPU node."""

    center_sat_id: str
    computed_at_s: int = Field(ge=0)
    neighbors: list[ClusterNeighbor] = Field(default_factory=list)
    cluster_capacity: float = Field(ge=0.0)
    avg_isl_ms: float = Field(ge=0.0)


class HexClusterPlan(BaseModel):
    """Execution plan produced by SatRouter for a single request in orbit."""

    entry_sat_id: str
    neighbor_sat_ids: list[str] = Field(default_factory=list)
    pipeline_stages: int = Field(ge=1, le=3)
    speedup_factor: float = Field(ge=1.0)
    isl_overhead_ms: float = Field(ge=0.0)


class ResponseMetadata(BaseModel):
    """Delivery audit metadata emitted by RespRegistryBus when an answer reaches the client."""

    req_id: str
    client_webhook: str = ""
    delivery_mode: DeliveryMode
    ingress_station: str
    delivery_station: str
    relay_sat_id: str | None = None
    revival_wait_s: float = Field(default=0.0, ge=0.0)
    delivered_t_s: float = Field(ge=0.0)
