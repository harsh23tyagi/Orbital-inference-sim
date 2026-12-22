"""Pluggable ResponseRegistry interface and in-memory RespRegistryBus adapter.

Maps req_id -> (client_webhook, ingress_station) at uplink time so ANY ground
station receiving a direct, ISL-relayed, or DTN-revived downlink can deliver
the completed response directly back to the client (bypassing the ingress LB).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from orbital_sim.gom_schemas import DeliveryMode, ResponseMetadata


class ResponseRegistry(ABC):
    """Abstract globally replicated delivery registry (e.g., DynamoDB Global Tables / NATS)."""

    @abstractmethod
    def register(self, req_id: str, client_webhook: str, ingress_station: str) -> None:
        """Record client callback URL and ingress ground station when a request uplinks."""

    @abstractmethod
    def deliver(
        self,
        req_id: str,
        response_payload: str,
        delivery_mode: DeliveryMode,
        delivery_station: str,
        delivered_t_s: float,
        revival_wait_s: float = 0.0,
        relay_sat_id: str | None = None,
    ) -> tuple[str, ResponseMetadata]:
        """Look up client_webhook, build ResponseMetadata, record delivery, and return both."""

    @abstractmethod
    def get_delivery(self, req_id: str) -> tuple[str, ResponseMetadata] | None:
        """Fetch completed (response_payload, ResponseMetadata) for GET /jobs/{req_id} polling."""

    @abstractmethod
    def delivery_counts(self) -> dict[str, int]:
        """Return counts of delivered responses grouped by delivery_mode."""


class InMemoryRespRegistryBus(ResponseRegistry):
    """Lightweight in-memory RespRegistryBus reference adapter for v0.1 simulations."""

    def __init__(self) -> None:
        self._pending: dict[str, tuple[str, str]] = {}
        self._delivered: dict[str, tuple[str, ResponseMetadata]] = {}

    def register(self, req_id: str, client_webhook: str, ingress_station: str) -> None:
        self._pending[req_id] = (client_webhook, ingress_station)

    def deliver(
        self,
        req_id: str,
        response_payload: str,
        delivery_mode: DeliveryMode,
        delivery_station: str,
        delivered_t_s: float,
        revival_wait_s: float = 0.0,
        relay_sat_id: str | None = None,
    ) -> tuple[str, ResponseMetadata]:
        if req_id not in self._pending:
            raise KeyError(f"Unregistered req_id in RespRegistryBus: {req_id}")

        client_webhook, ingress_station = self._pending.pop(req_id)
        meta = ResponseMetadata(
            req_id=req_id,
            client_webhook=client_webhook,
            delivery_mode=delivery_mode,
            ingress_station=ingress_station,
            delivery_station=delivery_station,
            relay_sat_id=relay_sat_id,
            revival_wait_s=round(max(0.0, revival_wait_s), 3),
            delivered_t_s=round(delivered_t_s, 3),
        )
        self._delivered[req_id] = (response_payload, meta)
        self._dispatch_webhook(client_webhook, response_payload, meta)
        return response_payload, meta

    def _dispatch_webhook(
        self,
        client_webhook: str,
        response_payload: str,
        meta: ResponseMetadata,
    ) -> None:
        """Webhook execution hook (no-op bypass in offline v0.1 simulator).

        Production adapters override this to enqueue an async signed HTTP POST
        (X-GoM-Signature + Idempotency-Key + retry/DLQ) off the RF downlink hot path.
        """
        return None

    def get_delivery(self, req_id: str) -> tuple[str, ResponseMetadata] | None:
        return self._delivered.get(req_id)

    def delivery_counts(self) -> dict[str, int]:
        counts = {"direct": 0, "isl_relay": 0, "dtn_revival": 0}
        for _, meta in self._delivered.values():
            counts[meta.delivery_mode] += 1
        return counts
