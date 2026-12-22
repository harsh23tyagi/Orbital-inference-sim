"""Unit tests for ResponseRegistry and InMemoryRespRegistryBus (3D.2a)."""

import pytest

from orbital_sim.resp_registry import InMemoryRespRegistryBus


def test_register_and_cross_station_revival_delivery():
    bus = InMemoryRespRegistryBus()
    bus.register("bg-0142", "https://client.example.com/hook", ingress_station="Ashburn-VA")

    payload, meta = bus.deliver(
        req_id="bg-0142",
        response_payload='{"tokens": 1240}',
        delivery_mode="dtn_revival",
        delivery_station="Frankfurt-DE",
        delivered_t_s=2298.0,
        revival_wait_s=355.0,
    )
    assert payload == '{"tokens": 1240}'
    assert meta.client_webhook == "https://client.example.com/hook"
    assert meta.ingress_station == "Ashburn-VA"
    assert meta.delivery_station == "Frankfurt-DE"
    assert meta.delivery_mode == "dtn_revival"
    assert meta.revival_wait_s == 355.0

    # Polling fallback works via get_delivery
    polled = bus.get_delivery("bg-0142")
    assert polled is not None and polled[1] == meta
    assert bus.delivery_counts() == {"direct": 0, "isl_relay": 0, "dtn_revival": 1}


def test_deliver_unregistered_req_raises_key_error():
    bus = InMemoryRespRegistryBus()
    with pytest.raises(KeyError):
        bus.deliver(
            req_id="missing-1",
            response_payload="{}",
            delivery_mode="direct",
            delivery_station="Ashburn-VA",
            delivered_t_s=100.0,
        )
