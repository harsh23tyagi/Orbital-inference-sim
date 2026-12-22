"""Unit tests for the soft-state GossipBus with elapsed-time decay."""

from orbital_sim.gossip import GossipBus


def test_own_region_immediate_and_peer_region_sync_lag_with_decay():
    bus = GossipBus(sync_interval_s=1.0, ttl_s=5.0)
    bus.publish("US", "SAT-A", queue_wait_s=10.0, now_s=100.0)

    # At t=100.2s: US sees own write decayed by 0.2s (9.8s); EU hasn't synced yet
    assert bus.get_queue_view("US", now_s=100.2) == {"SAT-A": 9.8}
    assert bus.get_queue_view("EU", now_s=100.2) == {}

    # At t=101.0s: EU sees US heartbeat decayed by 1.0s (9.0s remaining)
    assert bus.get_queue_view("EU", now_s=101.0) == {"SAT-A": 9.0}


def test_multi_region_load_summation_with_decay():
    bus = GossipBus(sync_interval_s=1.0, ttl_s=5.0)
    bus.publish("US", "SAT-A", queue_wait_s=10.0, now_s=200.0)
    bus.publish("EU", "SAT-A", queue_wait_s=8.0, now_s=200.5)

    # At t=201.6s: US decayed by 1.6s (8.4s) + EU decayed by 1.1s (6.9s) = 15.3s
    assert bus.get_queue_view("US", now_s=201.6) == {"SAT-A": 15.3}
    assert bus.get_queue_view("EU", now_s=201.6) == {"SAT-A": 15.3}


def test_ttl_expiry_decay_to_zero_and_purge():
    bus = GossipBus(sync_interval_s=1.0, ttl_s=5.0)
    bus.publish("US", "SAT-A", queue_wait_s=12.0, now_s=300.0)
    bus.publish("EU", "SAT-B", queue_wait_s=4.0, now_s=303.0)

    assert bus.active_count(now_s=304.0) == 2

    # At t=306.0s: US expired (age 6s > 5s TTL); EU decayed by 3.0s -> 1.0s remaining
    assert bus.get_queue_view("US", now_s=306.0) == {"SAT-B": 1.0}
    assert bus.active_count(now_s=306.0) == 1
    assert bus.purge_expired(now_s=306.0) == 1
    assert bus.purge_expired(now_s=306.0) == 0

    # At t=307.5s: EU wait (4.0s) fully decayed to 0.0s -> omitted as idle
    assert bus.get_queue_view("US", now_s=307.5) == {}
