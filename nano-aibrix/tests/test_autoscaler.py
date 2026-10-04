"""V4: autoscaler decision core (LV1-a)."""

import pytest

from nano_aibrix.autoscaler import MetricsSnapshot, ScalingPolicy, desired_replicas, hpa_replicas

POLICY = ScalingPolicy(
    min_replicas=1,
    max_replicas=10,
    target_queue_depth=2.0,
    target_kv_utilization=0.6,
)


# V4a: HPA ratio formula
def test_v4_hpa_formula():
    assert hpa_replicas(2, 0.9, 0.3) == 6  # ceil(2 * 3.0)
    assert hpa_replicas(4, 1.0, 2.0) == 2  # ceil(4 * 0.5)
    assert hpa_replicas(3, 2.0, 2.0) == 3  # at target -> hold


def test_v4_current_zero_guard():
    # 0 * anything == 0 would deadlock scale-from-zero
    assert hpa_replicas(0, 0.9, 0.3) == 3
    assert hpa_replicas(0, 0.0, 0.3) == 0  # zero traffic -> desired 0 (scale-to-zero path)


def test_v4_bad_inputs():
    with pytest.raises(ValueError):
        hpa_replicas(1, 1.0, 0.0)
    with pytest.raises(ValueError):
        hpa_replicas(-1, 1.0, 1.0)


# V4b: multi-signal max + clamp
def test_v4_dominant_signal_wins():
    m = MetricsSnapshot(queue_depth=20.0, kv_utilization=0.6)
    # queue: ceil(5 * 20/2) = 50; kv: ceil(5 * 0.6/0.6) = 5 -> max 50 -> clamp 10
    assert desired_replicas(5, m, POLICY) == 10


def test_v4_clamp_min():
    m = MetricsSnapshot(queue_depth=0.0, kv_utilization=0.0)
    assert desired_replicas(5, m, POLICY) == 1  # max(min, min(max, 0))


def test_v4_scale_to_zero_when_min_zero():
    m = MetricsSnapshot(queue_depth=0.0, kv_utilization=0.0)
    policy = ScalingPolicy(min_replicas=0, max_replicas=4, target_queue_depth=2.0, target_kv_utilization=0.6)
    assert desired_replicas(2, m, policy) == 0


# V4c: monotonicity — metric up -> desired never down
def test_v4_monotonic_in_metric():
    prev = desired_replicas(
        4, MetricsSnapshot(queue_depth=0.0, kv_utilization=0.0), POLICY
    )
    for q in (0.5, 1.0, 2.0, 4.0, 8.0, 100.0):
        cur = desired_replicas(4, MetricsSnapshot(queue_depth=q, kv_utilization=0.0), POLICY)
        assert cur >= prev
        prev = cur
