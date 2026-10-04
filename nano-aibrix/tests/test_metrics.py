"""V6: Prometheus text parsing (LV1-a)."""

from nano_aibrix.metrics import parse_prometheus_text, queue_depth_of

TEXT = """# HELP nano_queue_depth Currently queued requests.
# TYPE nano_queue_depth gauge
nano_queue_depth{engine="mock-a",model="nano-model"} 3
nano_queue_depth{engine="mock-b",model="nano-model"} 0
# TYPE nano_kv_cache_utilization gauge
nano_kv_cache_utilization{engine="mock-a",model="nano-model"} 0.250000
nano_request_total{engine="mock-a",model="nano-model",status="ok"} 12
nan_broken_line
"""


def test_v6_parse_structure():
    snap = parse_prometheus_text(TEXT)
    assert set(snap) >= {
        "nano_queue_depth",
        "nano_kv_cache_utilization",
        "nano_request_total",
    }
    # two engines distinguished by label tuple
    assert len(snap["nano_queue_depth"]) == 2


def test_v6_engine_lookup():
    snap = parse_prometheus_text(TEXT)
    assert queue_depth_of(snap, "mock-a") == 3.0
    assert queue_depth_of(snap, "mock-b") == 0.0
    assert queue_depth_of(snap, "missing") is None


def test_v6_skips_comments_and_malformed():
    snap = parse_prometheus_text(TEXT)
    assert all(k.startswith("nano_") for k in snap)
    multi_label = parse_prometheus_text(
        'nano_request_total{engine="e",status="ok"} 1\n'
    )
    labels = next(iter(multi_label["nano_request_total"]))
    assert ("engine", "e") in labels and ("status", "ok") in labels
