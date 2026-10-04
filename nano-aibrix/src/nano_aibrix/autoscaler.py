"""Autoscaler decision core — reactive (HPA-style) scaling math.

Pure stdlib: qualifies for C5 LV1-a verification.

Source mapping (production reference, read-only):
- Decision -> write-back boundary:
    repos/aibrix pkg/controller/podautoscaler/workload_scale.go:212
    SetDesiredReplicas (nano phase 3 plugs a K8s API client into the same edge)
- Target value semantics:
    repos/aibrix pkg/utils/pametrics/target_value.go
- Deviation: aibrix KPA adds a proactive (window/panic) component on top of
  the reactive formula; nano ships the reactive trunk only, KPA double-track
  is a stretch goal (doc/topics/t5_nano_aibrix.md §1.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ScalingPolicy:
    min_replicas: int
    max_replicas: int
    target_queue_depth: float  # desired concurrent queued requests per pod
    target_kv_utilization: float  # desired KV pool utilization, 0..1


@dataclass(frozen=True)
class MetricsSnapshot:
    """Aggregated per-pod signals (from engine /metrics, C2 schema)."""

    queue_depth: float
    kv_utilization: float


def hpa_replicas(current: int, metric: float, target: float) -> int:
    """ceil(current * metric / target), the standard HPA ratio formula.

    current == 0 is treated as 1: 0 * anything == 0 would deadlock a
    scale-to-zero deployment that receives traffic again.
    """
    if target <= 0:
        raise ValueError("target must be > 0")
    if current < 0:
        raise ValueError("current replicas must be >= 0")
    effective = max(current, 1)
    return math.ceil(effective * metric / target)


def desired_replicas(
    current: int, metrics: MetricsSnapshot, policy: ScalingPolicy
) -> int:
    """Scale on the dominant signal (max of both), clamped to [min, max].

    max-of-signals biases toward scale-up: queue pressure and KV pressure are
    both admission risks, under-scaling on either one is the failure mode.
    """
    candidates = (
        hpa_replicas(current, metrics.queue_depth, policy.target_queue_depth),
        hpa_replicas(current, metrics.kv_utilization, policy.target_kv_utilization),
    )
    desired = max(candidates)
    return max(policy.min_replicas, min(policy.max_replicas, desired))
