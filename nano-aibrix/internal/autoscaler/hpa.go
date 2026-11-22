// Package autoscaler — reactive (HPA-style) scaling math, the Go port of
// src/nano_aibrix/autoscaler.py (T5 phase 1, semantics preserved; platform/006).
//
// Source mapping (production reference, read-only):
//   - Decision → write-back boundary:
//     repos/aibrix pkg/controller/podautoscaler/workload_scale.go:212
//     SetDesiredReplicas (chunk 2 plugs client-go into the same edge)
//   - Deviation: aibrix KPA adds a proactive (window/panic) component on top
//     of the reactive formula; nano ships the reactive trunk only, the KPA
//     double-track is a stretch goal (doc/topics/t5_nano_aibrix.md §5).
package autoscaler

import (
	"errors"
	"math"
)

// ScalingPolicy bounds and targets for one engine Deployment.
type ScalingPolicy struct {
	MinReplicas         int32
	MaxReplicas         int32
	TargetQueueDepth    float64 // desired concurrent queued requests per pod
	TargetKVUtilization float64 // desired KV pool utilization, 0..1
}

// MetricsSnapshot aggregates per-pod signals (from engine /metrics, C2 schema).
type MetricsSnapshot struct {
	QueueDepth    float64
	KVUtilization float64

	// Stable-track (long-window average) values for the same signals — the
	// KPA dual-track smooth rail (§2.4, chunk 3). The panic track is the
	// instant fields above. Zero in hpa mode (PromSource fills both).
	QueueDepthStable    float64
	KVUtilizationStable float64

	// Optional active-work signals checked by ActiveStreamGuard (C2 v1.3 SSE).
	RunningBatch  float64
	ActiveStreams float64
}

// HPAReplicas computes ceil(current * metric / target), the standard HPA
// ratio formula.
//
// current == 0 is treated as 1: 0 * anything == 0 would deadlock a
// scale-to-zero deployment that receives traffic again.
func HPAReplicas(current int, metric, target float64) (int, error) {
	if target <= 0 {
		return 0, errors.New("target must be > 0")
	}
	if current < 0 {
		return 0, errors.New("current replicas must be >= 0")
	}
	effective := max(current, 1)
	return int(math.Ceil(float64(effective) * metric / target)), nil
}

// DesiredReplicas scales on the dominant signal (max of both), clamped to
// [min, max].
//
// max-of-signals biases toward scale-up: queue pressure and KV pressure are
// both admission risks, under-scaling on either one is the failure mode.
func DesiredReplicas(current int, m MetricsSnapshot, p ScalingPolicy) (int, error) {
	byQueue, err := HPAReplicas(current, m.QueueDepth, p.TargetQueueDepth)
	if err != nil {
		return 0, err
	}
	byKV, err := HPAReplicas(current, m.KVUtilization, p.TargetKVUtilization)
	if err != nil {
		return 0, err
	}
	desired := max(byQueue, byKV)
	return max(int(p.MinReplicas), min(int(p.MaxReplicas), desired)), nil
}
