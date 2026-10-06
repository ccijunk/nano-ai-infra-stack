// T5 phase 3 chunk 2 — the control loop around the hpa.go formula:
// metrics snapshot → recommendation → stabilization → scale write-back.
//
// Rulings implemented (impl-record/platform/008):
//  ① downscale stabilization window: scale-up is immediate; scale-down may
//     only target the max recommendation inside the window (K8s HPA
//     downscale-stabilization semantics, pinned by platform/008 ①; the
//     aibrix KPA stable window is the production cousin —
//     pkg/controller/podautoscaler/algorithm/kpa.go:95 StableValue/PanicValue).
//  ② gateway demand floor: rate(nano_gateway_no_upstream_total) > 0 forces
//     desired >= 1 — the gateway is the only demand witness when zero engine
//     pods report metrics (scale-from-zero; counter shipped in
//     internal/gateway, same chunk).
//  ③ DownscaleGuard is the reserved veto slot for keep-alive evidence beyond
//     the queue signal (platform/007 hit-ratio door); queue-only run
//     passes nil.
//
// Production anchor for the decision→write edge: aibrix
// pkg/controller/podautoscaler/workload_scale.go:212 SetDesiredReplicas.
package autoscaler

import (
	"context"
	"fmt"
	"sync"
	"time"
)

// MetricsSource produces the workload-aggregated snapshot (max across pods —
// §2.2 ruling ⑤, declared). Production implementation queries Prometheus
// (chunk 2 step 3); tests inject fakes.
type MetricsSource interface {
	Snapshot() (MetricsSnapshot, error)
}

// Scaler is the Scale-subresource face of the workload: read current replicas
// and write desired. Production implementation = client-go scale client
// (chunk 2 step 3).
type Scaler interface {
	Replicas() (int32, error)
	Write(replicas int32) error
}

// DownscaleGuard is the reserved veto slot (platform/008 ③). A guard that
// returns false blocks this tick's downscale; the recommendation still feeds
// the stabilization window. Queue-only run passes nil.
type DownscaleGuard interface {
	AllowDownscale(snap MetricsSnapshot) bool
}

// sample is one recommendation feeding the stabilization ring.
type sample struct {
	at time.Time
	v  int32
}

// Stabilizer keeps the recommendation ring behind the downscale window.
type Stabilizer struct {
	window time.Duration
	mu     sync.Mutex
	recs   []sample
}

// NewStabilizer builds a ring honoring the given window duration.
func NewStabilizer(window time.Duration) *Stabilizer {
	return &Stabilizer{window: window}
}

// Observe records v@now and returns the max recommendation inside the window —
// the only value a scale-down may target this tick (platform/008 ①).
func (s *Stabilizer) Observe(now time.Time, v int32) int32 {
	s.mu.Lock()
	defer s.mu.Unlock()
	cutoff := now.Add(-s.window)
	kept := s.recs[:0]
	for _, r := range s.recs {
		if !r.at.Before(cutoff) {
			kept = append(kept, r)
		}
	}
	kept = append(kept, sample{at: now, v: v})
	s.recs = kept
	m := v
	for _, r := range kept {
		if r.v > m {
			m = r.v
		}
	}
	return m
}

// Reconciler is one sync round of the daemon. Errors from Source/Scaler
// abort the round without writing (requeue semantics — Run retries next tick).
type Reconciler struct {
	Policy ScalingPolicy
	Window *Stabilizer
	Source MetricsSource
	Scaler Scaler

	// Demand probes the gateway no_upstream counter (rate > 0 over a short
	// window); nil disables the floor (②).
	Demand func() (bool, error)
	// Guard vetoes downscale when set; nil = queue-only (③).
	Guard DownscaleGuard
	// Wake optionally carries informer event triggers (PodWake.C(), k8s.go);
	// nil = ticker only (tests, plain HPA mode).
	Wake <-chan struct{}
}

// NewReconciler wires the core with a fresh stabilization window.
func NewReconciler(p ScalingPolicy, window time.Duration, src MetricsSource, sc Scaler) *Reconciler {
	return &Reconciler{Policy: p, Window: NewStabilizer(window), Source: src, Scaler: sc}
}

// Outcome is one reconcile round, for logs and tests.
type Outcome struct {
	Current   int32  // replicas before this round
	Recommend int32  // formula recommendation after the demand floor
	WindowMax int32  // downscale-allowed target this tick (0 on scale-up)
	Applied   int32  // written value when Wrote, else Current
	Wrote     bool
	Reason    string // scale_up | scale_down_window | hold | downscale_veto
}

// Reconcile runs one decision round at now.
func (r *Reconciler) Reconcile(now time.Time) (Outcome, error) {
	cur, err := r.Scaler.Replicas()
	if err != nil {
		return Outcome{}, fmt.Errorf("read replicas: %w", err)
	}
	snap, err := r.Source.Snapshot()
	if err != nil {
		return Outcome{}, fmt.Errorf("metrics snapshot: %w", err)
	}
	rec, err := DesiredReplicas(int(cur), snap, r.Policy)
	if err != nil {
		return Outcome{}, fmt.Errorf("desired replicas: %w", err)
	}
	if r.Demand != nil {
		demand, err := r.Demand()
		if err != nil {
			return Outcome{}, fmt.Errorf("demand probe: %w", err)
		}
		if demand && rec < 1 {
			rec = 1 // ②: demand witnessed, metrics silent → never to-zero
		}
	}
	recommend := int32(rec)
	out := Outcome{Current: cur, Recommend: recommend, Applied: cur}

	if recommend > cur {
		// ①: the write itself bypasses the window — admission risk is the
		// failure mode — but the recommendation still feeds it, so a following
		// downscale may not target below this peak until it ages out (K8s HPA
		// feeds the window every tick).
		r.Window.Observe(now, recommend)
		if err := r.Scaler.Write(recommend); err != nil {
			return Outcome{}, fmt.Errorf("write replicas: %w", err)
		}
		out.Applied, out.Wrote, out.Reason = recommend, true, "scale_up"
		return out, nil
	}

	max := r.Window.Observe(now, recommend)
	out.WindowMax = max
	if max >= cur {
		out.Reason = "hold" // window still hot, or recommendation == current
		return out, nil
	}
	if r.Guard != nil && !r.Guard.AllowDownscale(snap) {
		out.Reason = "downscale_veto" // ③
		return out, nil
	}
	if err := r.Scaler.Write(max); err != nil {
		return Outcome{}, fmt.Errorf("write replicas: %w", err)
	}
	out.Applied, out.Wrote, out.Reason = max, true, "scale_down_window"
	return out, nil
}

// Run drives one reconcile per tick, plus one per informer event when Wake is
// wired (aibrix controller pattern: watch events trigger reconciliation ahead
// of the periodic resync). Read/decide/write errors are logged and retried on
// the next trigger (controller requeue semantics). Determinism-tested via
// Reconcile directly; Run is the thin daemon shell the cmd wires.
func (r *Reconciler) Run(ctx context.Context, interval time.Duration, logf func(format string, args ...any)) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	sync := func(now time.Time) {
		out, err := r.Reconcile(now)
		if err != nil {
			logf("autoscaler reconcile failed: %v", err)
			return
		}
		if out.Wrote {
			logf("autoscaler scaled %d -> %d (%s)", out.Current, out.Applied, out.Reason)
		}
	}
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			sync(now)
		case <-r.Wake: // nil channel blocks forever = disabled
			sync(time.Now())
		}
	}
}
