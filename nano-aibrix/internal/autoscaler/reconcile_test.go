// Reconciler decision-loop tests: fakes for MetricsSource / Scaler /
// DownscaleGuard + a synthetic clock driven through Reconcile(now).
// Semantics under test = impl-record/platform/008 rulings ①②③.
package autoscaler

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"
)

// ---- fakes -------------------------------------------------------------

type fakeSource struct {
	snap MetricsSnapshot
	err  error
}

func (f *fakeSource) Snapshot() (MetricsSnapshot, error) { return f.snap, f.err }

type fakeScaler struct {
	cur   int32
	wrote []int32
}

func (f *fakeScaler) Replicas() (int32, error) { return f.cur, nil }
func (f *fakeScaler) Write(n int32) error {
	f.wrote = append(f.wrote, n)
	f.cur = n
	return nil
}

type vetoGuard struct{ allow bool }

func (v vetoGuard) AllowDownscale(MetricsSnapshot) bool { return v.allow }

var testPolicy = ScalingPolicy{
	MinReplicas:         0,
	MaxReplicas:         10,
	TargetQueueDepth:    2,
	TargetKVUtilization: 0.5,
}

func demandAlways(v bool) func() (bool, error) {
	return func() (bool, error) { return v, nil }
}

// ---- ① scale-up bypasses the window ------------------------------------

func TestReconcileScaleUpImmediate(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 6}}
	sc := &fakeScaler{cur: 3}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	// ceil(3 * 6 / 2) = 9
	if !out.Wrote || out.Applied != 9 || out.Reason != "scale_up" {
		t.Fatalf("outcome = %+v, want scale_up to 9", out)
	}
	if len(sc.wrote) != 1 || sc.wrote[0] != 9 {
		t.Fatalf("writes = %v, want [9]", sc.wrote)
	}
}

// ---- ② gateway demand floor (scale-from-zero) ---------------------------

func TestReconcileDemandFloorFromZero(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{}} // zero pods → zero metrics
	sc := &fakeScaler{cur: 0}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)
	r.Demand = demandAlways(true)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	// formula alone: ceil(1 * 0 / 2) = 0 → demand floor lifts it to 1
	if !out.Wrote || out.Applied != 1 || out.Recommend != 1 {
		t.Fatalf("outcome = %+v, want demand floor to 1", out)
	}
}

func TestReconcileDemandFloorHoldsAtOne(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{}}
	sc := &fakeScaler{cur: 1}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)
	r.Demand = demandAlways(true)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	// rec = 1 == cur → hold; the window keeps 1 so the deployment never
	// walks to zero while demand persists (V12 from-zero counterpart).
	if out.Wrote || out.Current != 1 || out.Reason != "hold" {
		t.Fatalf("outcome = %+v, want hold at 1", out)
	}
	if max := r.Window.Observe(time.Now(), 0); max < 1 {
		t.Fatalf("window lost the demand-floor recommendation: max = %d", max)
	}
}

// without demand, zero metrics walk the deployment to zero (V12 to-zero).
func TestReconcileToZeroWithoutDemand(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{}}
	sc := &fakeScaler{cur: 1}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 0 || out.Reason != "scale_down_window" {
		t.Fatalf("outcome = %+v, want scale_down_window to 0", out)
	}
}

// ---- ① downscale stabilization window -----------------------------------

// hot window blocks the downscale; after it drains the write lands on the
// window max, not the latest recommendation.
func TestReconcileDownscaleWindow(t *testing.T) {
	t0 := time.Now()
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 6}}
	sc := &fakeScaler{cur: 3}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)

	// t0: queue pressure → immediate scale-up to 9
	if _, err := r.Reconcile(t0); err != nil {
		t.Fatal(err)
	}
	// t0+10s: load gone (rec 0) but t0's 9 is still inside the window → hold
	src.snap = MetricsSnapshot{}
	out, err := r.Reconcile(t0.Add(10 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.WindowMax != 9 || out.Reason != "hold" {
		t.Fatalf("outcome = %+v, want hold behind window max 9", out)
	}
	// t0+40s: t0 aged out (window 30s) → scale down to the window max 0
	out, err = r.Reconcile(t0.Add(40 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 0 || out.Reason != "scale_down_window" {
		t.Fatalf("outcome = %+v, want scale_down_window to 0", out)
	}
	if len(sc.wrote) != 2 || sc.wrote[0] != 9 || sc.wrote[1] != 0 {
		t.Fatalf("writes = %v, want [9 0]", sc.wrote)
	}
}

// intermediate recommendations never override an older, higher one while it
// is still in the window — the downscale lands on the max (flapping guard).
func TestReconcileDownscaleLandsOnWindowMax(t *testing.T) {
	t0 := time.Now()
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 6}} // rec 9 at cur 3
	sc := &fakeScaler{cur: 3}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)

	if _, err := r.Reconcile(t0); err != nil {
		t.Fatal(err)
	}
	// t0+10s: rec = ceil(9 * 0.8 / 2) = 4, window max 9 → hold
	src.snap = MetricsSnapshot{QueueDepth: 0.8}
	out, err := r.Reconcile(t0.Add(10 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.WindowMax != 9 {
		t.Fatalf("outcome = %+v, want hold behind 9", out)
	}
	// t0+40s: only the 4s remain → downscale lands on 4, not 0
	out, err = r.Reconcile(t0.Add(40 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 4 || out.Reason != "scale_down_window" {
		t.Fatalf("outcome = %+v, want scale_down_window to 4", out)
	}
	if len(sc.wrote) != 2 || sc.wrote[1] != 4 {
		t.Fatalf("writes = %v, want [... 4]", sc.wrote)
	}
}

// ---- ③ downscale guard veto ---------------------------------------------

func TestReconcileGuardVeto(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{}}
	sc := &fakeScaler{cur: 3}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)
	r.Guard = vetoGuard{allow: false}

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.Reason != "downscale_veto" || out.Current != 3 {
		t.Fatalf("outcome = %+v, want vetoed downscale", out)
	}
	if len(sc.wrote) != 0 {
		t.Fatalf("writes = %v, want none", sc.wrote)
	}

	r.Guard = vetoGuard{allow: true}
	out, err = r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 0 {
		t.Fatalf("outcome = %+v, want allowed downscale to 0", out)
	}
}

// ---- error paths write nothing ------------------------------------------

func TestReconcileSourceErrorNoWrite(t *testing.T) {
	src := &fakeSource{err: errors.New("prometheus down")}
	sc := &fakeScaler{cur: 3}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)
	r.Demand = demandAlways(true)

	if _, err := r.Reconcile(time.Now()); err == nil {
		t.Fatal("want error from snapshot failure")
	}
	if len(sc.wrote) != 0 {
		t.Fatalf("writes = %v, want none on source error", sc.wrote)
	}
}

func TestReconcileDemandProbeErrorNoWrite(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{}}
	sc := &fakeScaler{cur: 1}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)
	r.Demand = func() (bool, error) { return false, errors.New("query failed") }

	if _, err := r.Reconcile(time.Now()); err == nil {
		t.Fatal("want error from demand probe failure")
	}
	if len(sc.wrote) != 0 {
		t.Fatalf("writes = %v, want none on probe error", sc.wrote)
	}
}

// ---- Run: the daemon shell (first coverage, issue #7) --------------------
//
// Run's goroutine touches the fakes concurrently with the test's polling, so
// these use an atomic scaler instead of fakeScaler (race-free by construction).

type runScaler struct {
	cur   atomic.Int32
	wrote atomic.Int32
	first atomic.Int32 // first written value (later ticks may write more)
}

func (s *runScaler) Replicas() (int32, error) { return s.cur.Load(), nil }
func (s *runScaler) Write(n int32) error {
	if s.wrote.CompareAndSwap(0, 1) {
		s.first.Store(n)
	}
	s.cur.Store(n)
	return nil
}

// ticker path: Run reconciles per interval, writes scale decisions and logs
// them — the behavior cmd/autoscaler relies on. Asserts on the FIRST write:
// the loop keeps ticking while the test observes, so only the first decision
// is deterministic.
func TestReconcilerRunTicksAndLogs(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 6}} // ceil(1 * 6 / 2) = 3 from zero
	sc := &runScaler{}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)

	logs := make(chan string, 1) // drop-on-full: logf must never block Run
	logf := func(format string, args ...any) {
		select {
		case logs <- fmt.Sprintf(format, args...):
		default:
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		r.Run(ctx, 5*time.Millisecond, logf)
	}()
	defer func() {
		cancel()
		<-done
	}()

	deadline := time.Now().Add(2 * time.Second)
	for sc.wrote.Load() == 0 {
		if time.Now().After(deadline) {
			t.Fatal("Run never wrote a scale decision")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if first := sc.first.Load(); first != 3 {
		t.Fatalf("first write = %d, want 3 (scale_up from zero)", first)
	}
	select {
	case <-logs:
	case <-time.After(2 * time.Second):
		t.Fatal("scale write must be logged")
	}
}

// wake path: an informer event triggers a sync ahead of the (never-firing)
// ticker — the controller requeue semantics cmd wiring depends on.
func TestReconcilerRunWakeTriggersSync(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 6}}
	sc := &runScaler{}
	r := NewReconciler(testPolicy, time.Hour, src, sc) // ticker never fires in-test
	wake := make(chan struct{})
	r.Wake = wake

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		r.Run(ctx, time.Hour, func(string, ...any) {})
	}()
	defer func() {
		cancel()
		<-done
	}()

	wake <- struct{}{}
	deadline := time.Now().Add(2 * time.Second)
	for sc.wrote.Load() == 0 {
		if time.Now().After(deadline) {
			t.Fatal("wake did not trigger a sync")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if first := sc.first.Load(); first != 3 {
		t.Fatalf("first write = %d, want 3 (scale_up on the wake-triggered round)", first)
	}
}

func TestActiveStreamGuardVetoesAndReleases(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 2, KVUtilization: 0, RunningBatch: 1}}
	sc := &fakeScaler{cur: 1}
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)
	r.Guard = ActiveStreamGuard{}

	t0 := time.Now()
	if out, err := r.Reconcile(t0); err != nil || out.Reason != "hold" {
		t.Fatalf("t0 (seed window) = (%+v, %v), want hold", out, err)
	}

	// Queue drains to 0, but window is still warm at t0+1s -> hold.
	src.snap.QueueDepth = 0
	out, err := r.Reconcile(t0.Add(1 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.Reason != "hold" {
		t.Fatalf("t0+1s = %+v, want hold while window warm", out)
	}

	// Past stabilization window, RunningBatch > 0 must veto scale-to-zero.
	out, err = r.Reconcile(t0.Add(32 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.Reason != "downscale_veto" || sc.cur != 1 {
		t.Fatalf("t0+32s (RunningBatch=1) = %+v, want downscale_veto", out)
	}

	// ActiveStreams > 0 via Probe also vetoes even if RunningBatch == 0.
	src.snap.RunningBatch = 0
	probeActive := true
	r.Guard = ActiveStreamGuard{Probe: func() (bool, error) { return probeActive, nil }}
	out, err = r.Reconcile(t0.Add(35 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.Reason != "downscale_veto" || sc.cur != 1 {
		t.Fatalf("t0+35s (Probe=true) = %+v, want downscale_veto", out)
	}

	// Once active work finishes, scale-to-zero proceeds.
	probeActive = false
	out, err = r.Reconcile(t0.Add(40 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 0 || out.Reason != "scale_down_window" {
		t.Fatalf("t0+40s (idle) = %+v, want scale_down_window to 0", out)
	}
}
