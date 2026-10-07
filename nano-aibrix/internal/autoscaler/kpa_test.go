// KPA dual-track tests (chunk 3, §2.4): panic entry/exit, high-water mark,
// rate clamps, tolerance band, and the declared no-panic-at-idle deviation.
// Driven through Reconcile(now) with the reconcile_test.go fakes.
package autoscaler

import (
	"testing"
	"time"
)

func kpaReconciler(src *fakeSource, sc *fakeScaler) *Reconciler {
	r := NewReconciler(testPolicy, 30*time.Second, src, sc)
	kpa := DefaultKPAConfig()
	r.KPA = kpa
	return r
}

// §2.4 deviation regression: true idle (both tracks zero) must NOT enter
// panic — aibrix's stable<=0→panic (kpa.go:92) would pin replicas against
// the ratified scale-to-zero semantics (V12). Also shows the downscale rate
// cap: 4 → floor(4/2) = 2 in one tick, not straight to 0.
func TestKPAIdleNeverPanics(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{}} // all four fields zero
	sc := &fakeScaler{cur: 4}
	r := kpaReconciler(src, sc)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if out.Mode != "stable" || !out.Wrote || out.Reason != "scale_down_window" {
		t.Fatalf("outcome = %+v, want stable-mode downscale write", out)
	}
	if out.Applied != 2 {
		t.Fatalf("applied = %d, want rate-capped 4 -> 2", out.Applied)
	}
}

// ratio 6 > threshold 2 → panic mode; panic track drives the write.
func TestKPAPanicEntryScalesUp(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 6, QueueDepthStable: 1}}
	sc := &fakeScaler{cur: 1}
	r := kpaReconciler(src, sc)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	// panic rec ceil(1*6/2)=3 clamped to max(1, ceil(2*1))=2; stable rec 1
	if !out.Wrote || out.Applied != 2 || out.Mode != "panic" || out.Reason != "scale_up" {
		t.Fatalf("outcome = %+v, want panic scale_up to 2", out)
	}
}

// the KV signal alone can trip the switch (dominant-signal ratio, §2.4 rule 1).
func TestKPAPanicViaKVSignal(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{KVUtilization: 0.9, KVUtilizationStable: 0.4}}
	sc := &fakeScaler{cur: 2}
	r := kpaReconciler(src, sc)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	// ratio 0.9/0.4 = 2.25 > 2 → panic; kv rec ceil(2*0.9/0.5)=4
	if !out.Wrote || out.Applied != 4 || out.Mode != "panic" {
		t.Fatalf("outcome = %+v, want panic scale_up to 4 via KV", out)
	}
}

// while panicking the high-water mark forbids downscale even when the panic
// recommendation falls below the mark (kpa.go:177-185).
func TestKPAPanicHighWaterNoDownscale(t *testing.T) {
	t0 := time.Now()
	src := &fakeSource{}
	sc := &fakeScaler{cur: 2}
	r := kpaReconciler(src, sc)

	// t0: ratio 2.1 → panic; panic rec ceil(2*4.2/2)=5 clamped to 4 → write 4
	src.snap = MetricsSnapshot{QueueDepth: 4.2, QueueDepthStable: 2.0}
	if _, err := r.Reconcile(t0); err != nil {
		t.Fatal(err)
	}
	if sc.cur != 4 {
		t.Fatalf("setup: cur = %d, want 4", sc.cur)
	}
	// t1: still panicking (ratio 3) but recs collapse below the mark → hold at 4
	src.snap = MetricsSnapshot{QueueDepth: 0.3, QueueDepthStable: 0.1}
	out, err := r.Reconcile(t0.Add(time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.Applied != 4 || out.Mode != "panic" || out.Reason != "hold" {
		t.Fatalf("outcome = %+v, want panic hold at the high-water mark 4", out)
	}
}

// panic exit resets the mark; the downscale then walks through the
// stabilization window (platform/008 ① composition, §2.4 rule 4).
func TestKPAPanicExitResetsMarkAndScalesDown(t *testing.T) {
	t0 := time.Now()
	src := &fakeSource{}
	sc := &fakeScaler{cur: 2}
	r := kpaReconciler(src, sc)

	// t0: panic up to 4 (as above)
	src.snap = MetricsSnapshot{QueueDepth: 4.2, QueueDepthStable: 2.0}
	if _, err := r.Reconcile(t0); err != nil {
		t.Fatal(err)
	}
	// t0+1s: still panic, hold at the mark (window feeds 4)
	src.snap = MetricsSnapshot{QueueDepth: 0.3, QueueDepthStable: 0.1}
	if _, err := r.Reconcile(t0.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	// t0+2s: ratio 1 → exit panic, mark resets to 4; rec 2 → window max 4 → hold
	src.snap = MetricsSnapshot{QueueDepth: 0.2, QueueDepthStable: 0.2}
	out, err := r.Reconcile(t0.Add(2 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if out.Mode != "stable" || out.Wrote || out.Reason != "hold" {
		t.Fatalf("outcome = %+v, want stable hold behind the hot window", out)
	}
	// t0+40s: window drained → scale down to 2 (rate cap floor(4/2))
	out, err = r.Reconcile(t0.Add(40 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 2 || out.Mode != "stable" {
		t.Fatalf("outcome = %+v, want scale_down_window to 2 after panic exit", out)
	}
}

// one tick can never more than double (kpa.go:117-118): 50 recs → 2.
func TestKPAMaxScaleUpRateClamp(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 100, QueueDepthStable: 0.1}}
	sc := &fakeScaler{cur: 1}
	r := kpaReconciler(src, sc)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 2 {
		t.Fatalf("outcome = %+v, want rate-clamped scale to 2", out)
	}
}

// inside the ±10% band both tracks hold current — no flapping around target
// (kpa.go:121-138).
func TestKPAToleranceBandHold(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{
		QueueDepth: 2.0, QueueDepthStable: 2.0, KVUtilization: 0.5, KVUtilizationStable: 0.5,
	}}
	sc := &fakeScaler{cur: 3}
	r := kpaReconciler(src, sc)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if out.Wrote || out.Reason != "hold" || out.Mode != "stable" {
		t.Fatalf("outcome = %+v, want tolerance-band hold at 3", out)
	}
}

// scale-from-zero under KPA stays in STABLE mode (declared deviation): the
// instant track + demand floor carry it, no panic pin (§2.4 rule 1).
func TestKPAFromZeroStaysStable(t *testing.T) {
	src := &fakeSource{snap: MetricsSnapshot{QueueDepth: 6}} // no stable history
	sc := &fakeScaler{cur: 0}
	r := kpaReconciler(src, sc)
	r.Demand = demandAlways(true)

	out, err := r.Reconcile(time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 1 || out.Mode != "stable" {
		t.Fatalf("outcome = %+v, want stable-mode from-zero to 1", out)
	}
}

// the mark is PER-EPISODE (§2.4 rule 2, LV2-caught): aibrix never resets
// maxPanicPods (kpa.go:178-185 — monotonic for the PA lifetime), so a second
// burst would jump 1 -> 4 on its entry tick, voiding the rate clamp
// (§2.4 rule 3). nano resets at both edges; episode 2 must ramp 1 -> 2.
func TestKPAPanicMarkIsPerEpisode(t *testing.T) {
	t0 := time.Now()
	src := &fakeSource{}
	sc := &fakeScaler{cur: 2}
	r := kpaReconciler(src, sc)

	// episode 1: ratio 2.1 → panic, mark rides to 4
	src.snap = MetricsSnapshot{QueueDepth: 4.2, QueueDepthStable: 2.0}
	if _, err := r.Reconcile(t0); err != nil {
		t.Fatal(err)
	}
	src.snap = MetricsSnapshot{QueueDepth: 0.3, QueueDepthStable: 0.1} // ratio 3, hold at mark
	if _, err := r.Reconcile(t0.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	// exit (ratio 1); stable-mode downscale walks 4 → 2 → 1 through the window
	src.snap = MetricsSnapshot{QueueDepth: 0.2, QueueDepthStable: 0.2}
	if _, err := r.Reconcile(t0.Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(t0.Add(40 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(t0.Add(45 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reconcile(t0.Add(71 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if sc.cur != 1 {
		t.Fatalf("setup: cur = %d, want 1", sc.cur)
	}
	// episode 2 entry: write must respect the rate clamp from cur=1
	src.snap = MetricsSnapshot{QueueDepth: 6, QueueDepthStable: 0.3} // ratio 20 → panic
	out, err := r.Reconcile(t0.Add(75 * time.Second))
	if err != nil {
		t.Fatal(err)
	}
	if !out.Wrote || out.Applied != 2 || out.Mode != "panic" {
		t.Fatalf("outcome = %+v, want episode-2 entry to write 2 (rate clamp), not the stale mark 4", out)
	}
}

func TestKPAConfigValidation(t *testing.T) {
	if _, err := NewKPAConfig(1.0, 2, 2, 0.1, 0.1); err == nil {
		t.Fatal("want error for threshold <= 1")
	}
	if _, err := NewKPAConfig(2.0, 0.5, 2, 0.1, 0.1); err == nil {
		t.Fatal("want error for scale-up rate < 1")
	}
	if _, err := NewKPAConfig(2.0, 2, 2, 1.0, 0.1); err == nil {
		t.Fatal("want error for tolerance >= 1")
	}
	if _, err := NewKPAConfig(2.0, 2, 2, 0.1, 0.1); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
}
