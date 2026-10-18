// Issue #2: per-pod series are evicted when the provider reports a pod exit
// (pool.PodDeleteSource hook → DeleteLabelValues) — the exposition drops the
// dead pod's address and the in-process registry shrinks back to ~live pods.
package gateway

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus"

	"nano-aibrix/internal/strategy"
)

// hookProvider doubles as a Provider and a PodDeleteSource; the gateway must
// wire routed/failover eviction through the hook at construction.
type hookProvider struct {
	pods []strategy.PodView
	hook func(name, addr string)
}

func (h *hookProvider) Pods() []strategy.PodView { return h.pods }
func (h *hookProvider) Ready() bool              { return true }
func (h *hookProvider) OnPodDelete(fn func(name, addr string)) { h.hook = fn }

// gatherMetric reports whether the exposition currently contains a series of
// `family` carrying pod=<pod>.
func gatherMetric(t *testing.T, reg *prometheus.Registry, family, pod string) bool {
	t.Helper()
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, mf := range mfs {
		if mf.GetName() != family {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "pod" && l.GetValue() == pod {
					return true
				}
			}
		}
	}
	return false
}

func TestPodDeleteEvictsSeries(t *testing.T) {
	hp := &hookProvider{pods: []strategy.PodView{
		{Name: "pod-a", Addr: "10.0.0.1:8001", Metrics: map[string]float64{}},
		{Name: "pod-b", Addr: "10.0.0.2:8001", Metrics: map[string]float64{}},
	}}
	srv, err := NewWithPool(hp, "round_robin", prometheus.NewRegistry())
	if err != nil {
		t.Fatal(err)
	}
	if hp.hook == nil {
		t.Fatal("gateway did not register a PodDeleteSource eviction hook")
	}

	// both pods routed (in-package: drive the counters the way
	// handleCompletions does)
	srv.routed.WithLabelValues("round_robin", "10.0.0.1:8001").Inc()
	srv.failover.WithLabelValues("round_robin", "10.0.0.1:8001").Inc()
	srv.routed.WithLabelValues("round_robin", "10.0.0.2:8001").Inc()

	if !gatherMetric(t, srv.reg, "nano_gateway_routed_total", "10.0.0.1:8001") {
		t.Fatal("routed series for pod-a missing before eviction")
	}

	hp.hook("pod-a", "10.0.0.1:8001")

	if gatherMetric(t, srv.reg, "nano_gateway_routed_total", "10.0.0.1:8001") {
		t.Fatal("routed series for pod-a survived eviction")
	}
	if gatherMetric(t, srv.reg, "nano_gateway_failover_total", "10.0.0.1:8001") {
		t.Fatal("failover series for pod-a survived eviction")
	}
	if !gatherMetric(t, srv.reg, "nano_gateway_routed_total", "10.0.0.2:8001") {
		t.Fatal("pod-b series must be untouched by pod-a's eviction")
	}

	// IP reuse re-creates the series with correct attribution (declared in
	// the hook comment)
	srv.routed.WithLabelValues("round_robin", "10.0.0.1:8001").Inc()
	if !gatherMetric(t, srv.reg, "nano_gateway_routed_total", "10.0.0.1:8001") {
		t.Fatal("series did not re-create after eviction (IP reuse path)")
	}
}

// Static providers have a fixed addr set and implement no hook — the gateway
// must tolerate the absence (type assertion, not interface requirement).
func TestStaticProviderNeedsNoHook(t *testing.T) {
	srv, err := New([]string{"127.0.0.1:8001"}, "round_robin")
	if err != nil {
		t.Fatal(err)
	}
	srv.routed.WithLabelValues("round_robin", "127.0.0.1:8001").Inc()
	if !gatherMetric(t, srv.reg, "nano_gateway_routed_total", "127.0.0.1:8001") {
		t.Fatal("static-provider series missing (hook absence broke exposition?)")
	}
}
