// Informer provider tests: pod lifecycle via the fake clientset watch cache
// (V11 semantics in miniature), scrape/backoff ownership via direct method
// calls on httptest pods. No cluster needed — LV1-a compatible.
package pool

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"

	"nano-aibrix/internal/strategy"
)

func labeledPod(name, model, ip string, phase corev1.PodPhase) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: "default",
			Labels:    map[string]string{ModelLabelName: model},
		},
		Status: corev1.PodStatus{Phase: phase, PodIP: ip},
	}
}

// readyPod marks the readiness condition True — since issue #1 the routing
// gate requires it on top of Running+IP (Running ≠ Ready).
func readyPod(name, model, ip string, phase corev1.PodPhase) *corev1.Pod {
	pod := labeledPod(name, model, ip, phase)
	pod.Status.Conditions = []corev1.PodCondition{
		{Type: corev1.PodReady, Status: corev1.ConditionTrue},
	}
	return pod
}

func newTestInformer(t *testing.T, model string, objs ...runtime.Object) *Informer {
	t.Helper()
	cs := fake.NewSimpleClientset(objs...)
	prov, err := NewInformerFor(context.Background(), cs, InformerOptions{Model: model})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cs }) // informer goroutine dies with the test context
	return prov
}

func pollUntil(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("condition not reached within 2s")
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// watch cache holds exactly the labeled+Running+Ready pods; addr = podIP:port.
func TestInformerPods(t *testing.T) {
	prov := newTestInformer(t, "nano-model",
		readyPod("engine-a", "nano-model", "10.0.0.1", corev1.PodRunning),
		labeledPod("engine-b", "nano-model", "", corev1.PodPending),   // no IP yet
		labeledPod("other", "other-model", "10.0.0.3", corev1.PodRunning), // wrong label
	)
	if !prov.Ready() {
		t.Fatal("informer not synced")
	}
	pods := prov.Pods()
	if len(pods) != 1 || pods[0].Name != "engine-a" || pods[0].Addr != "10.0.0.1:8001" {
		t.Fatalf("pods = %+v, want [engine-a@10.0.0.1:8001]", pods)
	}
}

// kubectl delete pod → watch removes it from the view (V11 mini).
func TestInformerDeleteConverges(t *testing.T) {
	cs := fake.NewSimpleClientset(readyPod("engine-a", "nano-model", "10.0.0.1", corev1.PodRunning))
	prov, err := NewInformerFor(context.Background(), cs, InformerOptions{Model: "nano-model"})
	if err != nil {
		t.Fatal(err)
	}
	if err := cs.CoreV1().Pods("default").Delete(context.Background(), "engine-a", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	pollUntil(t, func() bool { return len(prov.Pods()) == 0 })
}

// issue #1: Running ≠ Ready, and a Terminating pod is draining — neither may
// enter the route table (aibrix FilterReadyPod / IsPodTerminating semantics).
// The not-ready pod here is Running with an IP — exactly the shape the old
// filter (Phase+IP only) wrongly exposed.
func TestInformerExcludesNotReadyAndTerminating(t *testing.T) {
	terminating := readyPod("engine-t", "nano-model", "10.0.0.4", corev1.PodRunning)
	now := metav1.NewTime(time.Now())
	terminating.DeletionTimestamp = &now

	prov := newTestInformer(t, "nano-model",
		readyPod("engine-ok", "nano-model", "10.0.0.1", corev1.PodRunning),
		labeledPod("engine-boot", "nano-model", "10.0.0.2", corev1.PodRunning), // probe not passed yet
		terminating, // graceful drain: SIGTERM received, probe already failing
	)
	pods := prov.Pods()
	if len(pods) != 1 || pods[0].Name != "engine-ok" {
		t.Fatalf("pods = %+v, want [engine-ok] only", pods)
	}
}

// ---- scrape + per-pod backoff ownership (Store parity) -------------------

func newScrapeTestInformer() *Informer {
	return &Informer{
		model: "nano-model", port: 8001,
		client:       &http.Client{Timeout: time.Second},
		baseInterval: 100 * time.Millisecond,
		maxBackoff:   1 * time.Second,
		state:        map[string]*podMetricState{},
	}
}

func TestInformerScrapeUpdatesAndBacksOff(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		fmt.Fprint(w, "# TYPE nano_queue_depth gauge\nnano_queue_depth{engine=\"m\"} 3\n")
	}))
	defer engine.Close()

	p := newScrapeTestInformer()
	now := time.Now()
	p.scrape("a", engine.Listener.Addr().String(), now)

	st := p.state["a"]
	if st == nil || st.vals[strategy.QueueDepthMetric] != 3 {
		t.Fatalf("state = %+v, want queue_depth 3", st)
	}
	if st.failures != 0 || !st.nextDue.Equal(now.Add(100*time.Millisecond)) {
		t.Fatalf("healthy state wrong: failures=%d nextDue=%v", st.failures, st.nextDue)
	}

	// pod dies: last good values stay, next attempt backs off exponentially.
	dead := now.Add(time.Second)
	p.scrape("a", "127.0.0.1:1", dead)
	st = p.state["a"]
	if st.vals[strategy.QueueDepthMetric] != 3 {
		t.Fatalf("last good values lost: %+v", st)
	}
	if st.failures != 1 || !st.nextDue.Equal(dead.Add(200*time.Millisecond)) {
		t.Fatalf("backoff state wrong: failures=%d nextDue=%v", st.failures, st.nextDue)
	}

	// repeated failures grow the backoff up to the cap (1s here).
	prev := dead
	for i := 2; i <= 8; i++ {
		at := prev.Add(time.Second)
		p.scrape("a", "127.0.0.1:1", at)
		st = p.state["a"]
		want := at.Add(100 * time.Millisecond << min(i, 6))
		if want.Sub(at) > p.maxBackoff {
			want = at.Add(p.maxBackoff)
		}
		if !st.nextDue.Equal(want) {
			t.Fatalf("iteration %d: nextDue = %v, want %v", i, st.nextDue, want)
		}
		prev = at
	}
}

// refreshLoop end-to-end (first coverage, issue #7): a fully wired informer
// (fake watch cache + real httptest engine at 127.0.0.1:<port>) must surface
// scraped metrics in Pods() without any direct scrape() call — the loop is the
// only writer of scrape state (platform/008 B ruling ②).
func TestInformerRefreshLoopScrapesPods(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		fmt.Fprint(w, "# TYPE nano_queue_depth gauge\nnano_queue_depth{engine=\"m\"} 7\n")
	}))
	defer engine.Close()
	port := engine.Listener.Addr().(*net.TCPAddr).Port

	cs := fake.NewSimpleClientset(readyPod("engine-a", "nano-model", "127.0.0.1", corev1.PodRunning))
	prov, err := NewInformerFor(context.Background(), cs, InformerOptions{Model: "nano-model", Port: port})
	if err != nil {
		t.Fatal(err)
	}
	pollUntil(t, func() bool {
		pods := prov.Pods()
		return len(pods) == 1 && pods[0].Metrics[strategy.QueueDepthMetric] == 7
	})
}

// Deleting the pod through the fake watch drives the REAL DeleteFunc handler:
// scrape state is pruned and the issue-#2 eviction hook fires with the IP
// snapshot. (The original version of this test deleted the state map by hand —
// it certified itself without ever invoking the handler, issue #7.)
func TestInformerDeleteFuncPrunesStateAndFiresHook(t *testing.T) {
	cs := fake.NewSimpleClientset(readyPod("engine-a", "nano-model", "10.0.0.1", corev1.PodRunning))
	prov, err := NewInformerFor(context.Background(), cs, InformerOptions{Model: "nano-model"})
	if err != nil {
		t.Fatal(err)
	}
	hook := make(chan [2]string, 1)
	prov.OnPodDelete(func(name, addr string) { hook <- [2]string{name, addr} })

	// seed scrape state as a prior successful scrape would have left it
	prov.mu.Lock()
	prov.state["engine-a"] = &podMetricState{vals: map[string]float64{strategy.QueueDepthMetric: 3}}
	prov.mu.Unlock()

	if err := cs.CoreV1().Pods("default").Delete(context.Background(), "engine-a", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	pollUntil(t, func() bool {
		prov.mu.Lock()
		defer prov.mu.Unlock()
		_, exists := prov.state["engine-a"]
		return !exists
	})
	select {
	case got := <-hook:
		if got[0] != "engine-a" || got[1] != "10.0.0.1:8001" {
			t.Fatalf("hook = (%q, %q), want (engine-a, 10.0.0.1:8001)", got[0], got[1])
		}
	case <-time.After(2 * time.Second):
		t.Fatal("OnPodDelete hook never fired on the DeleteFunc path")
	}
}
