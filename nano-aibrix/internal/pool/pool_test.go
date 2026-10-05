package pool

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"nano-aibrix/internal/strategy"
)

func TestParseAddrs(t *testing.T) {
	addrs, err := ParseAddrs(" a:1 , b:2 ")
	if err != nil || len(addrs) != 2 || addrs[0] != "a:1" || addrs[1] != "b:2" {
		t.Fatalf("ParseAddrs = (%v, %v), want ([a:1 b:2], nil)", addrs, err)
	}
	if _, err := ParseAddrs(" , "); err == nil {
		t.Fatal("empty list must error")
	}
	if _, err := ParseAddrs(""); err == nil {
		t.Fatal("empty spec must error")
	}
}

// snapshot: a live pod's /metrics parses into Metrics; a dead pod still
// appears with empty metrics (never silently disappears).
func TestStaticPodsSnapshot(t *testing.T) {
	live := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/metrics" {
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte("# TYPE nano_queue_depth gauge\nnano_queue_depth{engine=\"live\"} 4\n"))
			return
		}
		http.NotFound(w, r)
	}))
	defer live.Close()

	deadAddr := "127.0.0.1:1" // nothing listens here
	p, err := NewStatic([]string{hostPort(live), deadAddr})
	if err != nil {
		t.Fatal(err)
	}
	pods := p.Pods()
	if len(pods) != 2 {
		t.Fatalf("pods = %d, want 2 (dead pod must stay visible)", len(pods))
	}
	var livePod, deadPod *strategy.PodView
	for i := range pods {
		switch pods[i].Addr {
		case hostPort(live):
			livePod = &pods[i]
		case deadAddr:
			deadPod = &pods[i]
		}
	}
	if livePod == nil || deadPod == nil {
		t.Fatalf("pod addrs missing: %+v", pods)
	}
	if got := livePod.Metrics["nano_queue_depth"]; got != 4 {
		t.Fatalf("live queue depth = %v, want 4", got)
	}
	if len(deadPod.Metrics) != 0 {
		t.Fatalf("dead pod must have empty metrics, got %v", deadPod.Metrics)
	}
	if !p.Ready() {
		t.Fatal("static provider is born ready")
	}
	if len(p.Addrs()) != 2 {
		t.Fatal("Addrs() must return the configured list")
	}
}

func TestNewStaticEmpty(t *testing.T) {
	if _, err := NewStatic(nil); err == nil {
		t.Fatal("empty addr list must error (Python-parity)")
	}
}

func hostPort(ts *httptest.Server) string {
	return ts.Listener.Addr().String()
}
