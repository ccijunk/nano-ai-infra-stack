// Prometheus adapter tests against an httptest server speaking the
// /api/v1/query wire shape — LV1-a compatible (no kube-prometheus-stack).
package autoscaler

import (
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// newPromStub answers every query with the given result JSON and records the
// query strings it received (client_golang v1.24 sends /api/v1/query as
// POST form: query=...&time=...; FormValue reads both shapes).
func newPromStub(t *testing.T, result string) (*httptest.Server, *[]string) {
	t.Helper()
	var queries []string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/v1/query" {
			queries = append(queries, r.FormValue("query"))
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":` + result + `}}`))
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(ts.Close)
	return ts, &queries
}

func TestPromSourceSnapshot(t *testing.T) {
	ts, queries := newPromStub(t,
		`[{"metric":{"model":"nano-model"},"value":[1750000000,"3.5"]}]`)
	src, err := NewPromSource(ts.URL, "nano-model")
	if err != nil {
		t.Fatal(err)
	}
	snap, err := src.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	// both queries answered 3.5; the first is the queue signal
	if snap.QueueDepth != 3.5 {
		t.Fatalf("queue = %v, want 3.5", snap.QueueDepth)
	}
	// four queries: instant ×2 (panic track) + avg_over_time subquery ×2
	// (stable track, default window 180s → "3m").
	if len(*queries) != 4 ||
		(*queries)[0] != `max(nano_queue_depth{model="nano-model"})` ||
		(*queries)[1] != `max(nano_kv_cache_utilization{model="nano-model"})` ||
		(*queries)[2] != `avg_over_time((max(nano_queue_depth{model="nano-model"})[3m:]))` ||
		(*queries)[3] != `avg_over_time((max(nano_kv_cache_utilization{model="nano-model"})[3m:]))` {
		t.Fatalf("queries = %v", *queries)
	}
}

// empty vector = 0 (no pods reporting → to-zero regime; demand floor is the
// separate gate). NaN reads as 0 too — a broken series is a gap.
func TestPromSourceEmptyAndNaN(t *testing.T) {
	ts, _ := newPromStub(t, `[]`)
	src, err := NewPromSource(ts.URL, "nano-model")
	if err != nil {
		t.Fatal(err)
	}
	snap, err := src.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if snap.QueueDepth != 0 || snap.KVUtilization != 0 {
		t.Fatalf("snapshot = %+v, want zeros", snap)
	}

	// NaN reads as 0 too — a broken series is a gap. The broken sample must be
	// the FIRST vector element (query() reads vec[0]): an empty leading sample
	// `{"},{"value":...,"NaN"}]` returns 0 before the NaN gate is ever reached
	// and proves nothing (issue #7).
	ts2, _ := newPromStub(t, `[{"metric":{"model":"nano-model"},"value":[1750000000,"NaN"]}]`)
	src2, err := NewPromSource(ts2.URL, "nano-model")
	if err != nil {
		t.Fatal(err)
	}
	snap2, err := src2.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if snap2.QueueDepth != 0 {
		t.Fatalf("NaN snapshot = %+v, want zeros", snap2)
	}

	// +Inf takes the same gate (IsNaN || IsInf).
	ts3, _ := newPromStub(t, `[{"metric":{"model":"nano-model"},"value":[1750000000,"+Inf"]}]`)
	src3, err := NewPromSource(ts3.URL, "nano-model")
	if err != nil {
		t.Fatal(err)
	}
	snap3, err := src3.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if snap3.KVUtilization != 0 {
		t.Fatalf("+Inf snapshot = %+v, want zeros", snap3)
	}
}

func TestPromSourceServerError(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer ts.Close()
	src, err := NewPromSource(ts.URL, "m")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := src.Snapshot(); err == nil {
		t.Fatal("want error from prometheus 500")
	}
}

func TestPromDemand(t *testing.T) {
	// non-empty vector = demand witnessed
	ts, _ := newPromStub(t, `[{"value":[1750000000,"1"]}]`)
	demand, err := PromDemand(ts.URL, 2*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	got, err := demand()
	if err != nil || !got {
		t.Fatalf("demand = (%v, %v), want (true, nil)", got, err)
	}

	// empty vector = silent gateway (counter present at 0 → increase 0 → no
	// series passes `> 0`)
	ts2, _ := newPromStub(t, `[]`)
	demand2, err := PromDemand(ts2.URL, 2*time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	got2, err := demand2()
	if err != nil || got2 {
		t.Fatalf("demand = (%v, %v), want (false, nil)", got2, err)
	}
}

func TestPromActiveGuard(t *testing.T) {
	ts, queries := newPromStub(t, `[{"value":[1750000000,"2"]}]`)
	guard, err := PromActiveGuard(ts.URL, "nano-model")
	if err != nil {
		t.Fatal(err)
	}
	active, err := guard()
	if err != nil || !active {
		t.Fatalf("guard = (%v, %v), want (true, nil)", active, err)
	}
	if len(*queries) != 1 || (*queries)[0] != `max(nano_running_batch{model="nano-model"})` {
		t.Fatalf("queries = %v", *queries)
	}

	ts2, queries2 := newPromStub(t, `[]`)
	guard2, err := PromActiveGuard(ts2.URL, "nano-model")
	if err != nil {
		t.Fatal(err)
	}
	active2, err := guard2()
	if err != nil || active2 {
		t.Fatalf("guard2 = (%v, %v), want (false, nil)", active2, err)
	}
	if len(*queries2) != 2 || (*queries2)[1] != `sum(nano_gateway_active_streams)` {
		t.Fatalf("queries2 = %v", *queries2)
	}
}
