// V7–V9 — gateway HTTP orchestration e2e over httptest stub engines.
// Assertions mirror tests/test_gateway.py B1–B5 (platform/002); the stub
// engine speaks the same response shapes as src/nano_aibrix/mock_engine.py.
package gateway

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/prometheus/client_golang/prometheus"

	"nano-aibrix/internal/metrics"
	"nano-aibrix/internal/pool"
	"nano-aibrix/internal/strategy"
)

// ---- stub engine -------------------------------------------------------

type stubEngine struct {
	overload   bool
	queueDepth float64
	seq        atomic.Int64
}

func (e *stubEngine) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch {
	case r.Method == http.MethodPost && r.URL.Path == "/v1/completions":
		var req map[string]any
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &req)
		if e.overload {
			writeStub(w, 503, map[string]any{"error": map[string]any{
				"message": "Engine is overloaded (queue limit reached).",
				"type":    "engine_overloaded", "param": nil, "code": "engine_overloaded",
			}})
			return
		}
		prompt, _ := req["prompt"].(string)
		maxTokens := 16
		if v, ok := req["max_tokens"].(float64); ok {
			maxTokens = int(v)
		}
		text := alphabet(prompt, maxTokens)
		n := e.seq.Add(1)
		writeStub(w, 200, map[string]any{
			"id": fmt.Sprintf("cmpl-stub-%d", n), "object": "text_completion",
			"created": 1, "model": req["model"],
			"choices": []any{map[string]any{"index": 0, "text": text, "finish_reason": "length"}},
			"usage": map[string]any{
				"prompt_tokens": len(prompt), "completion_tokens": maxTokens,
				"total_tokens": len(prompt) + maxTokens,
			},
		})
	case r.Method == http.MethodGet && r.URL.Path == "/metrics":
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		fmt.Fprintf(w, "# TYPE nano_queue_depth gauge\nnano_queue_depth{engine=\"stub\"} %v\n", e.queueDepth)
	case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
		writeStub(w, 200, map[string]any{
			"object": "list",
			"data":   []any{map[string]any{"id": "nano-model", "object": "model", "created": 1, "owned_by": "nano-ai-infra-stack"}},
		})
	default:
		http.NotFound(w, r)
	}
}

// alphabet mirrors the Python mock: deterministic alphabet text, but the
// gateway must pass responses through untouched, so exact content only
// matters for the passthrough assertion.
func alphabet(prompt string, n int) string {
	var b strings.Builder
	for i := 0; i < n; i++ {
		b.WriteByte(byte('a' + (i+len(prompt))%26))
	}
	return b.String()
}

func writeStub(w http.ResponseWriter, status int, v any) {
	body, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

// ---- harness -----------------------------------------------------------

type engineCluster struct {
	servers []*httptest.Server
	addrs   []string
}

func spawnEngines(t *testing.T, specs ...*stubEngine) *engineCluster {
	t.Helper()
	c := &engineCluster{}
	for _, e := range specs {
		if e == nil {
			e = &stubEngine{} // nil spec = healthy default engine
		}
		ts := httptest.NewServer(e)
		c.servers = append(c.servers, ts)
		c.addrs = append(c.addrs, strings.TrimPrefix(ts.URL, "http://"))
	}
	t.Cleanup(func() {
		for _, ts := range c.servers {
			ts.Close()
		}
	})
	return c
}

func newGateway(t *testing.T, addrs []string, strategy string) (*Server, *httptest.Server) {
	t.Helper()
	srv, err := New(addrs, strategy)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return srv, ts
}

func post(ts *httptest.Server, body string, header map[string]string) *http.Response {
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range header {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		panic(err)
	}
	return resp
}

func body(resp *http.Response) []byte {
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return b
}

// routedCounts parses the gateway's own /metrics with the phase-1 parser
// (B3 parity) and returns per-pod counter values for one counter family.
func routedCounts(t *testing.T, ts *httptest.Server, family string) map[string]float64 {
	t.Helper()
	resp, err := http.Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	text, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	snap := metrics.Parse(string(text))
	samples, ok := snap[family]
	if !ok {
		t.Fatalf("gateway /metrics missing family %s", family)
	}
	out := map[string]float64{}
	for _, s := range samples {
		pod, _ := s.Get("pod")
		out[pod] += s.Value
	}
	return out
}

func assertRouted(t *testing.T, ts *httptest.Server, family string, want map[string]float64) {
	t.Helper()
	// CounterVec series materialize on the first .Inc() (Python client parity),
	// so a never-touched pod contributes no sample — drop zero expectations.
	filtered := map[string]float64{}
	for pod, v := range want {
		if v != 0 {
			filtered[pod] = v
		}
	}
	// Exact per-pod mapping, not sorted values: a value-sorted comparison lets
	// a permuted distribution pass ({2,1} ≍ {1,2}) and hides which pod the
	// strategy actually picked (issue #7).
	got := routedCounts(t, ts, family)
	if len(got) != len(filtered) {
		t.Fatalf("%s = %v, want %v", family, got, filtered)
	}
	for pod, v := range filtered {
		if got[pod] != v {
			t.Fatalf("%s[%s] = %v, want %v (full map %v)", family, pod, got[pod], v, got)
		}
	}
}

// ---- V7 (B1) -----------------------------------------------------------

// forward passthrough + round_robin spread: 3 posts over 2 pods → [1, 2].
func TestV7ForwardAndSpread(t *testing.T) {
	c := spawnEngines(t, nil, nil)
	_, gw := newGateway(t, c.addrs, "round_robin")

	resp := post(gw, `{"model":"nano-model","prompt":"abc","max_tokens":4}`, nil)
	respBody := body(resp)
	if resp.StatusCode != 200 {
		t.Fatalf("status = %d, body %s", resp.StatusCode, respBody)
	}
	var cmpl map[string]any
	if json.Unmarshal(respBody, &cmpl) != nil {
		t.Fatalf("body not JSON: %s", respBody)
	}
	id, _ := cmpl["id"].(string)
	if !strings.HasPrefix(id, "cmpl-") {
		t.Fatalf("id = %q, want cmpl- prefix", id)
	}
	if cmpl["model"] != "nano-model" {
		t.Fatalf("model = %v, want nano-model (passthrough)", cmpl["model"])
	}
	usage := cmpl["usage"].(map[string]any)
	if usage["total_tokens"] != usage["prompt_tokens"].(float64)+usage["completion_tokens"].(float64) {
		t.Fatalf("usage mismatch: %v", usage)
	}

	post(gw, `{"model":"nano-model","prompt":"a"}`, nil)
	post(gw, `{"model":"nano-model","prompt":"b"}`, nil)
	assertRouted(t, gw, "nano_gateway_routed_total", map[string]float64{c.addrs[0]: 2, c.addrs[1]: 1})
}

// ---- V8 (B2) -----------------------------------------------------------

// strategy's first choice 503 → next pod answers; counters record the attempt.
func TestV8FailoverOn503(t *testing.T) {
	overloaded := &stubEngine{overload: true}
	healthy := &stubEngine{}
	c := spawnEngines(t, overloaded, healthy)
	_, gw := newGateway(t, c.addrs, "round_robin")

	resp := post(gw, `{"model":"nano-model","prompt":"hi"}`, nil)
	if resp.StatusCode != 200 {
		t.Fatalf("failover must reach the healthy pod, status %d", resp.StatusCode)
	}
	body(resp)
	assertRouted(t, gw, "nano_gateway_routed_total", map[string]float64{c.addrs[0]: 1, c.addrs[1]: 1})
	assertRouted(t, gw, "nano_gateway_failover_total", map[string]float64{c.addrs[0]: 1})
}

// all pods overloaded → the LAST engine error passes through untouched (C2 H2).
func TestV8AllOverloadedPassthrough(t *testing.T) {
	c := spawnEngines(t, &stubEngine{overload: true}, &stubEngine{overload: true})
	_, gw := newGateway(t, c.addrs, "round_robin")

	resp := post(gw, `{"prompt":"hi"}`, nil)
	b := body(resp)
	if resp.StatusCode != 503 {
		t.Fatalf("status = %d, body %s", resp.StatusCode, b)
	}
	var e struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	_ = json.Unmarshal(b, &e)
	if e.Error.Code != "engine_overloaded" {
		t.Fatalf("code = %q, want engine_overloaded (untouched passthrough)", e.Error.Code)
	}
}

// all pods unreachable → 502 gateway_unreachable.
func TestV8AllUnreachable502(t *testing.T) {
	_, gw := newGateway(t, []string{"127.0.0.1:1", "127.0.0.1:2"}, "round_robin")
	resp := post(gw, `{"model":"nano-model","prompt":"hi"}`, nil)
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 502 {
		t.Fatalf("status = %d, body %s", resp.StatusCode, b)
	}
	var e struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	_ = json.Unmarshal(b, &e)
	if e.Error.Code != "gateway_unreachable" {
		t.Fatalf("code = %q, want gateway_unreachable", e.Error.Code)
	}
}

// invalid JSON body → 400 (gateway never forwards garbage).
func TestV8InvalidBody400(t *testing.T) {
	c := spawnEngines(t, nil, nil)
	_, gw := newGateway(t, c.addrs, "round_robin")
	resp := post(gw, `{not-json`, nil)
	defer resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
}

// ---- V9 (B4/B5/B3) -----------------------------------------------------

// least_queue routes by canned nano_queue_depth.
func TestV9LeastQueue(t *testing.T) {
	hi := &stubEngine{queueDepth: 5}
	lo := &stubEngine{queueDepth: 0}
	c := spawnEngines(t, hi, lo)
	_, gw := newGateway(t, c.addrs, "least_queue")

	resp := post(gw, `{"model":"nano-model","prompt":"hi"}`, nil)
	if resp.StatusCode != 200 {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	body(resp)
	assertRouted(t, gw, "nano_gateway_routed_total", map[string]float64{c.addrs[0]: 0, c.addrs[1]: 1})
}

// session_affinity e2e: same x-aibrix-session-key → same pod, zero spill.
func TestV9SessionAffinity(t *testing.T) {
	c := spawnEngines(t, nil, nil)
	_, gw := newGateway(t, c.addrs, "session_affinity")
	for i := 0; i < 3; i++ {
		resp := post(gw, `{"model":"nano-model","prompt":"s"}`, map[string]string{"x-aibrix-session-key": "user-42"})
		if resp.StatusCode != 200 {
			t.Fatalf("post %d: status %d", i, resp.StatusCode)
		}
		body(resp)
	}
	assertRouted(t, gw, "nano_gateway_routed_total", map[string]float64{c.addrs[0]: 3, c.addrs[1]: 0})
}

// health + models passthrough (B3) + gateway self-metrics parse back.
func TestV9HealthAndModels(t *testing.T) {
	c := spawnEngines(t, nil, nil)
	_, gw := newGateway(t, c.addrs, "round_robin")

	resp, err := http.Get(gw.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	b := body(resp)
	if resp.StatusCode != 200 || !strings.Contains(string(b), `"ok"`) {
		t.Fatalf("health = (%d, %s)", resp.StatusCode, b)
	}

	resp, err = http.Get(gw.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	b = body(resp)
	if resp.StatusCode != 200 || !strings.Contains(string(b), `"list"`) {
		t.Fatalf("models = (%d, %s)", resp.StatusCode, b)
	}

	// one forward so the counter children exist (client_golang only emits a
	// family once it has samples), then B3 parity: the phase-1 parser must
	// read the gateway's own exposition — including the _total suffix.
	resp = post(gw, `{"model":"nano-model","prompt":"m"}`, nil)
	if resp.StatusCode != 200 {
		t.Fatalf("forward = %d", resp.StatusCode)
	}
	body(resp)
	// no failover happened in this test → the failover family has zero series
	// and is legitimately absent from the exposition (lazy materialization);
	// only the routed family must be present and parse back.
	snap := metrics.Parse(string(routedCountsRaw(t, gw)))
	if _, ok := snap["nano_gateway_routed_total"]; !ok {
		t.Fatalf("gateway exposition missing nano_gateway_routed_total: %v", snap)
	}
}

func routedCountsRaw(t *testing.T, ts *httptest.Server) string {
	t.Helper()
	resp, err := http.Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return string(b)
}

// ---- platform/008 ② — no-upstream demand signal ------------------------

// fakePool is a Provider stub for pool states the static provider cannot
// express (zero ready pods — the scale-from-zero state).
type fakePool struct {
	pods []strategy.PodView
}

func (f *fakePool) Pods() []strategy.PodView { return f.pods }
func (f *fakePool) Ready() bool              { return true }

func newGatewayWithPool(t *testing.T, p pool.Provider, strategyName string) (*Server, *httptest.Server) {
	t.Helper()
	srv, err := NewWithPool(p, strategyName, prometheus.NewRegistry())
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return srv, ts
}

// zero ready pods → 502 gateway_unreachable + no_upstream fires; routed and
// failover stay absent (no forward attempt happened — exactly why they cannot
// serve as the demand signal, platform/008 ruling ②).
func TestNoUpstreamCounter(t *testing.T) {
	_, gw := newGatewayWithPool(t, &fakePool{}, "round_robin")

	resp := post(gw, `{"model":"nano-model","prompt":"hi"}`, nil)
	b := body(resp)
	if resp.StatusCode != 502 {
		t.Fatalf("status = %d, body %s", resp.StatusCode, b)
	}
	var e struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	_ = json.Unmarshal(b, &e)
	if e.Error.Code != "gateway_unreachable" {
		t.Fatalf("code = %q, want gateway_unreachable", e.Error.Code)
	}
	// issue #7: the empty-pool path must not borrow the all-attempts-failed
	// message ("All 0 engine(s) unreachable") — no attempt ever happened.
	if e.Error.Message != "No ready engine available." {
		t.Fatalf("message = %q, want the no-ready-pod wording", e.Error.Message)
	}

	snap := metrics.Parse(string(routedCountsRaw(t, gw)))
	up, ok := snap["nano_gateway_no_upstream_total"]
	if !ok || len(up) != 1 || up[0].Value != 1 {
		t.Fatalf("nano_gateway_no_upstream_total = %v, want one sample with value 1", up)
	}
	if _, ok := snap["nano_gateway_routed_total"]; ok {
		t.Fatal("routed family must stay absent on the no-ready-pod path (lazy materialization)")
	}
	if _, ok := snap["nano_gateway_failover_total"]; ok {
		t.Fatal("failover family must stay absent on the no-ready-pod path")
	}
}

// a served request must not touch no_upstream. Unlike CounterVec children, a
// plain counter is born at 0 and always present in the exposition — the
// autoscaler's rate()>0 query gets a constant-zero series instead of having
// to handle absent() (platform/008 ruling ②).
func TestNoUpstreamUntouchedOnSuccess(t *testing.T) {
	c := spawnEngines(t, nil)
	_, gw := newGateway(t, c.addrs, "round_robin")

	resp := post(gw, `{"model":"nano-model","prompt":"hi"}`, nil)
	if resp.StatusCode != 200 {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	body(resp)

	snap := metrics.Parse(string(routedCountsRaw(t, gw)))
	up, ok := snap["nano_gateway_no_upstream_total"]
	if !ok || len(up) != 1 || up[0].Value != 0 {
		t.Fatalf("nano_gateway_no_upstream_total = %v, want one series at 0", up)
	}
}
