// V7–V9 — gateway HTTP orchestration e2e over httptest stub engines.
// Assertions mirror tests/test_gateway.py B1–B5 (platform/002); the stub
// engine speaks the same response shapes as src/nano_aibrix/mock_engine.py.
package gateway

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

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

// ---- C2 v1.3 · SSE streaming, idle timeout, abort propagation -----------

func newGatewayWithOptions(t *testing.T, addrs []string, strategyName string, opts Options) (*Server, *httptest.Server) {
	t.Helper()
	pods := make([]strategy.PodView, len(addrs))
	for i, a := range addrs {
		pods[i] = strategy.PodView{Name: a, Addr: a}
	}
	srv, err := NewWithOptions(&fakePool{pods: pods}, strategyName, prometheus.NewRegistry(), opts)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return srv, ts
}

func TestSSEStreamingNoBufferAndLongDuration(t *testing.T) {
	// Upstream emits frame 1, then waits on releaseFrame2 while also sleeping
	// 70ms total (> StreamIdleTimeout 60ms) across frames: proves both zero
	// buffering (frame 1 arrives before frame 2 is even sent) and per-frame
	// idle timer reset.
	releaseFrame2 := make(chan struct{})
	sseSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		fl := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"a\",\"finish_reason\":null}]}\n\n")
		fl.Flush()
		<-releaseFrame2
		time.Sleep(35 * time.Millisecond)
		fmt.Fprint(w, "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"b\",\"finish_reason\":\"length\"}]}\n\n")
		fl.Flush()
		time.Sleep(35 * time.Millisecond)
		fmt.Fprint(w, "data: [DONE]\n\n")
		fl.Flush()
	}))
	t.Cleanup(sseSrv.Close)

	addr := strings.TrimPrefix(sseSrv.URL, "http://")
	_, gw := newGatewayWithOptions(t, []string{addr}, "round_robin", Options{StreamIdleTimeout: 60 * time.Millisecond})

	resp, err := http.Post(gw.URL+"/v1/completions", "application/json",
		strings.NewReader(`{"model":"nano-model","prompt":"hi","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("status=%d ct=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}

	br := bufio.NewReader(resp.Body)
	firstLine, err := br.ReadString('\n')
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(firstLine, `"text":"a"`) {
		t.Fatalf("unexpected first line: %q", firstLine)
	}

	// While stream is still open (before frame 2 is released), active_streams must be 1.
	snap := metrics.Parse(routedCountsRaw(t, gw))
	if got := snap["nano_gateway_active_streams"][0].Value; got != 1 {
		t.Fatalf("nano_gateway_active_streams while open = %v, want 1", got)
	}

	close(releaseFrame2)
	rest, err := io.ReadAll(br)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rest), "data: [DONE]") {
		t.Fatalf("stream truncated before [DONE]: %q", string(rest))
	}
	// After stream closes, gauge returns to 0.
	snapAfter := metrics.Parse(routedCountsRaw(t, gw))
	if got := snapAfter["nano_gateway_active_streams"][0].Value; got != 0 {
		t.Fatalf("nano_gateway_active_streams after close = %v, want 0", got)
	}
}

func TestSSEIdleTimeoutKillsStalledUpstream(t *testing.T) {
	stalled := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"id\":\"cmpl-1\"}\n\n")
		fl.Flush()
		<-r.Context().Done()
	}))
	t.Cleanup(stalled.Close)

	addr := strings.TrimPrefix(stalled.URL, "http://")
	_, gw := newGatewayWithOptions(t, []string{addr}, "round_robin", Options{StreamIdleTimeout: 60 * time.Millisecond})

	t0 := time.Now()
	resp, err := http.Post(gw.URL+"/v1/completions", "application/json",
		strings.NewReader(`{"model":"nano-model","prompt":"hi","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, _ = io.ReadAll(resp.Body)
	elapsed := time.Since(t0)
	if elapsed > 500*time.Millisecond {
		t.Fatalf("stalled stream took %v, expected idle timeout ~60ms", elapsed)
	}
}

func TestSSEClientDisconnectPropagatesToUpstream(t *testing.T) {
	upstreamCancelled := make(chan struct{}, 1)
	sseSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"chunk\":1}\n\n")
		fl.Flush()
		<-r.Context().Done()
		select {
		case upstreamCancelled <- struct{}{}:
		default:
		}
	}))
	t.Cleanup(sseSrv.Close)

	addr := strings.TrimPrefix(sseSrv.URL, "http://")
	_, gw := newGatewayWithOptions(t, []string{addr}, "round_robin", Options{StreamIdleTimeout: 5 * time.Second})

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gw.URL+"/v1/completions",
		strings.NewReader(`{"model":"nano-model","prompt":"hi","stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	br := bufio.NewReader(resp.Body)
	if _, err := br.ReadString('\n'); err != nil {
		t.Fatal(err)
	}
	cancel()
	resp.Body.Close()

	select {
	case <-upstreamCancelled:
	case <-time.After(1 * time.Second):
		t.Fatal("upstream did not observe client disconnect")
	}
}

func TestSSEPreStream503Failover(t *testing.T) {
	busy := &stubEngine{overload: true}
	healthySSE := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/metrics":
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			fmt.Fprint(w, "# TYPE nano_queue_depth gauge\nnano_queue_depth{engine=\"stub\"} 0\n")
		case "/v1/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"ok\":true}\n\ndata: [DONE]\n\n")
		}
	}))
	t.Cleanup(healthySSE.Close)
	busySrv := httptest.NewServer(busy)
	t.Cleanup(busySrv.Close)

	addrs := []string{strings.TrimPrefix(busySrv.URL, "http://"), strings.TrimPrefix(healthySSE.URL, "http://")}
	_, gw := newGateway(t, addrs, "round_robin")

	resp := post(gw, `{"model":"nano-model","prompt":"hi","stream":true}`, nil)
	b := body(resp)
	if resp.StatusCode != 200 || !strings.Contains(string(b), "data: [DONE]") {
		t.Fatalf("failover SSE failed: status=%d body=%q", resp.StatusCode, string(b))
	}
}

func TestGatewayPrefixRoutingMetrics(t *testing.T) {
	shared := strings.Repeat("x", strategy.PrefixBlockSize)
	p := &fakePool{pods: []strategy.PodView{
		{Name: "p1", Addr: "", Metrics: map[string]float64{strategy.QueueDepthMetric: 0, strategy.KVUtilMetric: 0.1}},
		{Name: "p2", Addr: "", Metrics: map[string]float64{strategy.QueueDepthMetric: 1, strategy.KVUtilMetric: 0.1}},
	}}
	c := spawnEngines(t, nil, nil)
	p.pods[0].Addr = c.addrs[0]
	p.pods[1].Addr = c.addrs[1]

	srv, err := NewWithPool(p, "prefix_aware", prometheus.NewRegistry())
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	// 1) miss on p1
	body(post(ts, fmt.Sprintf(`{"model":"nano-model","prompt":%q}`, shared+"1"), nil))
	// 2) hit on p1
	body(post(ts, fmt.Sprintf(`{"model":"nano-model","prompt":%q}`, shared+"2"), nil))
	// 3) skew triggers fallback to p2
	p.pods[0].Metrics[strategy.QueueDepthMetric] = 5
	p.pods[1].Metrics[strategy.QueueDepthMetric] = 0
	body(post(ts, fmt.Sprintf(`{"model":"nano-model","prompt":%q}`, shared+"3"), nil))

	snap := metrics.Parse(routedCountsRaw(t, ts))
	got := map[string]float64{}
	for _, s := range snap["nano_gateway_prefix_routing_total"] {
		if outcome, ok := s.Get("outcome"); ok {
			got[outcome] = s.Value
		}
	}
	if got["miss"] != 1 || got["hit"] != 1 || got["fallback"] != 1 {
		t.Fatalf("prefix_routing_total = %v, want miss=1 hit=1 fallback=1", got)
	}
}
