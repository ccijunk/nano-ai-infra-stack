// Package gateway — HTTP orchestration, the Go port of gateway.py's
// create_app (T5 phase 2, semantics preserved; platform/006).
//
// Responsibilities (doc/topics/t5_nano_aibrix.md §1): receive C2 requests →
// route via a registered strategy (C2 H1) → forward to the chosen engine →
// pass responses and error bodies through UNCHANGED (C2 H2) → on connection
// failure or 503 engine_overloaded, fail over to the next pod (each pod
// tried at most once, strategy's choice first) → export gateway-own metrics
// (nano_gateway_routed_total{strategy,pod} counts every forward attempt;
// nano_gateway_no_upstream_total counts requests that found no ready pod —
// the scale-from-zero demand signal, platform/008 ruling ②). Per-pod series
// are EVICTED when a pod leaves the route table (issue #2: providers
// implementing pool.PodDeleteSource report exits → DeleteLabelValues), so
// the process registry stays bounded by ~live pods; the static provider's
// fixed addr set is naturally bounded.
//
// The gateway never validates or rewrites C2 payloads — engines own the
// contract (H4: request-scoped). Raw request bodies are forwarded byte-
// for-byte (the Python delivery re-serialized; raw is the more transparent
// form, platform/006).
package gateway

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"

	"nano-aibrix/internal/pool"
	"nano-aibrix/internal/strategy"
)

const (
	completionsPath = "/v1/completions"
	modelsPath      = "/v1/models"

	forwardTimeout = 30 * time.Second // completion forward (Python _FORWARD_TIMEOUT)

	// Issue #1: Client.Timeout alone is a whole-exchange budget — a black-holed
	// IP (SYN dropped: pod deleted, stale CNI route, node lost) burns the entire
	// 30s in the dial phase before failover can run, and a hung engine that
	// accepts TCP but never writes response bytes does the same. Decompose the
	// budget per phase (dial / response headers / total):
	//   - dial 2s: black hole fails fast → failover at ~2s instead of ~30s.
	//     Anchors: aibrix Envoy connect_timeout 6s (config/gateway/gateway.yaml:144,
	//     Envoy default 5s); in-cluster healthy connect is sub-ms (RTT-band ×1000
	//     margin) — fp cost under congestion is one extra attempt, fn cost is a
	//     30s hang per request, so bias toward fail-fast (asymmetric cost).
	//   - header 25s: catches the accept-but-never-respond failure mode.
	dialTimeout   = 2 * time.Second
	headerTimeout = 25 * time.Second
)

// forwardTransport phases the request budget: DefaultTransport's dialer is 30s
// (== the whole request budget) and ResponseHeaderTimeout is 0 (unlimited) —
// neither bounds the phase that actually hangs. Keep-alive pooling is default.
func forwardTransport() *http.Transport {
	return &http.Transport{
		DialContext:           (&net.Dialer{Timeout: dialTimeout, KeepAlive: 30 * time.Second}).DialContext,
		ResponseHeaderTimeout: headerTimeout,
	}
}

// Server wires a pod Provider + Strategy + self-metrics into HTTP handlers.
type Server struct {
	pool         pool.Provider
	strategy     strategy.Strategy
	strategyName string
	client       *http.Client

	reg        *prometheus.Registry
	routed     *prometheus.CounterVec
	failover   *prometheus.CounterVec
	noUpstream prometheus.Counter
}

// New builds a Server with its own Prometheus registry (Python-parity: one
// registry per app instance).
func New(engineAddrs []string, strategyName string) (*Server, error) {
	return NewWithRegistry(engineAddrs, strategyName, prometheus.NewRegistry())
}

// NewWithRegistry builds a Server over the static provider and an explicit
// registry (tests inject one).
func NewWithRegistry(engineAddrs []string, strategyName string, reg *prometheus.Registry) (*Server, error) {
	p, err := pool.NewStatic(engineAddrs)
	if err != nil {
		return nil, err
	}
	return NewWithPool(p, strategyName, reg)
}

// NewWithPool builds a Server over a caller-supplied Provider — the seam the
// phase-3 informer provider plugs into (§2.2 B ruling) and tests use to fake
// pool states the static provider cannot express (e.g. zero ready pods).
func NewWithPool(p pool.Provider, strategyName string, reg *prometheus.Registry) (*Server, error) {
	s, err := strategy.Build(strategyName)
	if err != nil {
		return nil, err
	}
	srv := &Server{
		pool:         p,
		strategy:     s,
		strategyName: strategyName,
		client:       &http.Client{Timeout: forwardTimeout, Transport: forwardTransport()},
		reg:          reg,
		routed: prometheus.NewCounterVec(prometheus.CounterOpts{
			// client_golang v1.24 exposition is WYSIWYG (no auto _total suffix);
			// the _total is written explicitly to keep the C2/B3 contract names
			// identical to the Python delivery's exposition.
			Name: "nano_gateway_routed_total",
			Help: "Forward attempts by strategy and target pod.",
		}, []string{"strategy", "pod"}),
		failover: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "nano_gateway_failover_total",
			Help: "Attempts that failed (connect error or 503) and moved to the next pod.",
		}, []string{"strategy", "pod"}),
		noUpstream: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "nano_gateway_no_upstream_total",
			Help: "Completions requests that found no ready pod and ended 502 gateway_unreachable (scale-from-zero demand signal, platform/008).",
		}),
	}
	reg.MustRegister(srv.routed, srv.failover, srv.noUpstream)
	// Issue #2: if the provider reports pod exits (informer), evict the pod's
	// routed/failover series on exit — DeleteLabelValues removes the time
	// series from the exposition and shrinks the in-process map (safe against
	// concurrent Inc per client_golang docs). Reused IPs re-create series with
	// correct attribution.
	if src, ok := p.(pool.PodDeleteSource); ok {
		src.OnPodDelete(func(_ string, addr string) {
			srv.routed.DeleteLabelValues(srv.strategyName, addr)
			srv.failover.DeleteLabelValues(srv.strategyName, addr)
		})
	}
	return srv, nil
}

// Handler returns the gateway's HTTP mux.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST "+completionsPath, s.handleCompletions)
	mux.HandleFunc("GET "+modelsPath, s.handleModels)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.Handle("GET /metrics", promhttp.HandlerFor(s.reg, promhttp.HandlerOpts{}))
	return mux
}

// routeOrder = strategy's choice first, then the remaining pods in snapshot
// order (Python-parity _route_order).
func (s *Server) routeOrder(model string, header http.Header) []strategy.PodView {
	pods := s.pool.Pods()
	chosen, err := s.strategy.Route(strategy.RouteRequest{
		RequestID: requestID(),
		Model:     model,
		Header:    header,
	}, pods)
	if err != nil {
		return nil // no ready pods → caller answers 502
	}
	order := []strategy.PodView{chosen}
	for _, p := range pods {
		if p.Addr != chosen.Addr {
			order = append(order, p)
		}
	}
	return order
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		writeError(w, http.StatusBadRequest, "Request body is not valid JSON.", "invalid_request_error", "", "")
		return
	}
	var payload any
	if json.Unmarshal(body, &payload) != nil {
		writeError(w, http.StatusBadRequest, "Request body is not valid JSON.", "invalid_request_error", "", "")
		return
	}
	obj, ok := payload.(map[string]any)
	if !ok {
		writeError(w, http.StatusBadRequest, "Request body must be a JSON object.", "invalid_request_error", "", "")
		return
	}

	// Python parity: model = str(body.get("model", "")); None → "" (fmt.Sprint
	// would print "<nil>", so the missing/None cases map to "" explicitly).
	model := ""
	if v, present := obj["model"]; present && v != nil {
		model = fmt.Sprint(v)
	}

	order := s.routeOrder(model, r.Header)
	if len(order) == 0 {
		// ErrNoReadyPod: no forward attempt happens (routed/failover stay
		// silent by design) — this counter is the only demand evidence for
		// the autoscaler's scale-from-zero rule (platform/008 ruling ②).
		s.noUpstream.Inc()
		// Distinct message: "All 0 engine(s) unreachable" would describe an
		// attempt that never happened — the pool was empty, not unreachable
		// (issue #7).
		writeError(w, http.StatusBadGateway, "No ready engine available.", "api_error", "", "gateway_unreachable")
		return
	}
	var lastStatus int
	var lastBody []byte
	var lastCT string
	for i, pod := range order {
		s.routed.WithLabelValues(s.strategyName, pod.Addr).Inc()
		upstream, err := s.client.Post("http://"+pod.Addr+completionsPath, "application/json", bytes.NewReader(body))
		if err != nil {
			s.failover.WithLabelValues(s.strategyName, pod.Addr).Inc()
			continue
		}
		respBody, readErr := io.ReadAll(upstream.Body)
		upstream.Body.Close()
		if readErr != nil {
			s.failover.WithLabelValues(s.strategyName, pod.Addr).Inc()
			continue
		}
		ct := upstream.Header.Get("Content-Type")
		if upstream.StatusCode == http.StatusServiceUnavailable && i < len(order)-1 {
			// engine_overloaded → try the next pod; remember this error for the
			// all-503 passthrough (C2 H2)
			s.failover.WithLabelValues(s.strategyName, pod.Addr).Inc()
			lastStatus, lastBody, lastCT = upstream.StatusCode, respBody, ct
			continue
		}
		passthrough(w, upstream.StatusCode, ct, respBody)
		return
	}
	if lastBody != nil {
		passthrough(w, lastStatus, lastCT, lastBody)
		return
	}
	writeError(w, http.StatusBadGateway,
		fmt.Sprintf("All %d engine(s) unreachable.", len(order)), "api_error", "", "gateway_unreachable")
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	for _, pod := range s.pool.Pods() {
		upstream, err := s.client.Get("http://" + pod.Addr + modelsPath)
		if err != nil {
			continue
		}
		body, readErr := io.ReadAll(upstream.Body)
		upstream.Body.Close()
		if readErr == nil && upstream.StatusCode == http.StatusOK {
			passthrough(w, http.StatusOK, upstream.Header.Get("Content-Type"), body)
			return
		}
	}
	writeError(w, http.StatusBadGateway, "No engine reachable for /v1/models.", "api_error", "", "gateway_unreachable")
}

func passthrough(w http.ResponseWriter, status int, contentType string, body []byte) {
	if contentType == "" {
		contentType = "application/json"
	}
	w.Header().Set("Content-Type", contentType)
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	body, _ := json.Marshal(v)
	passthrough(w, status, "application/json", body)
}

// writeError emits the C2 error envelope; empty param/code serialize as null
// (Python-parity with _error()).
func writeError(w http.ResponseWriter, status int, message, typ, param, code string) {
	body := map[string]any{
		"error": map[string]any{
			"message": message,
			"type":    typ,
			"param":   nullable(param),
			"code":    nullable(code),
		},
	}
	writeJSON(w, status, body)
}

func nullable(s string) any {
	if s == "" {
		return nil
	}
	return s
}

func requestID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:]) // 32 hex chars, Python uuid4().hex shape
}
