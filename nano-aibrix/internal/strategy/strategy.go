// Package strategy — routing strategies: the Go port of src/nano_aibrix/router.py
// (T5 phase 1, semantics preserved verbatim; platform/006).
//
// Source mapping (production reference, read-only):
//   - Strategy registry pattern, Register() inside init(), one file per algorithm:
//     repos/aibrix pkg/plugins/gateway/algorithms/simple_session_affinity.go:38-46
//   - Rendezvous hashing (HRW) with two-stage mixing + addr tie-break:
//     simple_session_affinity.go:106-144
//   - Session header names: repos/aibrix pkg/constants/gateway.go:21,25
//     x-session-id         = server-issued backend addr (base64), client echoes it back
//     x-aibrix-session-key = caller-owned opaque key, gateway stays stateless
package strategy

import (
	"errors"
	"fmt"
	"net/http"
	"sync"
)

// PodView is the gateway-side snapshot of one engine pod.
type PodView struct {
	Name    string             // pod name (log / metrics label)
	Addr    string             // "host:port" forwarding target
	Metrics map[string]float64 // latest /metrics scrape (e.g. nano_queue_depth)
}

// RouteRequest carries per-request routing inputs.
type RouteRequest struct {
	RequestID string
	Model     string
	Header    http.Header
}

// ErrNoReadyPod is returned by every strategy on an empty pod list.
var ErrNoReadyPod = errors.New("no ready pods")

// Strategy is the C2 H1 hook: Route(request, pods) -> pod.
// One instance per gateway process.
type Strategy interface {
	Name() string
	Route(req RouteRequest, pods []PodView) (PodView, error)
}

const (
	HeaderSessionID  = "x-session-id"
	HeaderSessionKey = "x-aibrix-session-key"

	QueueDepthMetric = "nano_queue_depth"
	KVUtilMetric     = "nano_kv_cache_utilization"

	// Issue #35: pods at or above KVWatermark risk preemption recomputation;
	// least_queue adds KVPenalty so near-cliff pods yield to healthy pods.
	KVWatermark = 0.85
	KVPenalty   = 1000.0
)

var (
	mu       sync.RWMutex
	registry = map[string]func() Strategy{}
)

// Register adds a strategy factory; duplicate names are an error
// (same discipline as the C3 component registry).
func Register(name string, f func() Strategy) error {
	mu.Lock()
	defer mu.Unlock()
	if _, dup := registry[name]; dup {
		return fmt.Errorf("routing strategy already registered: %s", name)
	}
	registry[name] = f
	return nil
}

// Build instantiates a strategy by name; unknown names are an error.
func Build(name string) (Strategy, error) {
	mu.RLock()
	f, ok := registry[name]
	mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown routing strategy: %s", name)
	}
	return f(), nil
}
