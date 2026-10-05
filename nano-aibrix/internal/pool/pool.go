// Package pool — engine pod state source, the Go port of gateway.py's
// EnginePool (T5 phase 2, semantics preserved; platform/006).
//
// Static provider: fixed addr list + on-demand /metrics snapshot. Phase 3
// chunk 2 replaces this with a client-go informer provider (root/022 ruling ②,
// PLAN L162); the Provider.Pods() → []strategy.PodView shape stays, so
// strategies are unaffected. C7 §3 red line: polling must never disguise
// itself as an informer — the static provider is declared as such.
package pool

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"nano-aibrix/internal/metrics"
	"nano-aibrix/internal/strategy"
)

const snapshotTimeout = 1 * time.Second // per-pod /metrics scrape (Python _SNAPSHOT_TIMEOUT)

// Provider abstracts the pod state source.
type Provider interface {
	Pods() []strategy.PodView // current pod view (snapshot semantics)
	Ready() bool              // informer provider: WaitForCacheSync result; static: always true
}

// Static is the phase-2 provider: fixed addrs + on-demand scrape.
type Static struct {
	addrs  []string
	client *http.Client
}

// ParseAddrs parses a comma-separated engine addr list.
func ParseAddrs(spec string) ([]string, error) {
	var addrs []string
	for _, a := range strings.Split(spec, ",") {
		if a = strings.TrimSpace(a); a != "" {
			addrs = append(addrs, a)
		}
	}
	if len(addrs) == 0 {
		return nil, fmt.Errorf("empty engine list: %q", spec)
	}
	return addrs, nil
}

// NewStatic builds a Static provider; at least one addr is required
// (Python-parity: EnginePool raised on an empty list).
func NewStatic(addrs []string) (*Static, error) {
	if len(addrs) == 0 {
		return nil, errors.New("EnginePool needs at least one engine addr")
	}
	return &Static{addrs: slices.Clone(addrs), client: &http.Client{Timeout: snapshotTimeout}}, nil
}

// Addrs returns a copy of the configured addrs.
func (s *Static) Addrs() []string { return slices.Clone(s.addrs) }

// Ready reports cache readiness; the static provider is born ready.
func (s *Static) Ready() bool { return true }

// Pods snapshots every addr. An unreachable pod still appears with empty
// metrics — routing degrades to addr-ordered tie-breaks instead of the pod
// disappearing silently (Python-parity contract).
func (s *Static) Pods() []strategy.PodView {
	pods := make([]strategy.PodView, 0, len(s.addrs))
	for _, addr := range s.addrs {
		vals := map[string]float64{}
		if resp, err := s.client.Get("http://" + addr + "/metrics"); err == nil {
			body, readErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			if readErr == nil && resp.StatusCode == http.StatusOK {
				for name, samples := range metrics.Parse(string(body)) {
					if len(samples) > 0 {
						vals[name] = samples[0].Value // Python: first value per family
					}
				}
			}
		}
		pods = append(pods, strategy.PodView{Name: addr, Addr: addr, Metrics: vals})
	}
	return pods
}
