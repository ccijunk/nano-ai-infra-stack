// Prometheus adapters — the autoscaler's metrics input (§2.3: 指标源 =
// kube-prometheus-stack 查询, client_golang/api; §2.2: the gateway
// no_upstream counter is consumed through Prometheus too — the gateway emits,
// Prometheus relays, the autoscaler queries; no direct gateway dependency).
//
// Aggregation across pods = max in PromQL (§2.2 ruling ⑤: per-pod target
// semantics; avg would hide the hot pod).
package autoscaler

import (
	"context"
	"fmt"
	"math"
	"time"

	promapi "github.com/prometheus/client_golang/api"
	promv1 "github.com/prometheus/client_golang/api/prometheus/v1"
	"github.com/prometheus/common/model"
)

// PromSource implements MetricsSource with vector queries: two instant (the
// panic track — the shortest observable window at 5s scrape) + two
// avg_over_time subqueries (the stable track, §2.4).
type PromSource struct {
	api          promv1.API
	model        string
	stableWindow time.Duration
}

// DefaultStableWindow — aibrix metrics.DefaultStableWindowDuration
// (pkg/controller/podautoscaler/metrics/client.go:28).
const DefaultStableWindow = 180 * time.Second

// NewPromSource points the source at a Prometheus server for one model's
// series (engine metrics carry model="<name>", mock_engine.py L241).
func NewPromSource(url, model string) (*PromSource, error) {
	return NewPromSourceWithStableWindow(url, model, DefaultStableWindow)
}

// NewPromSourceWithStableWindow pins the stable-track averaging range
// (--stable-window; meaningful only with --algorithm kpa).
func NewPromSourceWithStableWindow(url, model string, stable time.Duration) (*PromSource, error) {
	client, err := promapi.NewClient(promapi.Config{Address: url})
	if err != nil {
		return nil, fmt.Errorf("prometheus client: %w", err)
	}
	return &PromSource{api: promv1.NewAPI(client), model: model, stableWindow: stable}, nil
}

// Snapshot runs the four queries; an empty vector reads as 0 — the no-pods /
// no-series regime, which is exactly what the demand floor (②) and the
// to-zero path (V12) are defined against.
func (s *PromSource) Snapshot() (MetricsSnapshot, error) {
	// %q escapes quotes/backslashes/newlines the way PromQL string literals
	// expect (model names are simple; Go quoting is a safe subset).
	sel := fmt.Sprintf(`{model=%q}`, s.model)
	q, err := s.query("max(nano_queue_depth" + sel + ")")
	if err != nil {
		return MetricsSnapshot{}, err
	}
	kv, err := s.query("max(nano_kv_cache_utilization" + sel + ")")
	if err != nil {
		return MetricsSnapshot{}, err
	}
	// Stable track: average of the per-instant max series over the window —
	// subquery "(expr)[range:]" (§2.4; aibrix averages the same signal,
	// client.go:28-29 window semantics).
	win := model.Duration(s.stableWindow)
	qs, err := s.query(fmt.Sprintf("avg_over_time((max(nano_queue_depth%s)[%s:]))", sel, win))
	if err != nil {
		return MetricsSnapshot{}, err
	}
	kvs, err := s.query(fmt.Sprintf("avg_over_time((max(nano_kv_cache_utilization%s)[%s:]))", sel, win))
	if err != nil {
		return MetricsSnapshot{}, err
	}
	return MetricsSnapshot{
		QueueDepth: q, KVUtilization: kv,
		QueueDepthStable: qs, KVUtilizationStable: kvs,
	}, nil
}

func (s *PromSource) query(q string) (float64, error) {
	ctx, cancel := context.WithTimeout(context.Background(), rpcTimeout)
	defer cancel()
	res, _, err := s.api.Query(ctx, q, time.Now())
	if err != nil {
		return 0, fmt.Errorf("prometheus query %q: %w", q, err)
	}
	vec, ok := res.(model.Vector)
	if !ok || len(vec) == 0 {
		return 0, nil
	}
	v := float64(vec[0].Value)
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, nil // a broken series is a gap, not infinite pressure
	}
	return v, nil
}

// DemandWindow is the short window the scale-from-zero probe rates over
// (§2.2 "rate>0 短窗"; declared: 2m — long enough to survive one silent
// reconcile interval, short enough to drop demand within minutes).
const DemandWindow = 2 * time.Minute

// PromDemand builds the Reconciler.Demand probe: any increase of the
// gateway's no_upstream counter inside the window ⇒ true.
//
// The plain counter is always present in the gateway's exposition (value 0
// when untouched — c2-1 client_golang v1.24 finding), so a quiet gateway
// yields an empty vector here, not an absent-series error: no absent()
// fallback needed.
func PromDemand(url string, window time.Duration) (func() (bool, error), error) {
	client, err := promapi.NewClient(promapi.Config{Address: url})
	if err != nil {
		return nil, fmt.Errorf("prometheus client: %w", err)
	}
	api := promv1.NewAPI(client)
	q := fmt.Sprintf(`sum(increase(nano_gateway_no_upstream_total[%s])) > 0`,
		model.Duration(window))
	return func() (bool, error) {
		ctx, cancel := context.WithTimeout(context.Background(), rpcTimeout)
		defer cancel()
		res, _, err := api.Query(ctx, q, time.Now())
		if err != nil {
			return false, fmt.Errorf("demand probe %q: %w", q, err)
		}
		vec, ok := res.(model.Vector)
		return ok && len(vec) > 0, nil
	}, nil
}

// PromActiveGuard builds the ActiveStreamGuard probe: returns true whenever
// max(nano_running_batch{model=...}) > 0 or sum(nano_gateway_active_streams) > 0.
func PromActiveGuard(url, modelName string) (func() (bool, error), error) {
	src, err := NewPromSource(url, modelName)
	if err != nil {
		return nil, err
	}
	sel := fmt.Sprintf(`{model=%q}`, modelName)
	qBatch := "max(nano_running_batch" + sel + ")"
	qStreams := "sum(nano_gateway_active_streams)"
	return func() (bool, error) {
		b, err := src.query(qBatch)
		if err != nil {
			return false, err
		}
		if b > 0 {
			return true, nil
		}
		st, err := src.query(qStreams)
		if err != nil {
			return false, err
		}
		return st > 0, nil
	}, nil
}
