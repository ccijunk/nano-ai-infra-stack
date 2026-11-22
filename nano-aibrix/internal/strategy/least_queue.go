package strategy

import "math"

// LeastQueue — picks the pod with the smallest nano_queue_depth (least loaded
// baseline; the production reference routes on nano_queue_depth too).
//
// Missing metric = UNKNOWN state, never a healthy zero. nano_queue_depth is a
// gauge: an idle engine still exports it (0), so an absent key can only mean
// the scrape failed or has not run yet — such a pod must not outrank any pod
// with a known load, and we penalize it with +Inf. Ties (including several
// penalized pods) break to the lexicographically smaller Addr, so the choice
// stays deterministic across snapshots.
//
// History: this used to be "missing metric counts as 0" for Python-parity —
// a dead pod then read as the global minimum and every request tried it first
// (issue #1; upstream aibrix keeps the same distinction via the scored[] flag
// in scoreAndRank, pkg/plugins/gateway/algorithms/router.go:392,573,622).
type LeastQueue struct{}

func init() {
	if err := Register("least_queue", func() Strategy { return &LeastQueue{} }); err != nil {
		panic(err)
	}
}

func (*LeastQueue) Name() string { return "least_queue" }

func (*LeastQueue) Route(_ RouteRequest, pods []PodView) (PodView, error) {
	if len(pods) == 0 {
		return PodView{}, ErrNoReadyPod
	}
	best := pods[0]
	bestScore := podScore(best)
	for _, pod := range pods[1:] {
		s := podScore(pod)
		if s < bestScore || (s == bestScore && pod.Addr < best.Addr) {
			best, bestScore = pod, s
		}
	}
	return best, nil
}

func podScore(p PodView) float64 {
	d, ok := p.Metrics[QueueDepthMetric]
	if !ok {
		return math.Inf(1) // absent gauge = scrape failed/pending: unknown, rank last
	}
	if kv, ok := p.Metrics[KVUtilMetric]; ok && kv >= KVWatermark {
		return d + KVPenalty
	}
	return d
}
