package strategy

// LeastQueue — picks the pod with the smallest nano_queue_depth (least loaded
// baseline; the production reference routes on nano_queue_depth too).
//
// Missing metric counts as 0 (an unreachable scrape is no reason to skip the
// pod — Python-parity). Ties break to the lexicographically smaller Addr, so
// the choice is deterministic across snapshots.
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
	bestDepth := queueDepth(best)
	for _, pod := range pods[1:] {
		d := queueDepth(pod)
		if d < bestDepth || (d == bestDepth && pod.Addr < best.Addr) {
			best, bestDepth = pod, d
		}
	}
	return best, nil
}

func queueDepth(p PodView) float64 {
	return p.Metrics[QueueDepthMetric] // absent key reads as 0
}
