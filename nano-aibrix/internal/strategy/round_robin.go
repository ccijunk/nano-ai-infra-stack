package strategy

import "sync/atomic"

// RoundRobin — uniform baseline, the control group for cache-aware strategies.
type RoundRobin struct{ i atomic.Uint64 }

func init() {
	if err := Register("round_robin", func() Strategy { return &RoundRobin{} }); err != nil {
		panic(err)
	}
}

func (*RoundRobin) Name() string { return "round_robin" }

func (r *RoundRobin) Route(_ RouteRequest, pods []PodView) (PodView, error) {
	if len(pods) == 0 {
		return PodView{}, ErrNoReadyPod
	}
	idx := (r.i.Add(1) - 1) % uint64(len(pods))
	return pods[idx], nil
}
