package autoscaler

import "testing"

// V4a — HPA ratio formula: ceil(current * metric / target).
func TestV4HPAReplicas(t *testing.T) {
	cases := []struct {
		current        int
		metric, target float64
		want           int
	}{
		{3, 6, 2, 9},   // 3 * 6/2 = 9
		{0, 5, 2, 3},   // current=0 → effective 1: ceil(5/2)
		{1, 0.5, 2, 1}, // ceil(0.25) = 1
		{2, 1, 2, 1},   // ceil(1) = 1
		{4, 3, 2, 6},   // 4 * 1.5 = 6
		{3, 7, 2, 11},  // ceil(10.5)
	}
	for _, c := range cases {
		got, err := HPAReplicas(c.current, c.metric, c.target)
		if err != nil {
			t.Fatalf("HPAReplicas(%d, %v, %v): %v", c.current, c.metric, c.target, err)
		}
		if got != c.want {
			t.Fatalf("HPAReplicas(%d, %v, %v) = %d, want %d", c.current, c.metric, c.target, got, c.want)
		}
	}
}

// V4b — invalid inputs error.
func TestV4HPAReplicasInvalid(t *testing.T) {
	if _, err := HPAReplicas(1, 1, 0); err == nil {
		t.Fatal("target=0 must error")
	}
	if _, err := HPAReplicas(1, 1, -1); err == nil {
		t.Fatal("target<0 must error")
	}
	if _, err := HPAReplicas(-1, 1, 1); err == nil {
		t.Fatal("current<0 must error")
	}
}

// V4c — multi-signal takes the max, then clamps to [min, max].
func TestV4DesiredReplicas(t *testing.T) {
	policy := ScalingPolicy{MinReplicas: 1, MaxReplicas: 10, TargetQueueDepth: 2, TargetKVUtilization: 0.5}

	// queue dominates: current 2, depth 8 → 8; kv 0.2 → ceil(2*0.2/0.5)=1 → max 8
	got, err := DesiredReplicas(2, MetricsSnapshot{QueueDepth: 8, KVUtilization: 0.2}, policy)
	if err != nil || got != 8 {
		t.Fatalf("got (%d, %v), want (8, nil)", got, err)
	}

	// kv dominates: current 2, kv 1.0 → ceil(2*1.0/0.5)=4; depth 1 → ceil(2*1/2)=1 → 4
	got, _ = DesiredReplicas(2, MetricsSnapshot{QueueDepth: 1, KVUtilization: 1.0}, policy)
	if got != 4 {
		t.Fatalf("got %d, want 4", got)
	}

	// clamp low: both signals 0 → 0 → min 1
	got, _ = DesiredReplicas(2, MetricsSnapshot{}, policy)
	if got != 1 {
		t.Fatalf("got %d, want clamp low 1", got)
	}

	// clamp high: current 9, depth 100 → 450 → max 10
	got, _ = DesiredReplicas(9, MetricsSnapshot{QueueDepth: 100, KVUtilization: 0}, policy)
	if got != 10 {
		t.Fatalf("got %d, want clamp high 10", got)
	}
}

// V4d — monotonicity: a larger signal never yields a smaller desired count.
func TestV4Monotonic(t *testing.T) {
	policy := ScalingPolicy{MinReplicas: 0, MaxReplicas: 1000, TargetQueueDepth: 2, TargetKVUtilization: 0.5}
	prev := -1
	for depth := 0.0; depth <= 20.0; depth += 0.5 {
		got, err := DesiredReplicas(3, MetricsSnapshot{QueueDepth: depth, KVUtilization: 0}, policy)
		if err != nil {
			t.Fatal(err)
		}
		if got < prev {
			t.Fatalf("depth %v: desired %d < previous %d (not monotonic)", depth, got, prev)
		}
		prev = got
	}
}
