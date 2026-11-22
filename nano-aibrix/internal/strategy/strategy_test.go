package strategy

import (
	"encoding/base64"
	"net/http"
	"strings"
	"testing"
)

func pods3() []PodView {
	return []PodView{
		{Name: "p1", Addr: "10.0.0.1:8001", Metrics: map[string]float64{}},
		{Name: "p2", Addr: "10.0.0.2:8002", Metrics: map[string]float64{}},
		{Name: "p3", Addr: "10.0.0.3:8003", Metrics: map[string]float64{}},
	}
}

func req(header http.Header) RouteRequest {
	return RouteRequest{RequestID: "req-1", Model: "nano-model", Header: header}
}

// V1 — registry discipline: unknown name errors, duplicate registration errors.
func TestV1RegistryDiscipline(t *testing.T) {
	if _, err := Build("nope"); err == nil {
		t.Fatalf("Build(unknown) must error, got nil")
	} else if want := "unknown routing strategy: nope"; err.Error() != want {
		t.Fatalf("Build(unknown) error = %q, want %q", err.Error(), want)
	}
	err := Register("round_robin", func() Strategy { return &RoundRobin{} })
	if err == nil {
		t.Fatalf("duplicate Register must error, got nil")
	} else if want := "routing strategy already registered: round_robin"; err.Error() != want {
		t.Fatalf("duplicate Register error = %q, want %q", err.Error(), want)
	}
}

// V2a — round_robin spreads uniformly: 3 pods × 12 routes → 4 each.
func TestV2RoundRobinSpread(t *testing.T) {
	s, _ := Build("round_robin")
	pods := pods3()
	counts := map[string]int{}
	for i := 0; i < 12; i++ {
		pod, err := s.Route(req(http.Header{}), pods)
		if err != nil {
			t.Fatalf("route %d: %v", i, err)
		}
		counts[pod.Addr]++
	}
	for _, p := range pods {
		if counts[p.Addr] != 4 {
			t.Fatalf("pod %s routed %d times, want 4", p.Addr, counts[p.Addr])
		}
	}
}

// V2b — least_queue picks the smallest nano_queue_depth; missing metric = 0;
// ties break on lexicographically smaller addr.
func TestV2LeastQueue(t *testing.T) {
	s, _ := Build("least_queue")

	pods := []PodView{
		{Addr: "hi:1", Metrics: map[string]float64{QueueDepthMetric: 5}},
		{Addr: "lo:1", Metrics: map[string]float64{QueueDepthMetric: 0}},
		{Addr: "mid:1", Metrics: map[string]float64{QueueDepthMetric: 2}},
	}
	pod, err := s.Route(req(http.Header{}), pods)
	if err != nil || pod.Addr != "lo:1" {
		t.Fatalf("got (%q, %v), want lo:1", pod.Addr, err)
	}

	// tie → addr tie-break (b:1 vs a:1, both depth 5)
	tied := []PodView{
		{Addr: "b:1", Metrics: map[string]float64{QueueDepthMetric: 5}},
		{Addr: "a:1", Metrics: map[string]float64{QueueDepthMetric: 5}},
	}
	if pod, _ = s.Route(req(http.Header{}), tied); pod.Addr != "a:1" {
		t.Fatalf("tie must break to a:1, got %q", pod.Addr)
	}

	// missing metric = unknown state → +Inf penalty, never the healthy zero
	// (issue #1: a dead pod's scrape failure must not read as the global minimum)
	miss := []PodView{{Addr: "x:1"}, {Addr: "y:1", Metrics: map[string]float64{QueueDepthMetric: 1}}}
	if pod, _ = s.Route(req(http.Header{}), miss); pod.Addr != "y:1" {
		t.Fatalf("known load must beat missing metric, got %q", pod.Addr)
	}

	// all metrics missing → deterministic fallback (availability over accuracy),
	// lexicographically smallest addr still gets the request
	allMiss := []PodView{{Addr: "z:1"}, {Addr: "a:1"}}
	if pod, err = s.Route(req(http.Header{}), allMiss); err != nil || pod.Addr != "a:1" {
		t.Fatalf("all-missing must fall back to a:1, got (%q, %v)", pod.Addr, err)
	}
}

// V3a — same session key always lands on the same pod (zero gateway state).
func TestV3SessionAffinityStable(t *testing.T) {
	s, _ := Build("session_affinity")
	pods := pods3()
	first, err := s.Route(req(headerWith(HeaderSessionKey, "user-42")), pods)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 10; i++ {
		pod, _ := s.Route(req(headerWith(HeaderSessionKey, "user-42")), pods)
		if pod.Addr != first.Addr {
			t.Fatalf("request %d hit %q, want stable %q", i, pod.Addr, first.Addr)
		}
	}
}

// V3b — when the affinity pod disappears, the same key deterministically
// falls to one of the remaining pods (stable across calls).
func TestV3SessionAffinityPodGone(t *testing.T) {
	s, _ := Build("session_affinity")
	pods := pods3()
	first, _ := s.Route(req(headerWith(HeaderSessionKey, "user-42")), pods)
	without := []PodView{}
	for _, p := range pods {
		if p.Addr != first.Addr {
			without = append(without, p)
		}
	}
	a, _ := s.Route(req(headerWith(HeaderSessionKey, "user-42")), without)
	b, _ := s.Route(req(headerWith(HeaderSessionKey, "user-42")), without)
	if a.Addr != b.Addr {
		t.Fatalf("fallback must be deterministic: %q vs %q", a.Addr, b.Addr)
	}
	if a.Addr == first.Addr {
		t.Fatalf("removed pod %q must not be chosen", first.Addr)
	}
}

// V3c — mechanism A: x-session-id = base64(addr) routes to exactly that pod.
func TestV3SessionIDHeader(t *testing.T) {
	s, _ := Build("session_affinity")
	pods := pods3()
	target := base64Of("10.0.0.2:8002")
	pod, err := s.Route(req(headerWith(HeaderSessionID, target)), pods)
	if err != nil || pod.Addr != "10.0.0.2:8002" {
		t.Fatalf("got (%q, %v), want 10.0.0.2:8002", pod.Addr, err)
	}
}

// V3d — invalid base64 x-session-id falls through to the rendezvous fallback.
func TestV3SessionIDInvalidBase64(t *testing.T) {
	s, _ := Build("session_affinity")
	pods := pods3()
	h := headerWith(HeaderSessionID, "!!!not-base64!!!")
	a, _ := s.Route(req(h), pods)
	b, _ := s.Route(req(h), pods)
	if a.Addr != b.Addr {
		t.Fatalf("invalid session-id must fall through deterministically: %q vs %q", a.Addr, b.Addr)
	}
}

// fnv1a64 known vector + two-stage mixing prevents concat aliasing.
func TestFnv1a64(t *testing.T) {
	// FNV-1a 64 of "a" is the canonical published vector
	if got := fnv1a64([]byte("a"), fnvOffset); got != 0xaf63dc4c8601ec8c {
		t.Fatalf("fnv1a64(\"a\") = %#x, want 0xaf63dc4c8601ec8c", got)
	}
	if rendezvousScore("ab", "c") == rendezvousScore("a", "bc") {
		t.Fatalf("two-stage mixing failed to prevent (\"ab\",\"c\")/(\"a\",\"bc\") aliasing")
	}
}

// empty pod list errors for every strategy.
func TestNoReadyPod(t *testing.T) {
	for _, name := range []string{"round_robin", "least_queue", "session_affinity"} {
		s, _ := Build(name)
		if _, err := s.Route(req(http.Header{}), nil); err != ErrNoReadyPod {
			t.Fatalf("%s: err = %v, want ErrNoReadyPod", name, err)
		}
	}
}

func headerWith(k, v string) http.Header {
	h := http.Header{}
	h.Set(k, v)
	return h
}

func base64Of(s string) string {
	return base64.StdEncoding.EncodeToString([]byte(s))
}

func TestLeastQueueAvoidsHighKVWatermark(t *testing.T) {
	s, err := Build("least_queue")
	if err != nil {
		t.Fatal(err)
	}
	pods := []PodView{
		{Name: "p1", Addr: "10.0.0.1:8000", Metrics: map[string]float64{QueueDepthMetric: 0, KVUtilMetric: 0.90}},
		{Name: "p2", Addr: "10.0.0.2:8000", Metrics: map[string]float64{QueueDepthMetric: 2, KVUtilMetric: 0.30}},
	}
	chosen, err := s.Route(req(http.Header{}), pods)
	if err != nil {
		t.Fatal(err)
	}
	if chosen.Addr != "10.0.0.2:8000" {
		t.Fatalf("chosen = %s, want 10.0.0.2:8000 (avoid KV watermark >= 0.85)", chosen.Addr)
	}
}

func TestPrefixAwareHitFallbackAndReplicaWarmup(t *testing.T) {
	s, err := Build("prefix_aware")
	if err != nil {
		t.Fatal(err)
	}
	router := s.(ReasonRouter)
	sharedPrefix := strings.Repeat("a", PrefixBlockSize)
	longPrompt1 := sharedPrefix + " question 1"
	longPrompt2 := sharedPrefix + " question 2"

	pods := []PodView{
		{Name: "p1", Addr: "10.0.0.1:8000", Metrics: map[string]float64{QueueDepthMetric: 0, KVUtilMetric: 0.2}},
		{Name: "p2", Addr: "10.0.0.2:8000", Metrics: map[string]float64{QueueDepthMetric: 1, KVUtilMetric: 0.2}},
	}
	// First request misses -> picks p1 (lowest queue), warms shadow index.
	chosen, outcome, err := router.RouteWithReason(RouteRequest{Prompt: longPrompt1}, pods)
	if err != nil || outcome != "miss" || chosen.Addr != "10.0.0.1:8000" {
		t.Fatalf("first route = (%s, %s, %v), want (10.0.0.1:8000, miss, nil)", chosen.Addr, outcome, err)
	}

	// Mild imbalance (diff = 1 <= 2.0): still hits p1 to preserve prefix cache.
	pods[0].Metrics[QueueDepthMetric] = 1
	pods[1].Metrics[QueueDepthMetric] = 0
	chosen, outcome, err = router.RouteWithReason(RouteRequest{Prompt: longPrompt2}, pods)
	if err != nil || outcome != "hit" || chosen.Addr != "10.0.0.1:8000" {
		t.Fatalf("mild imbalance = (%s, %s, %v), want (10.0.0.1:8000, hit, nil)", chosen.Addr, outcome, err)
	}

	// Severe queue skew (diff = 4 > 2.0): bounded-load fallback routes to idle p2 and warms p2!
	pods[0].Metrics[QueueDepthMetric] = 4
	pods[1].Metrics[QueueDepthMetric] = 0
	chosen, outcome, err = router.RouteWithReason(RouteRequest{Prompt: longPrompt2}, pods)
	if err != nil || outcome != "fallback" || chosen.Addr != "10.0.0.2:8000" {
		t.Fatalf("severe skew = (%s, %s, %v), want (10.0.0.2:8000, fallback, nil)", chosen.Addr, outcome, err)
	}

	// Now both p1 and p2 are in the prefix replica set; load balances across them.
	pods[0].Metrics[QueueDepthMetric] = 3
	pods[1].Metrics[QueueDepthMetric] = 1
	chosen, outcome, err = router.RouteWithReason(RouteRequest{Prompt: longPrompt2}, pods)
	if err != nil || outcome != "hit" || chosen.Addr != "10.0.0.2:8000" {
		t.Fatalf("replica balanced hit = (%s, %s, %v), want (10.0.0.2:8000, hit, nil)", chosen.Addr, outcome, err)
	}
}

func TestPrefixAwareKVCliffAndShortPromptAlignment(t *testing.T) {
	s, _ := Build("prefix_aware")
	router := s.(ReasonRouter)
	longPrompt := strings.Repeat("b", PrefixBlockSize+10)

	pods := []PodView{
		{Name: "p1", Addr: "10.0.0.1:8000", Metrics: map[string]float64{QueueDepthMetric: 0, KVUtilMetric: 0.2}},
		{Name: "p2", Addr: "10.0.0.2:8000", Metrics: map[string]float64{QueueDepthMetric: 1, KVUtilMetric: 0.2}},
	}
	_, _, _ = router.RouteWithReason(RouteRequest{Prompt: longPrompt}, pods)

	// p1 hits KV watermark (0.90 >= 0.85) even with queue=0 -> fallback to healthy p2.
	pods[0].Metrics[KVUtilMetric] = 0.90
	pods[1].Metrics[QueueDepthMetric] = 1
	chosen, outcome, err := router.RouteWithReason(RouteRequest{Prompt: longPrompt}, pods)
	if err != nil || outcome != "fallback" || chosen.Addr != "10.0.0.2:8000" {
		t.Fatalf("KV cliff = (%s, %s, %v), want (10.0.0.2:8000, fallback, nil)", chosen.Addr, outcome, err)
	}

	// Short prompt (<256 block size) never enters prefix cache -> miss -> least_queue.
	pods[0].Metrics[KVUtilMetric] = 0.2
	pods[0].Metrics[QueueDepthMetric] = 2
	pods[1].Metrics[QueueDepthMetric] = 0
	chosen, outcome, err = router.RouteWithReason(RouteRequest{Prompt: "short"}, pods)
	if err != nil || outcome != "miss" || chosen.Addr != "10.0.0.2:8000" {
		t.Fatalf("short prompt = (%s, %s, %v), want (10.0.0.2:8000, miss, nil)", chosen.Addr, outcome, err)
	}

	// Control group: prefix_affinity stays pinned on p1 despite diff=5 > 2.0.
	unbounded, _ := Build("prefix_affinity")
	pods[0].Metrics[QueueDepthMetric] = 0
	pods[1].Metrics[QueueDepthMetric] = 1
	_, _ = unbounded.Route(RouteRequest{Prompt: longPrompt}, pods)
	pods[0].Metrics[QueueDepthMetric] = 5
	pods[1].Metrics[QueueDepthMetric] = 0
	chosenUnbounded, err := unbounded.Route(RouteRequest{Prompt: longPrompt}, pods)
	if err != nil || chosenUnbounded.Addr != "10.0.0.1:8000" {
		t.Fatalf("prefix_affinity = %s, want pinned 10.0.0.1:8000", chosenUnbounded.Addr)
	}

	// Continuous-batching skew: queue_depth == 0 on both pods, but p1 has running_batch=8 vs p2=0 -> fallback.
	pods[0].Metrics[QueueDepthMetric] = 0
	pods[0].Metrics[RunningBatchMetric] = 8
	pods[1].Metrics[QueueDepthMetric] = 0
	pods[1].Metrics[RunningBatchMetric] = 0
	sBatch, _ := Build("prefix_aware")
	rb := sBatch.(ReasonRouter)
	_, _, _ = rb.RouteWithReason(RouteRequest{Prompt: longPrompt}, []PodView{
		{Name: "p1", Addr: "10.0.0.1:8000", Metrics: map[string]float64{QueueDepthMetric: 0, RunningBatchMetric: 0}},
		{Name: "p2", Addr: "10.0.0.2:8000", Metrics: map[string]float64{QueueDepthMetric: 0, RunningBatchMetric: 1}},
	})
	chosenBatch, outcomeBatch, err := rb.RouteWithReason(RouteRequest{Prompt: longPrompt}, pods)
	if err != nil || outcomeBatch != "fallback" || chosenBatch.Addr != "10.0.0.2:8000" {
		t.Fatalf("running_batch skew = (%s, %s, %v), want (10.0.0.2:8000, fallback, nil)", chosenBatch.Addr, outcomeBatch, err)
	}
}
