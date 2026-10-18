// Informer provider — the phase-3 pod source (§2.2 LV2 topology ruling, B
// plan; platform/009): client-go list-watch owns pod lifecycle, the gateway
// dials pod IP:port directly (aibrix anchors: SetTargetPod → TargetAddress,
// repos/aibrix pkg/plugins/gateway/algorithms/router.go:354-358; ext_proc
// target-pod header, gateway_rsp_headers.go:46 — no Service in the path).
//
// Pattern mirror (production reference, read-only):
//   - informer construction + handlers + Start + WaitForCacheSync:
//     repos/aibrix pkg/cache/informers.go:69-95
//   - declarative registration label: pkg/constants/model.go:25
//   - per-pod /metrics refresh with backoff owned by the cache (Store):
//     pkg/cache/cache_metrics_test.go:780-792
//
// C7 §3 red line: pod STATE comes from the watch cache, never from a periodic
// re-list. The only loop here refreshes per-pod METRICS (scraping), which is
// the aibrix Store mechanism itself — declared, not a polling disguise.
package pool

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"sync"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/clientcmd"

	"nano-aibrix/internal/metrics"
	"nano-aibrix/internal/strategy"
)

// ModelLabelName is aibrix's declarative model-registry label
// (pkg/constants/model.go:25): a pod carrying
// `model.aibrix.ai/name=<model>` is registered for that model — no CRD, no
// gateway restart (the informer picks new pods up automatically).
const ModelLabelName = "model.aibrix.ai/name"

// PodDeleteSource is an optional Provider capability (issue #2): reports pods
// leaving the watch cache so series owners can evict per-pod label values
// (gateway routed/failover → DeleteLabelValues), keeping the process metric
// registry bounded by ~live pods instead of every address ever routed. The
// static provider's fixed addr set is naturally bounded and does not
// implement this.
type PodDeleteSource interface {
	OnPodDelete(fn func(name, addr string))
}

// InformerOptions configures the informer provider.
type InformerOptions struct {
	Model      string // required: label value on engine pods
	Namespace  string // "" = all namespaces
	Port       int    // engine container port (mock engine default 8001)
	Kubeconfig string // "" = in-cluster config
}

// Informer is the phase-3 Provider: watch-cache pod state + provider-owned
// per-pod metrics refresh.
type Informer struct {
	model    string
	port     int
	informer cache.SharedIndexInformer
	client   *http.Client

	baseInterval time.Duration // refresh cadence for healthy pods
	maxBackoff   time.Duration // per-pod scrape backoff cap

	mu       sync.Mutex
	state    map[string]*podMetricState  // pod name → scrape state
	onDelete func(name, addr string)     // issue #2 eviction observer (single)
}

// podMetricState is the per-pod metric ownership aibrix's Store keeps
// (cache_metrics_test.go:780-792): last good values + backoff clock.
type podMetricState struct {
	vals     map[string]float64
	nextDue  time.Time
	failures int
}

// NewInformer builds the provider from cluster credentials and blocks until
// the watch cache is synced (aibrix informers.go:93 startup gate).
func NewInformer(ctx context.Context, o InformerOptions) (*Informer, error) {
	if o.Model == "" {
		return nil, errors.New("informer provider needs a model name")
	}
	var cfg *rest.Config
	var err error
	if o.Kubeconfig == "" {
		cfg, err = rest.InClusterConfig()
	} else {
		cfg, err = clientcmd.NewNonInteractiveDeferredLoadingClientConfig(
			&clientcmd.ClientConfigLoadingRules{ExplicitPath: o.Kubeconfig}, nil).ClientConfig()
	}
	if err != nil {
		return nil, fmt.Errorf("kube config: %w", err)
	}
	cs, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("kube client: %w", err)
	}
	return NewInformerFor(ctx, cs, o)
}

// NewInformerFor is the client seam: NewInformer builds the clientset from
// credentials; tests inject a fake clientset (and cmd callers never see this).
func NewInformerFor(ctx context.Context, cs kubernetes.Interface, o InformerOptions) (*Informer, error) {
	if o.Model == "" {
		return nil, errors.New("informer provider needs a model name")
	}
	port := o.Port
	if port == 0 {
		port = 8001 // mock engine default (--port, C2 deployment shape)
	}
	selector := ModelLabelName + "=" + o.Model
	factory := informers.NewSharedInformerFactoryWithOptions(cs, 0,
		informers.WithNamespace(o.Namespace),
		informers.WithTweakListOptions(func(l *metav1.ListOptions) { l.LabelSelector = selector }))
	inf := factory.Core().V1().Pods().Informer()

	p := &Informer{
		model:        o.Model,
		port:         port,
		informer:     inf,
		client:       &http.Client{Timeout: snapshotTimeout},
		baseInterval: 500 * time.Millisecond,
		maxBackoff:   30 * time.Second,
		state:        map[string]*podMetricState{},
	}
	// aibrix addPod/updatePod/deletePod handlers keep the Store aligned with
	// the label; here the informer cache IS the state, so handlers only prune
	// scrape state for deleted pods (Pods() filters the cache directly).
	_, _ = inf.AddEventHandler(cache.ResourceEventHandlerFuncs{
		DeleteFunc: func(obj any) {
			name, addr := deletedPod(obj, p.port)
			p.mu.Lock()
			if name != "" {
				delete(p.state, name)
			}
			fn := p.onDelete
			p.mu.Unlock()
			// Issue #2: report the exit so series owners (gateway routed/failover)
			// can evict the pod's label values — the process registry stays
			// bounded by ~live pods instead of every address ever routed. The
			// hook runs outside p.mu (owners keep their own locks). A pod deleted
			// in the cache-sync → hook-registration gap leaves at most one stale
			// series per gateway lifetime (declared, negligible).
			if fn != nil && addr != "" {
				fn(name, addr)
			}
		},
	})
	factory.Start(ctx.Done())
	if !cache.WaitForCacheSync(ctx.Done(), inf.HasSynced) {
		return nil, errors.New("pod informer cache sync failed")
	}
	go p.refreshLoop(ctx)
	return p, nil
}

// Ready reports watch-cache readiness (Provider contract).
func (p *Informer) Ready() bool { return p.informer.HasSynced() }

// Pods snapshots the watch cache into PodViews. Only routable pods appear:
// Running + IP present + readiness passing + not terminating (issue #1 —
// B-plan dials podIP directly, bypassing the Service endpoints filter, so the
// routability checks move here; aibrix anchor FilterReadyPod,
// pkg/utils/pod.go:201-203). Unreachable-but-listed pods still appear with
// their last good metrics (a dead scrape is no reason to drop a pod from
// routing); the strategy layer treats a missing gauge as unknown state, not
// as the healthy zero.
func (p *Informer) Pods() []strategy.PodView {
	pods := make([]strategy.PodView, 0)
	for _, obj := range p.informer.GetStore().List() {
		pod, ok := obj.(*corev1.Pod)
		if !ok {
			continue
		}
		// belt alongside the server-side label selector (aibrix handlers check
		// the label too) — fake-client tests don't enforce list selectors.
		if pod.Labels[ModelLabelName] != p.model {
			continue
		}
		addr, ok := podAddr(pod, p.port)
		if !ok {
			continue
		}
		p.mu.Lock()
		var vals map[string]float64
		if st := p.state[pod.Name]; st != nil {
			vals = st.vals
		}
		p.mu.Unlock()
		pods = append(pods, strategy.PodView{Name: pod.Name, Addr: addr, Metrics: vals})
	}
	sort.Slice(pods, func(i, j int) bool { return pods[i].Addr < pods[j].Addr })
	return pods
}

func podAddr(pod *corev1.Pod, port int) (string, bool) {
	if pod.Status.Phase != corev1.PodRunning || pod.Status.PodIP == "" {
		return "", false
	}
	// Issue #1: Running ≠ Ready. A pod whose readiness probe has not passed
	// (boot, CrashLoopBackOff, failing health) must not receive traffic, and a
	// Terminating pod (DeletionTimestamp set) is draining — upstream aibrix
	// excludes both at the routing boundary (FilterReadyPod, pkg/utils/pod.go:
	// 201-203; IsPodTerminating :76-79). The readiness gate also doubles as the
	// graceful-scale-down switch: SIGTERM → probe fails → pod leaves the route
	// table before the process exits.
	if !isPodReady(pod) || pod.DeletionTimestamp != nil {
		return "", false
	}
	return fmt.Sprintf("%s:%d", pod.Status.PodIP, port), true
}

// isPodReady mirrors k8s.io/kubernetes podutil.IsPodReady (readiness condition
// == True) — the same replication upstream aibrix does in pkg/utils/pod.go,
// kept local to avoid depending on k8s.io/kubernetes internals.
func isPodReady(pod *corev1.Pod) bool {
	for i := range pod.Status.Conditions {
		c := &pod.Status.Conditions[i]
		if c.Type == corev1.PodReady {
			return c.Status == corev1.ConditionTrue
		}
	}
	return false
}

func podName(obj any) (string, bool) {
	switch o := obj.(type) {
	case *corev1.Pod:
		return o.Name, true
	case cache.DeletedFinalStateUnknown:
		if pod, ok := o.Obj.(*corev1.Pod); ok {
			return pod.Name, true
		}
	}
	return "", false
}

// deletedPod extracts (name, addr) from a delete event for eviction observers.
// The address uses the IP snapshot only — deliberately NOT podAddr's
// readiness gate: a pod that served traffic and went unready before deletion
// still owns routed/failover series that must be evicted (issue #2).
func deletedPod(obj any, port int) (name, addr string) {
	pod, _ := obj.(*corev1.Pod)
	if pod == nil {
		if unk, ok := obj.(cache.DeletedFinalStateUnknown); ok {
			pod, _ = unk.Obj.(*corev1.Pod)
		}
	}
	if pod == nil || pod.Name == "" {
		return "", ""
	}
	if pod.Status.PodIP == "" {
		return pod.Name, "" // never routable → no series to evict
	}
	return pod.Name, fmt.Sprintf("%s:%d", pod.Status.PodIP, port)
}

// OnPodDelete registers the single eviction observer (issue #2). Registering
// after NewInformerFor returns is expected (the gateway wires it post
// construction); see the DeleteFunc comment for the sync-gap bound.
func (p *Informer) OnPodDelete(fn func(name, addr string)) {
	p.mu.Lock()
	p.onDelete = fn
	p.mu.Unlock()
}

// refreshLoop is the per-pod metrics owner (B ruling ②): it scrapes only pods
// that are due — healthy pods at baseInterval, failing pods with exponential
// backoff up to maxBackoff. Pod lifecycle itself is NOT polled anywhere.
func (p *Informer) refreshLoop(ctx context.Context) {
	ticker := time.NewTicker(p.baseInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			p.refreshDue(now)
		}
	}
}

func (p *Informer) refreshDue(now time.Time) {
	for _, obj := range p.informer.GetStore().List() {
		pod, ok := obj.(*corev1.Pod)
		if !ok || pod.Labels[ModelLabelName] != p.model {
			continue
		}
		addr, ok := podAddr(pod, p.port)
		if !ok {
			continue
		}
		p.mu.Lock()
		st := p.state[pod.Name]
		due := st == nil || st.nextDue.IsZero() || !st.nextDue.After(now)
		p.mu.Unlock()
		if due {
			p.scrape(pod.Name, addr, now)
		}
	}
}

// scrape refreshes one pod's metrics; on failure the last good values stay
// and the pod's next attempt backs off (Store parity).
func (p *Informer) scrape(name, addr string, now time.Time) {
	vals := map[string]float64{}
	if resp, err := p.client.Get("http://" + addr + "/metrics"); err == nil {
		body, readErr := io.ReadAll(resp.Body)
		resp.Body.Close()
		if readErr == nil && resp.StatusCode == http.StatusOK {
			for m, samples := range metrics.Parse(string(body)) {
				if len(samples) > 0 {
					vals[m] = samples[0].Value // Python: first value per family
				}
			}
		}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	st := p.state[name]
	if st == nil {
		st = &podMetricState{vals: map[string]float64{}}
		p.state[name] = st
	}
	if len(vals) > 0 {
		st.vals = vals
		st.failures = 0
		st.nextDue = now.Add(p.baseInterval)
		return
	}
	st.failures++
	backoff := p.baseInterval << min(st.failures, 6)
	if backoff > p.maxBackoff {
		backoff = p.maxBackoff
	}
	st.nextDue = now.Add(backoff)
}
