// Production adapters for the Reconciler's interfaces — the client-go edge
// (chunk 2 step 3). The decision math stays in reconcile.go/hpa.go; these
// types are the thin read/write arms:
//
//   - ScaleClient: Scale-subresource read/write on the engine Deployment —
//     the decision→write boundary aibrix anchors at
//     pkg/controller/podautoscaler/workload_scale.go:212 SetDesiredReplicas.
//   - PodWake: engine pod informer → reconcile wake channel. This is the
//     PLAN L162 landing of the kube-controller list-watch client pattern
//     (informer construction mirrors aibrix pkg/cache/informers.go:69-95).
//     Declared workqueue-lite: a single target needs no dedup/rate-limit
//     machinery; events coalesce into a buffered slot and the ticker is the
//     periodic backstop.
package autoscaler

import (
	"context"
	"errors"
	"fmt"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/cache"

	"nano-aibrix/internal/pool"
)

const rpcTimeout = 5 * time.Second

// ScaleClient implements Scaler over the target Deployment's Scale
// subresource (kubectl scale's API edge — no pod churn, just spec.replicas).
type ScaleClient struct {
	cs   kubernetes.Interface
	ns   string
	name string
}

// NewScaleClient wires the Scale face of one engine Deployment.
func NewScaleClient(cs kubernetes.Interface, namespace, deployment string) *ScaleClient {
	return &ScaleClient{cs: cs, ns: namespace, name: deployment}
}

// Replicas reads current spec.replicas (Scaler contract).
func (s *ScaleClient) Replicas() (int32, error) {
	ctx, cancel := context.WithTimeout(context.Background(), rpcTimeout)
	defer cancel()
	sc, err := s.cs.AppsV1().Deployments(s.ns).GetScale(ctx, s.name, metav1.GetOptions{})
	if err != nil {
		return 0, fmt.Errorf("get scale %s/%s: %w", s.ns, s.name, err)
	}
	return sc.Spec.Replicas, nil
}

// Write posts desired replicas (Scaler contract; aibrix SetDesiredReplicas
// edge). Read-modify-write keeps the resourceVersion fresh.
func (s *ScaleClient) Write(replicas int32) error {
	ctx, cancel := context.WithTimeout(context.Background(), rpcTimeout)
	defer cancel()
	sc, err := s.cs.AppsV1().Deployments(s.ns).GetScale(ctx, s.name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("get scale %s/%s: %w", s.ns, s.name, err)
	}
	sc.Spec.Replicas = replicas
	if _, err := s.cs.AppsV1().Deployments(s.ns).UpdateScale(ctx, s.name, sc, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("update scale %s/%s: %w", s.ns, s.name, err)
	}
	return nil
}

// PodWake turns engine pod informer events into reconcile triggers.
type PodWake struct {
	wake chan struct{}
}

// NewPodWake builds the engine pod informer (same declarative label as the
// gateway provider) and blocks until the watch cache is synced.
func NewPodWake(ctx context.Context, cs kubernetes.Interface, namespace, model string) (*PodWake, error) {
	if model == "" {
		return nil, errors.New("pod informer needs a model name")
	}
	selector := pool.ModelLabelName + "=" + model
	factory := informers.NewSharedInformerFactoryWithOptions(cs, 0,
		informers.WithNamespace(namespace),
		informers.WithTweakListOptions(func(l *metav1.ListOptions) { l.LabelSelector = selector }))
	inf := factory.Core().V1().Pods().Informer()

	w := &PodWake{wake: make(chan struct{}, 1)}
	_, _ = inf.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    func(any) { w.trigger() },
		UpdateFunc: func(any, any) { w.trigger() },
		DeleteFunc: func(any) { w.trigger() },
	})
	factory.Start(ctx.Done())
	if !cache.WaitForCacheSync(ctx.Done(), inf.HasSynced) {
		return nil, errors.New("pod informer cache sync failed")
	}
	return w, nil
}

// C exposes the wake stream (Reconciler.Wake). Events coalesce: a slot full
// of an unread trigger means a reconcile is already pending — never block the
// informer's delivery goroutine.
func (w *PodWake) C() <-chan struct{} { return w.wake }

func (w *PodWake) trigger() {
	select {
	case w.wake <- struct{}{}:
	default:
	}
}
