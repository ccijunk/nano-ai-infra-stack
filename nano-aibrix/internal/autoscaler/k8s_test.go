// client-go adapter tests: PodWake informer events via the fake clientset
// (the PLAN L162 list-watch landing, in miniature); ScaleClient against the
// fake's scale subresource.
package autoscaler

import (
	"context"
	"testing"
	"time"

	autoscalingv1 "k8s.io/api/autoscaling/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	clienttesting "k8s.io/client-go/testing"
	"k8s.io/client-go/kubernetes/fake"

	"nano-aibrix/internal/pool"
)

func enginePod(name string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: "default",
			Labels:    map[string]string{pool.ModelLabelName: "nano-model"},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"},
	}
}

// informer events (add during sync, create, delete) land in the wake channel.
func TestPodWakeTriggers(t *testing.T) {
	cs := fake.NewSimpleClientset(enginePod("engine-a"))
	wake, err := NewPodWake(context.Background(), cs, "default", "nano-model")
	if err != nil {
		t.Fatal(err)
	}
	expectWake(t, wake.C(), "initial add")

	if _, err := cs.CoreV1().Pods("default").Create(context.Background(), enginePod("engine-b"), metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	expectWake(t, wake.C(), "create")

	if err := cs.CoreV1().Pods("default").Delete(context.Background(), "engine-b", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	expectWake(t, wake.C(), "delete")
}

func expectWake(t *testing.T, c <-chan struct{}, phase string) {
	t.Helper()
	select {
	case <-c:
	case <-time.After(2 * time.Second):
		t.Fatalf("no wake within 2s (%s)", phase)
	}
}

func TestPodWakeNeedsModel(t *testing.T) {
	cs := fake.NewSimpleClientset()
	if _, err := NewPodWake(context.Background(), cs, "default", ""); err == nil {
		t.Fatal("want error for empty model")
	}
}

// ScaleClient round-trip. The fake clientset has no built-in scale
// subresource conversion — reactors stand in for the API server's
// deployments/scale edge.
func TestScaleClientRoundTrip(t *testing.T) {
	var cur int32 = 3
	cs := fake.NewSimpleClientset()
	cs.PrependReactor("get", "deployments", func(action clienttesting.Action) (bool, runtime.Object, error) {
		if action.GetSubresource() != "scale" {
			return false, nil, nil
		}
		name := action.(clienttesting.GetAction).GetName()
		return true, &autoscalingv1.Scale{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default"},
			Spec:       autoscalingv1.ScaleSpec{Replicas: cur},
		}, nil
	})
	cs.PrependReactor("update", "deployments", func(action clienttesting.Action) (bool, runtime.Object, error) {
		if action.GetSubresource() != "scale" {
			return false, nil, nil
		}
		cur = action.(clienttesting.UpdateAction).GetObject().(*autoscalingv1.Scale).Spec.Replicas
		return true, &autoscalingv1.Scale{Spec: autoscalingv1.ScaleSpec{Replicas: cur}}, nil
	})

	sc := NewScaleClient(cs, "default", "nano-mock-engine")
	got, err := sc.Replicas()
	if err != nil {
		t.Fatal(err)
	}
	if got != 3 {
		t.Fatalf("replicas = %d, want 3", got)
	}
	if err := sc.Write(7); err != nil {
		t.Fatal(err)
	}
	got, err = sc.Replicas()
	if err != nil {
		t.Fatal(err)
	}
	if got != 7 {
		t.Fatalf("replicas after write = %d, want 7", got)
	}
}
