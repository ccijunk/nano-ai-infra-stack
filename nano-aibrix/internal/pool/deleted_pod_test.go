// Issue #2: eviction address extraction — the delete event must yield the
// pod's IP snapshot, NOT the readiness gate: a pod that served traffic and
// went unready before deletion still owns routed/failover series that need
// evicting (podAddr refuses such pods; deletedPod must not).
package pool

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/cache"
)

func TestDeletedPodAddrUsesIPSnapshotNotReadiness(t *testing.T) {
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "engine-xyz"},
		Status:     corev1.PodStatus{PodIP: "10.0.0.9"}, // no readiness condition → not ready
	}
	name, addr := deletedPod(pod, 8001)
	if name != "engine-xyz" || addr != "10.0.0.9:8001" {
		t.Fatalf("deletedPod = %q, %q; want engine-xyz, 10.0.0.9:8001", name, addr)
	}
}

func TestDeletedPodEdgeCases(t *testing.T) {
	// never-routable pod (no IP) → nothing to evict
	if name, addr := deletedPod(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "no-ip"}}, 8001); name != "no-ip" || addr != "" {
		t.Fatalf("never-routable pod = %q, %q; want name kept, empty addr", name, addr)
	}
	// tombstone wrapper (informer watch lag) carries the pod inside
	name, addr := deletedPod(cache.DeletedFinalStateUnknown{
		Obj: &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "tomb"},
			Status: corev1.PodStatus{PodIP: "10.0.0.8"}},
	}, 8001)
	if name != "tomb" || addr != "10.0.0.8:8001" {
		t.Fatalf("DeletedFinalStateUnknown unwrap = %q, %q", name, addr)
	}
	// non-pod object → inert
	if name, addr := deletedPod("not-a-pod", 8001); name != "" || addr != "" {
		t.Fatalf("non-pod object = %q, %q; want empty, empty", name, addr)
	}
}
