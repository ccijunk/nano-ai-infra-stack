// cmd/autoscaler — T5 phase 3 scaling daemon (C4 v1.3: standalone process +
// standalone image `nano-stack/autoscaler:t5` — never a gateway command-swap,
// C7 §4/§5). aibrix cmd/controllers analog.
//
// One Deployment target per process: Prometheus supplies the workload
// signals (§2.3 指标源), the Scale subresource carries the write-back
// (workload_scale.go:212 edge), and the engine pod informer (PLAN L162
// list-watch landing) wakes reconciliation ahead of the ticker.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"

	"nano-aibrix/internal/autoscaler"
)

var version = "t5"

func main() {
	printVersion := flag.Bool("version", false, "print version and exit")
	kubeconfig := flag.String("kubeconfig", os.Getenv("KUBECONFIG"), "kubeconfig path (empty = in-cluster)")
	namespace := flag.String("namespace", "default", "namespace of the target workload")
	target := flag.String("target", "", "engine Deployment name (Scale subresource target)")
	model := flag.String("model", "", "model registry label value (pod informer + metrics filter)")
	promURL := flag.String("prometheus-url", os.Getenv("NANO_PROMETHEUS_URL"), "Prometheus server base URL")
	stabilization := flag.Duration("stabilization-window", 300*time.Second,
		"downscale stabilization window (K8s HPA default 300s; V12 test override 30s, platform/008 ①)")
	interval := flag.Duration("interval", 15*time.Second, "reconcile tick (K8s HPA sync-period analog)")
	minReplicas := flag.Int("min", 0, "MinReplicas (0 = scale-to-zero enabled, V12)")
	maxReplicas := flag.Int("max", 10, "MaxReplicas")
	targetQueue := flag.Float64("target-queue-depth", 2, "target queued requests per pod")
	targetKV := flag.Float64("target-kv-utilization", 0.5, "target KV pool utilization, 0..1")
	flag.Parse()

	if *printVersion {
		fmt.Println("nano-aibrix autoscaler", version)
		return
	}
	for name, v := range map[string]string{"--target": *target, "--model": *model, "--prometheus-url": *promURL} {
		if v == "" {
			log.Fatalf("%s is required", name)
		}
	}
	if *minReplicas > *maxReplicas {
		log.Fatal("--min must be <= --max")
	}

	cfg, err := kubeConfig(*kubeconfig)
	if err != nil {
		log.Fatal(err)
	}
	cs, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		log.Fatal(err)
	}

	src, err := autoscaler.NewPromSource(*promURL, *model)
	if err != nil {
		log.Fatal(err)
	}
	demand, err := autoscaler.PromDemand(*promURL, autoscaler.DemandWindow)
	if err != nil {
		log.Fatal(err)
	}
	wake, err := autoscaler.NewPodWake(context.Background(), cs, *namespace, *model)
	if err != nil {
		log.Fatal(err)
	}

	r := autoscaler.NewReconciler(autoscaler.ScalingPolicy{
		MinReplicas:         int32(*minReplicas),
		MaxReplicas:         int32(*maxReplicas),
		TargetQueueDepth:    *targetQueue,
		TargetKVUtilization: *targetKV,
	}, *stabilization, src, autoscaler.NewScaleClient(cs, *namespace, *target))
	r.Demand = demand     // scale-from-zero floor (platform/008 ②)
	r.Guard = nil         // hit-ratio veto: queue-only run (platform/008 ③)
	r.Wake = wake.C()     // informer events trigger reconcile (PLAN L162)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	log.Printf("nano-aibrix autoscaler %s: target=%s/%s model=%s prometheus=%s window=%v interval=%v policy=[%d..%d] queue=%v kv=%v",
		version, *namespace, *target, *model, *promURL, *stabilization, *interval, *minReplicas, *maxReplicas, *targetQueue, *targetKV)
	r.Run(ctx, *interval, log.Printf)
}

func kubeConfig(path string) (*rest.Config, error) {
	if path == "" {
		return rest.InClusterConfig()
	}
	return clientcmd.NewNonInteractiveDeferredLoadingClientConfig(
		&clientcmd.ClientConfigLoadingRules{ExplicitPath: path}, nil).ClientConfig()
}
