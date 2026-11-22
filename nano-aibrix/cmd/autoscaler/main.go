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
	"errors"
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
	algorithm := flag.String("algorithm", "hpa", "scaling algorithm: hpa (reactive trunk) | kpa (dual-track, t5 §2.4)")
	panicThreshold := flag.Float64("panic-threshold", 2.0, "KPA: panic/stable ratio switch (aibrix context.go:115)")
	maxScaleUpRate := flag.Float64("max-scale-up-rate", 2.0, "KPA: per-tick upscale cap, x current (aibrix context.go:108)")
	maxScaleDownRate := flag.Float64("max-scale-down-rate", 2.0, "KPA: per-tick downscale cap, / current (aibrix context.go:109)")
	upTolerance := flag.Float64("up-tolerance", 0.1, "KPA: scale-up tolerance band (aibrix context.go:110)")
	downTolerance := flag.Float64("down-tolerance", 0.1, "KPA: scale-down tolerance band (aibrix context.go:111)")
	stableWindow := flag.Duration("stable-window", autoscaler.DefaultStableWindow,
		"KPA: stable-track averaging window (aibrix client.go:28)")
	guardActiveStreams := flag.Bool("guard-active-streams", true,
		"veto scale-down while running_batch or active SSE streams > 0 (C2 v1.3)")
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
	// Issue #2: every flag check runs BEFORE any client construction —
	// NewPodWake below blocks until the informer cache syncs, and a bad
	// --algorithm used to fatal only after that (old order: check at :103,
	// blocking call at :89). Per-tick poison values (target 0 → HPAReplicas
	// divide-by-zero every reconcile tick, error logged but never exiting)
	// are rejected here, at startup.
	if err := validateScalingFlags(*algorithm, *minReplicas, *maxReplicas,
		*targetQueue, *targetKV, *stabilization, *interval); err != nil {
		log.Fatal(err)
	}
	var kpaCfg *autoscaler.KPAConfig // built early: same constructor validation, earlier failure
	if *algorithm == "kpa" {
		var err error
		kpaCfg, err = autoscaler.NewKPAConfig(*panicThreshold, *maxScaleUpRate,
			*maxScaleDownRate, *upTolerance, *downTolerance)
		if err != nil {
			log.Fatal(err)
		}
	}

	cfg, err := kubeConfig(*kubeconfig)
	if err != nil {
		log.Fatal(err)
	}
	cs, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		log.Fatal(err)
	}

	var src *autoscaler.PromSource
	if *algorithm == "kpa" {
		src, err = autoscaler.NewPromSourceWithStableWindow(*promURL, *model, *stableWindow)
	} else {
		src, err = autoscaler.NewPromSource(*promURL, *model)
	}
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
	if *guardActiveStreams {
		activeProbe, err := autoscaler.PromActiveGuard(*promURL, *model)
		if err != nil {
			log.Fatal(err)
		}
		r.Guard = autoscaler.ActiveStreamGuard{Probe: activeProbe}
	}
	r.Wake = wake.C()     // informer events trigger reconcile (PLAN L162)
	r.KPA = kpaCfg        // nil = hpa trunk, set = kpa dual-track (validated above)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	log.Printf("nano-aibrix autoscaler %s: algorithm=%s target=%s/%s model=%s prometheus=%s window=%v interval=%v policy=[%d..%d] queue=%v kv=%v",
		version, *algorithm, *namespace, *target, *model, *promURL, *stabilization, *interval, *minReplicas, *maxReplicas, *targetQueue, *targetKV)
	r.Run(ctx, *interval, log.Printf)
}

func kubeConfig(path string) (*rest.Config, error) {
	if path == "" {
		return rest.InClusterConfig()
	}
	return clientcmd.NewNonInteractiveDeferredLoadingClientConfig(
		&clientcmd.ClientConfigLoadingRules{ExplicitPath: path}, nil).ClientConfig()
}

// validateScalingFlags checks every flag that must abort at startup instead
// of poisoning per-tick decisions (issue #2 ③). KPA-specific parameter rules
// (threshold/rates/tolerances) live in autoscaler.NewKPAConfig — main builds
// the config before any blocking call, so that constructor IS the early
// check; this function covers the shared decision inputs.
func validateScalingFlags(algorithm string, minReplicas, maxReplicas int,
	targetQueue, targetKV float64, stabilization, interval time.Duration) error {
	switch algorithm {
	case "hpa", "kpa":
	default:
		return fmt.Errorf("--algorithm must be hpa|kpa, got %q", algorithm)
	}
	if minReplicas > maxReplicas {
		return errors.New("--min must be <= --max")
	}
	if targetQueue <= 0 {
		return fmt.Errorf("--target-queue-depth must be > 0, got %v", targetQueue)
	}
	if targetKV <= 0 || targetKV > 1 {
		return fmt.Errorf("--target-kv-utilization must be in (0,1], got %v", targetKV)
	}
	if stabilization <= 0 {
		return fmt.Errorf("--stabilization-window must be > 0, got %v", stabilization)
	}
	if interval <= 0 {
		return fmt.Errorf("--interval must be > 0, got %v", interval)
	}
	return nil
}
