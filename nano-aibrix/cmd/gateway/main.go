// cmd/gateway — C2 transparent orchestrator binary (C4 v1.5: static,
// distroless). Two pod sources, selected by flags (§2.2 LV2 topology ruling,
// B plan — platform/009):
//   - static (phase-2 shape):    --engines a,b[,c]        (LV1 / self-test)
//   - informer (phase-3 shape):  --model <name>           (LV2; pod lifecycle
//     via client-go list-watch, forward target = pod IP:port, aibrix style)
// Flags mirror the Python delivery: --strategy/--host/--port, plus env
// NANO_ENGINES/NANO_STRATEGY and -version for the C4 §6 image self-check.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"

	"github.com/prometheus/client_golang/prometheus"

	"nano-aibrix/internal/gateway"
	"nano-aibrix/internal/pool"
)

var version = "t5"

func main() {
	printVersion := flag.Bool("version", false, "print version and exit")
	engines := flag.String("engines", os.Getenv("NANO_ENGINES"),
		"comma-separated engine addrs (static provider), e.g. 127.0.0.1:8001,127.0.0.1:8002")
	model := flag.String("model", os.Getenv("NANO_MODEL"),
		"model registry label value (informer provider; pods carrying "+pool.ModelLabelName+"=<name>)")
	namespace := flag.String("namespace", "", "namespace to watch (informer provider; empty = all)")
	enginePort := flag.Int("engine-port", 8001, "engine container port (informer provider dials podIP:port)")
	kubeconfig := flag.String("kubeconfig", "", "kubeconfig path (informer provider; empty = in-cluster)")
	strategyName := flag.String("strategy", envOr("NANO_STRATEGY", "round_robin"), "routing strategy name")
	host := flag.String("host", "0.0.0.0", "listen host")
	port := flag.Int("port", 8000, "listen port")
	flag.Parse()

	if *printVersion {
		fmt.Println("nano-aibrix gateway", version)
		return
	}
	if *engines != "" && *model != "" {
		log.Fatal("choose one pod source: --engines (static) or --model (informer)")
	}

	var (
		srv      *gateway.Server
		err      error
		srcDescr string
	)
	switch {
	case *model != "":
		prov, perr := pool.NewInformer(context.Background(), pool.InformerOptions{
			Model:      *model,
			Namespace:  *namespace,
			Port:       *enginePort,
			Kubeconfig: *kubeconfig,
		})
		if perr != nil {
			log.Fatal(perr)
		}
		srv, err = gateway.NewWithPool(prov, *strategyName, prometheus.NewRegistry())
		srcDescr = fmt.Sprintf("informer(%s=%s, port=%d)", pool.ModelLabelName, *model, *enginePort)
	default:
		addrs, perr := pool.ParseAddrs(*engines)
		if perr != nil {
			log.Fatal(perr)
		}
		srv, err = gateway.New(addrs, *strategyName)
		srcDescr = fmt.Sprintf("static(%v)", addrs)
	}
	if err != nil {
		log.Fatal(err)
	}

	addr := fmt.Sprintf("%s:%d", *host, *port)
	log.Printf("nano-aibrix gateway %s: strategy=%s pods=%s listening on %s",
		version, *strategyName, srcDescr, addr)
	log.Fatal(http.ListenAndServe(addr, srv.Handler()))
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
