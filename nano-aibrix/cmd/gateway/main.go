// cmd/gateway — C2 transparent orchestrator binary (C4 v1.5: static,
// distroless). Two pod sources, selected by flags (§2.2 LV2 topology ruling,
// B plan — platform/009):
//   - static (phase-2 shape):    --engines a,b[,c]        (LV1 / self-test)
//   - informer (phase-3 shape):  --model <name>           (LV2; pod lifecycle
//     via client-go list-watch, forward target = pod IP:port, aibrix style)
// Flags mirror the Python delivery: --strategy/--host/--port, plus env
// NANO_ENGINES/NANO_STRATEGY and -version for the C4 §6 image self-check.
//
// Issue #2: SIGTERM/SIGINT cancel the informer context (refreshLoop and the
// watch stop cleanly) and trigger http.Server.Shutdown — in-flight requests
// drain within a 25s budget, inside K8s's default 30s grace. Route-table
// shrinkage precedes exit because readiness fails on SIGTERM before the
// process leaves (issue #1 gate).
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"nano-aibrix/internal/gateway"
	"nano-aibrix/internal/pool"
)

var version = "t5"

const (
	// slowloris guard: bounds header-read time per connection (Go's http.Server
	// leaves this unlimited by default). Value declared: generous vs engine
	// RTTs, tight vs connection-exhaustion.
	readHeaderTimeout = 10 * time.Second
	// drain budget for Shutdown; K8s sends SIGTERM then waits 30s (grace)
	// before SIGKILL — staying under it means a clean exit every time.
	shutdownTimeout = 25 * time.Second
)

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
	streamIdleTimeout := flag.Duration("stream-idle-timeout", gateway.DefaultStreamIdleTimeout,
		"per-frame idle timeout for upstream responses and SSE streams")
	flag.Parse()

	if *printVersion {
		fmt.Println("nano-aibrix gateway", version)
		return
	}
	if *streamIdleTimeout <= 0 {
		log.Fatalf("--stream-idle-timeout must be > 0, got %v", *streamIdleTimeout)
	}
	if err := validateSourceFlags(*engines, *model); err != nil {
		log.Fatal(err)
	}

	// Issue #2: the signal context drives EVERYTHING — informer watch +
	// refreshLoop exit on cancel, and the listener drains on shutdown.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	var (
		gw       *gateway.Server
		err      error
		srcDescr string
	)
	switch {
	case *model != "":
		prov, perr := pool.NewInformer(ctx, pool.InformerOptions{
			Model:      *model,
			Namespace:  *namespace,
			Port:       *enginePort,
			Kubeconfig: *kubeconfig,
		})
		if perr != nil {
			log.Fatal(perr)
		}
		gw, err = gateway.NewWithOptions(prov, *strategyName, prometheus.NewRegistry(), gateway.Options{
			StreamIdleTimeout: *streamIdleTimeout,
		})
		srcDescr = fmt.Sprintf("informer(%s=%s, port=%d)", pool.ModelLabelName, *model, *enginePort)
	default:
		addrs, perr := pool.ParseAddrs(*engines)
		if perr != nil {
			log.Fatal(perr)
		}
		prov, perr := pool.NewStatic(addrs)
		if perr != nil {
			log.Fatal(perr)
		}
		gw, err = gateway.NewWithOptions(prov, *strategyName, prometheus.NewRegistry(), gateway.Options{
			StreamIdleTimeout: *streamIdleTimeout,
		})
		srcDescr = fmt.Sprintf("static(%v)", addrs)
	}
	if err != nil {
		log.Fatal(err)
	}

	addr := fmt.Sprintf("%s:%d", *host, *port)
	ln, lerr := net.Listen("tcp", addr)
	if lerr != nil {
		log.Fatal(lerr) // bind errors surface here, before any goroutine
	}
	log.Printf("nano-aibrix gateway %s: strategy=%s pods=%s listening on %s",
		version, *strategyName, srcDescr, addr)
	httpSrv := &http.Server{
		Handler:           gw.Handler(),
		ReadHeaderTimeout: readHeaderTimeout,
	}
	if err := serveUntil(ctx, httpSrv, ln); err != nil {
		log.Fatal(err)
	}
	log.Printf("nano-aibrix gateway: graceful shutdown complete (in-flight drained)")
}

// serveUntil runs the HTTP server on ln until ctx is cancelled, then drains
// in-flight requests via Shutdown (issue #2). A serve error (listener dies on
// its own) returns immediately; ErrServerClosed from the shutdown path maps
// to nil so the caller's clean-exit log is the single exit criterion. The
// listener is bound by the caller (net.Listen), which keeps serveUntil free
// of port-discovery concerns and directly testable with a 127.0.0.1:0 socket.
func serveUntil(ctx context.Context, srv *http.Server, ln net.Listener) error {
	serveErr := make(chan error, 1)
	go func() {
		err := srv.Serve(ln)
		if errors.Is(err, http.ErrServerClosed) {
			err = nil
		}
		serveErr <- err
	}()
	select {
	case err := <-serveErr:
		return err // listener died on its own — nothing to drain
	case <-ctx.Done():
	}
	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		return fmt.Errorf("graceful shutdown: %w", err)
	}
	return <-serveErr
}

// validateSourceFlags — exactly one pod source must be selected (issue #2 ④:
// extracted from main so cmd/ carries testable seams beyond serveUntil).
// Neither set is left to ParseAddrs' empty-list error in the default branch.
func validateSourceFlags(engines, model string) error {
	if engines != "" && model != "" {
		return errors.New("choose one pod source: --engines (static) or --model (informer)")
	}
	return nil
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
