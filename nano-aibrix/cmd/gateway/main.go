// cmd/gateway — C2 transparent orchestrator binary (C4 v1.5: static,
// distroless). Flags mirror the Python delivery: --engines/--strategy/--host/
// --port, plus env NANO_ENGINES/NANO_STRATEGY and -version for the C4 §6
// image self-check.
package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"

	"nano-aibrix/internal/gateway"
	"nano-aibrix/internal/pool"
)

var version = "t5"

func main() {
	printVersion := flag.Bool("version", false, "print version and exit")
	engines := flag.String("engines", os.Getenv("NANO_ENGINES"),
		"comma-separated engine addrs, e.g. 127.0.0.1:8001,127.0.0.1:8002")
	strategyName := flag.String("strategy", envOr("NANO_STRATEGY", "round_robin"), "routing strategy name")
	host := flag.String("host", "0.0.0.0", "listen host")
	port := flag.Int("port", 8000, "listen port")
	flag.Parse()

	if *printVersion {
		fmt.Println("nano-aibrix gateway", version)
		return
	}

	addrs, err := pool.ParseAddrs(*engines)
	if err != nil {
		log.Fatal(err)
	}
	srv, err := gateway.New(addrs, *strategyName)
	if err != nil {
		log.Fatal(err)
	}
	addr := fmt.Sprintf("%s:%d", *host, *port)
	log.Printf("nano-aibrix gateway %s: strategy=%s engines=%v listening on %s",
		version, *strategyName, addrs, addr)
	log.Fatal(http.ListenAndServe(addr, srv.Handler()))
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
