// cmd/gateway tests — issue #2 ④: the binary's testable seams. serveUntil is
// the graceful-shutdown contract (drain in-flight, then return nil);
// validateSourceFlags guards the pod-source mutual exclusion.
package main

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"testing"
	"time"
)

func TestValidateSourceFlags(t *testing.T) {
	cases := []struct {
		name    string
		engines string
		model   string
		wantErr bool
	}{
		{"static only", "127.0.0.1:8001", "", false},
		{"informer only", "", "nano-model", false},
		{"both selected", "127.0.0.1:8001", "nano-model", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateSourceFlags(tc.engines, tc.model)
			if (err != nil) != tc.wantErr {
				t.Fatalf("validateSourceFlags(%q, %q) = %v, wantErr=%v", tc.engines, tc.model, err, tc.wantErr)
			}
		})
	}
}

// Shutdown while a request is in flight must DRAIN it: the client still gets
// its 200 (a connection-reset here would mean Shutdown killed the conn),
// and serveUntil returns nil afterwards.
func TestServeUntilShutdownDrainsInFlight(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	started := make(chan struct{})
	release := make(chan struct{})
	mux := http.NewServeMux()
	mux.HandleFunc("/slow", func(w http.ResponseWriter, _ *http.Request) {
		close(started)
		<-release
		w.WriteHeader(http.StatusOK)
	})
	srv := &http.Server{Handler: mux}

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() { errCh <- serveUntil(ctx, srv, ln) }()
	resCh := make(chan error, 1)
	go func() {
		resp, err := http.Get("http://" + ln.Addr().String() + "/slow")
		if err != nil {
			resCh <- err
			return
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			resCh <- fmt.Errorf("status %d, want 200", resp.StatusCode)
			return
		}
		resCh <- nil
	}()

	<-started        // request is being served
	cancel()         // shutdown begins mid-flight
	close(release)   // handler finishes → drain completes

	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("serveUntil: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("serveUntil did not return within 3s of cancellation")
	}
	if err := <-resCh; err != nil {
		t.Fatalf("in-flight request did not drain: %v", err)
	}
}

// A serve error (listener dies under the running server) must surface
// immediately — not hang waiting for a cancellation that never comes.
// (Bind errors surface at main's net.Listen, before serveUntil is reached.)
func TestServeUntilServeError(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}

	srv := &http.Server{}
	errCh := make(chan error, 1)
	go func() { errCh <- serveUntil(context.Background(), srv, ln) }()
	ln.Close() // listener dies under the server

	select {
	case err := <-errCh:
		if err == nil {
			t.Fatal("want serve error from dead listener, got nil")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("serveUntil did not surface the serve error within 3s")
	}
}

// The clean path with no traffic: cancel → Shutdown → nil (V14's in-cluster
// log assertion rests on this exit criterion).
func TestServeUntilCleanExit(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	srv := &http.Server{Handler: http.NewServeMux()}

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() { errCh <- serveUntil(ctx, srv, ln) }()
	cancel()

	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("clean shutdown returned %v, want nil", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("serveUntil did not return within 3s of cancellation")
	}
}
