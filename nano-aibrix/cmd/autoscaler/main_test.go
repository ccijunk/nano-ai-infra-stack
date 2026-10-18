// cmd/autoscaler tests — issue #2 ③: flag validation aborts at startup, not
// after the blocking cache-sync, and rejects per-tick poison values.
package main

import (
	"testing"
	"time"
)

func TestValidateScalingFlags(t *testing.T) {
	cases := []struct {
		name                 string
		algorithm            string
		minReplicas, maxRep  int
		targetQueue, targetKV float64
		stab, interval       time.Duration
		wantErr              bool
	}{
		{"hpa valid", "hpa", 0, 10, 2, 0.5, 30 * time.Second, 5 * time.Second, false},
		{"kpa valid", "kpa", 0, 10, 2, 0.5, 30 * time.Second, 5 * time.Second, false},
		{"unknown algorithm", "foo", 0, 10, 2, 0.5, 30 * time.Second, 5 * time.Second, true},
		{"queue depth zero (per-tick poison)", "hpa", 0, 10, 0, 0.5, 30 * time.Second, 5 * time.Second, true},
		{"queue depth negative", "hpa", 0, 10, -1, 0.5, 30 * time.Second, 5 * time.Second, true},
		{"kv target zero", "hpa", 0, 10, 2, 0, 30 * time.Second, 5 * time.Second, true},
		{"kv target above one", "hpa", 0, 10, 2, 1.01, 30 * time.Second, 5 * time.Second, true},
		{"min above max", "hpa", 5, 2, 2, 0.5, 30 * time.Second, 5 * time.Second, true},
		{"zero stabilization window", "hpa", 0, 10, 2, 0.5, 0, 5 * time.Second, true},
		{"zero reconcile interval", "hpa", 0, 10, 2, 0.5, 30 * time.Second, 0, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateScalingFlags(tc.algorithm, tc.minReplicas, tc.maxRep,
				tc.targetQueue, tc.targetKV, tc.stab, tc.interval)
			if (err != nil) != tc.wantErr {
				t.Fatalf("validateScalingFlags = %v, wantErr=%v", err, tc.wantErr)
			}
		})
	}
}
