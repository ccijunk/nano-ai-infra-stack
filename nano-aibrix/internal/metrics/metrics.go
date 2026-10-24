// Package metrics — Prometheus text format 0.0.4 parser, the Go port of
// src/nano_aibrix/metrics.py (T5 phase 1, semantics preserved; platform/006).
//
// Direct port instead of prometheus/common/expfmt: the Python parser's
// contract is (a) malformed sample lines are SKIPPED, not raised — a scrape
// must not crash the router — and (b) output is a flat {name → samples}
// view, while expfmt parses into typed metric families and errors on bad
// lines. Deviation from design §2.4 (expfmt) recorded in platform/006.
package metrics

import (
	"regexp"
	"strconv"
	"strings"
)

// sample line:  name{label="v",...} value[ timestamp]   (labels optional; the
// trailing millisecond timestamp of exposition 0.0.4 is accepted and ignored —
// an integer field, so `m 1 junk` stays a malformed line and is skipped)
var (
	sampleRe = regexp.MustCompile(`^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)(?:\s+(-?\d+))?$`)
	labelRe  = regexp.MustCompile(`([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"`)
)

// Sample is one exposition line: a sorted label set plus the value.
type Sample struct {
	Keys   []string // sorted label keys
	Values []string // aligned with Keys
	Value  float64
}

// Get returns the value of label `key`.
func (s Sample) Get(key string) (string, bool) {
	for i, k := range s.Keys {
		if k == key {
			return s.Values[i], true
		}
	}
	return "", false
}

// matches reports whether s contains all key=value pairs of match.
func (s Sample) matches(match map[string]string) bool {
	for k, v := range match {
		got, ok := s.Get(k)
		if !ok || got != v {
			return false
		}
	}
	return true
}

// Snapshot maps metric name → samples (insertion order preserved; Python's
// last-wins per identical label set is kept by Parse).
type Snapshot map[string][]Sample

// Parse parses exposition text into a Snapshot. HELP/TYPE lines, blank lines
// and malformed sample lines are skipped rather than raised — a scrape must
// not crash the router (Python-parity contract). NaN / +Inf / -Inf all parse
// (strconv.ParseFloat accepts the Prometheus spellings, like Python float()).
func Parse(text string) Snapshot {
	out := Snapshot{}
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || line[0] == '#' {
			continue
		}
		m := sampleRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		value, err := strconv.ParseFloat(m[3], 64)
		if err != nil {
			continue
		}
		keys, values := parseLabels(m[2])
		out[m[1]] = upsert(out[m[1]], Sample{Keys: keys, Values: values, Value: value})
	}
	return out
}

// upsert appends s, replacing an existing sample with the identical label set
// (Python dict semantics: out[name][labels] = value is last-wins).
func upsert(samples []Sample, s Sample) []Sample {
	for i := range samples {
		if equalLabels(samples[i], s) {
			samples[i].Value = s.Value
			return samples
		}
	}
	return append(samples, s)
}

func equalLabels(a, b Sample) bool {
	if len(a.Keys) != len(b.Keys) {
		return false
	}
	for i := range a.Keys {
		if a.Keys[i] != b.Keys[i] || a.Values[i] != b.Values[i] {
			return false
		}
	}
	return true
}

func parseLabels(raw string) (keys, values []string) {
	if raw == "" {
		return nil, nil
	}
	pairs := labelRe.FindAllStringSubmatch(raw, -1)
	for _, p := range pairs {
		keys = append(keys, p[1])
		values = append(values, p[2])
	}
	// insertion sort by key (label sets are tiny)
	for i := 1; i < len(keys); i++ {
		for j := i; j > 0 && keys[j] < keys[j-1]; j-- {
			keys[j], keys[j-1] = keys[j-1], keys[j]
			values[j], values[j-1] = values[j-1], values[j]
		}
	}
	return keys, values
}

// ValueFor returns the first value of `metric` whose labels contain all
// key=value pairs of match.
func ValueFor(snap Snapshot, metric string, match map[string]string) (float64, bool) {
	for _, s := range snap[metric] {
		if s.matches(match) {
			return s.Value, true
		}
	}
	return 0, false
}

// QueueDepthOf returns the nano_queue_depth sample for one engine.
func QueueDepthOf(snap Snapshot, engine string) (float64, bool) {
	return ValueFor(snap, "nano_queue_depth", map[string]string{"engine": engine})
}
