package metrics

import (
	"math"
	"testing"
)

// V6 — the parser contract, mirrored from tests/test_metrics.py:
// HELP/TYPE/blank skipped, malformed lines skipped (never raise), NaN/+Inf
// parse, duplicate label sets last-wins, label matching.

func TestParseBasicLabels(t *testing.T) {
	text := "# HELP nano_queue_depth Currently queued requests.\n" +
		"# TYPE nano_queue_depth gauge\n" +
		"nano_queue_depth{engine=\"e1\",model=\"m\"} 3\n" +
		"nano_queue_depth{engine=\"e2\"} 7\n"
	snap := Parse(text)
	if v, ok := QueueDepthOf(snap, "e1"); !ok || v != 3 {
		t.Fatalf("QueueDepthOf(e1) = (%v, %v), want (3, true)", v, ok)
	}
	if v, ok := QueueDepthOf(snap, "e2"); !ok || v != 7 {
		t.Fatalf("QueueDepthOf(e2) = (%v, %v), want (7, true)", v, ok)
	}
}

func TestParseSkipsMalformed(t *testing.T) {
	text := "\n" +
		"garbage line without structure\n" +
		"nano_broken{engine=\"e1\"} not-a-number\n" +
		"# a comment\n" +
		"nano_ok 1\n"
	snap := Parse(text)
	if _, ok := snap["nano_broken"]; ok {
		t.Fatal("non-numeric sample must be skipped")
	}
	if len(snap["nano_ok"]) != 1 {
		t.Fatalf("nano_ok samples = %d, want 1", len(snap["nano_ok"]))
	}
}

func TestParseSpecialValues(t *testing.T) {
	snap := Parse("nan_metric 3.0\nnan_metric 4.0\ninf_metric +Inf\nninf_metric -Inf\n")
	// last-wins on identical label sets
	if len(snap["nan_metric"]) != 1 || snap["nan_metric"][0].Value != 4.0 {
		t.Fatalf("duplicate label set must be last-wins, got %+v", snap["nan_metric"])
	}
	if !math.IsInf(snap["inf_metric"][0].Value, 1) {
		t.Fatalf("+Inf must parse, got %v", snap["inf_metric"][0].Value)
	}
	if !math.IsInf(snap["ninf_metric"][0].Value, -1) {
		t.Fatalf("-Inf must parse, got %v", snap["ninf_metric"][0].Value)
	}
}

func TestParseNaN(t *testing.T) {
	snap := Parse("x_metric NaN\n")
	if !math.IsNaN(snap["x_metric"][0].Value) {
		t.Fatalf("NaN must parse, got %v", snap["x_metric"][0].Value)
	}
}

func TestNoLabelSample(t *testing.T) {
	snap := Parse("plain_metric 42\n")
	if v, ok := ValueFor(snap, "plain_metric", nil); !ok || v != 42 {
		t.Fatalf("ValueFor = (%v, %v), want (42, true)", v, ok)
	}
}

// exposition 0.0.4 allows a trailing millisecond timestamp — legal lines must
// not be skipped (issue #7); a non-integer trailing field stays malformed.
func TestParseTimestampedLines(t *testing.T) {
	snap := Parse("ts_metric 5 1750000000000\n" +
		"ts_metric{engine=\"e1\"} 7 1750000000000\n" +
		"ts_metric_neg 1 -1234\n" +
		"ts_broken 1 notanumber\n" +
		"ts_broken 1 1234 5678\n")
	if v, ok := ValueFor(snap, "ts_metric", nil); !ok || v != 5 {
		t.Fatalf("timestamped plain sample = (%v, %v), want (5, true)", v, ok)
	}
	if v, ok := ValueFor(snap, "ts_metric", map[string]string{"engine": "e1"}); !ok || v != 7 {
		t.Fatalf("timestamped labeled sample = (%v, %v), want (7, true)", v, ok)
	}
	if v, ok := ValueFor(snap, "ts_metric_neg", nil); !ok || v != 1 {
		t.Fatalf("negative timestamp = (%v, %v), want (1, true)", v, ok)
	}
	if _, ok := snap["ts_broken"]; ok {
		t.Fatal("non-integer trailing field must keep the line malformed")
	}
}

func TestValueForLabelMatching(t *testing.T) {
	text := "m{engine=\"e1\",status=\"ok\"} 1\nm{engine=\"e1\",status=\"error\"} 2\nm{engine=\"e2\"} 3\n"
	snap := Parse(text)
	if v, ok := ValueFor(snap, "m", map[string]string{"engine": "e1", "status": "error"}); !ok || v != 2 {
		t.Fatalf("ValueFor(e1,error) = (%v, %v), want (2, true)", v, ok)
	}
	if _, ok := ValueFor(snap, "m", map[string]string{"engine": "e1", "status": "missing"}); ok {
		t.Fatal("non-matching labels must miss")
	}
	if _, ok := ValueFor(snap, "absent", nil); ok {
		t.Fatal("absent metric must miss")
	}
}

func TestHistogramLinesFlatten(t *testing.T) {
	// mock-engine histogram: _bucket/_sum/_count are separate flat names
	text := "nano_ttft_seconds_bucket{engine=\"e1\",le=\"0.1\"} 5\n" +
		"nano_ttft_seconds_bucket{engine=\"e1\",le=\"+Inf\"} 9\n" +
		"nano_ttft_seconds_sum{engine=\"e1\"} 0.42\n" +
		"nano_ttft_seconds_count{engine=\"e1\"} 9\n"
	snap := Parse(text)
	if v, ok := ValueFor(snap, "nano_ttft_seconds_bucket", map[string]string{"engine": "e1", "le": "0.1"}); !ok || v != 5 {
		t.Fatalf("bucket le=0.1 = (%v, %v), want (5, true)", v, ok)
	}
	if v, _ := ValueFor(snap, "nano_ttft_seconds_count", map[string]string{"engine": "e1"}); v != 9 {
		t.Fatalf("count = %v, want 9", v)
	}
}
