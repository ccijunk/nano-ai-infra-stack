// KPA dual-track decision core (chunk 3, §2.4) — the nano form of aibrix
// KPAAlgorithm (repos/aibrix pkg/controller/podautoscaler/algorithm/kpa.go):
// panic entry :91-96, dual recommendation :125-142, rate clamps :117-118,
// panic high-water mark :168-185. Defaults anchored at
// pkg/controller/podautoscaler/context/context.go:108-115.
//
// Declared deviations (doc/topics/t5_nano_aibrix.md §2.4):
//   - Panic entry requires stable > 0. aibrix's stable<=0 → panic (kpa.go:92)
//     combined with the panic no-downscale pin (kpa.go:177) would pin
//     replicas under sustained zero metrics — scale-to-zero (platform/008 ①,
//     V12) owns that regime here. Cold start is covered by the demand floor
//     (②) and HPAReplicas(0→1).
//   - Metric form stays per-pod max + HPA ratio (platform/007 ratified);
//     aibrix divides an aggregated total by the target once (kpa.go:127).
package autoscaler

import (
	"errors"
	"math"
)

// KPAConfig enables the dual-track decision. Zero value disables it (legacy
// single-track hpa semantics); a non-nil *KPAConfig on Reconciler switches
// the decision core (flag --algorithm kpa).
type KPAConfig struct {
	PanicThreshold   float64 // panic value / stable value switch ratio
	MaxScaleUpRate   float64 // per-tick upscale cap, × current replicas
	MaxScaleDownRate float64 // per-tick downscale cap, ÷ current replicas
	UpTolerance      float64 // hold when value <= target*(1+UpTolerance)
	DownTolerance    float64 // hold when value >= target*(1-DownTolerance)
}

// NewKPAConfig validates and builds the config. Defaults come from the flags
// in cmd/autoscaler, which mirror aibrix baseScalingContext (context.go:108-115).
func NewKPAConfig(panicThreshold, maxScaleUp, maxScaleDown, upTol, downTol float64) (*KPAConfig, error) {
	c := &KPAConfig{
		PanicThreshold:   panicThreshold,
		MaxScaleUpRate:   maxScaleUp,
		MaxScaleDownRate: maxScaleDown,
		UpTolerance:      upTol,
		DownTolerance:    downTol,
	}
	switch {
	case c.PanicThreshold <= 1:
		return nil, errors.New("panic threshold must be > 1 (ratio semantics)")
	case c.MaxScaleUpRate < 1 || c.MaxScaleDownRate < 1:
		return nil, errors.New("scale rates must be >= 1")
	case c.UpTolerance < 0 || c.UpTolerance >= 1 || c.DownTolerance < 0 || c.DownTolerance >= 1:
		return nil, errors.New("tolerances must be in [0, 1)")
	}
	return c, nil
}

// DefaultKPAConfig — the aibrix defaults (context.go:108-115), for tests.
func DefaultKPAConfig() *KPAConfig {
	return &KPAConfig{
		PanicThreshold:   2.0,
		MaxScaleUpRate:   2.0,
		MaxScaleDownRate: 2.0,
		UpTolerance:      0.1,
		DownTolerance:    0.1,
	}
}

// trackRec is one track's recommendation for one signal: hold current inside
// the tolerance band (kpa.go:129-131), else the HPA ratio form — the
// per-pod metric semantics ratified by platform/007 (§2.4 deviation note 2).
func (c *KPAConfig) trackRec(value, target float64, current int32) (int32, error) {
	if value > target*(1+c.UpTolerance) || value < target*(1-c.DownTolerance) {
		rec, err := HPAReplicas(int(current), value, target)
		return int32(rec), err
	}
	return current, nil
}

// clampRates pins one track's recommendation into the per-tick rate band
// (kpa.go:117-118, :141-142): down to floor(cur/rate), up to max(1, ceil(rate×cur)).
func (c *KPAConfig) clampRates(rec, current int32) int32 {
	up := int32(math.Max(1, math.Ceil(c.MaxScaleUpRate*float64(current))))
	down := int32(math.Floor(float64(current) / c.MaxScaleDownRate))
	return max(down, min(up, rec))
}

// enterPanic applies the dominant-signal ratio rule (§2.4 rule 1): any
// signal whose panic value exceeds threshold × its stable value trips the
// switch. stable <= 0 reads as "no history" → ratio 0 → no panic (declared
// deviation; kpa.go:92-94).
func (c *KPAConfig) enterPanic(q, qs, kv, kvs float64) bool {
	ratio := func(panicV, stableV float64) float64 {
		if stableV <= 0 {
			return 0
		}
		return panicV / stableV
	}
	return max(ratio(q, qs), ratio(kv, kvs)) > c.PanicThreshold
}
