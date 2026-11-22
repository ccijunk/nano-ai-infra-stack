package strategy

import (
	"math"
	"sync"
)

const defaultPrefixIndexCap = 4096

// PrefixAware routes shared-prefix prompts to pods that previously computed
// aligned 256-token prefix blocks, with a bounded-load fallback to prevent
// hot-prefix skew from overloading one replica (issue #36 / #30 Option B / #31).
//
// Production anchors:
//   - repos/aibrix/pkg/plugins/gateway/algorithms/prefix_cache.go (prefix match vs least-request fallback)
//   - repos/aibrix/pkg/plugins/gateway/algorithms/load_balance.go:215 (ApplyLoadImbalanceGate)
type PrefixAware struct {
	name               string
	blockSize          int
	imbalanceThreshold float64
	maxEntries         int

	mu    sync.RWMutex
	index map[uint64]map[string]struct{}
	order []uint64
}

func init() {
	if err := Register("prefix_aware", func() Strategy {
		return NewPrefixAware("prefix_aware", PrefixBlockSize, DefaultQueueImbalanceThreshold, defaultPrefixIndexCap)
	}); err != nil {
		panic(err)
	}
	// Unbounded control group for A/B skew experiments (issue #30 / #36).
	if err := Register("prefix_affinity", func() Strategy {
		return NewPrefixAware("prefix_affinity", PrefixBlockSize, math.Inf(1), defaultPrefixIndexCap)
	}); err != nil {
		panic(err)
	}
}

// NewPrefixAware constructs a block-aligned prefix-aware router with bounded
// shadow index capacity and a queue-imbalance fallback threshold.
func NewPrefixAware(name string, blockSize int, imbalanceThreshold float64, maxEntries int) *PrefixAware {
	if blockSize <= 0 {
		blockSize = PrefixBlockSize
	}
	if maxEntries <= 0 {
		maxEntries = defaultPrefixIndexCap
	}
	return &PrefixAware{
		name:               name,
		blockSize:          blockSize,
		imbalanceThreshold: imbalanceThreshold,
		maxEntries:         maxEntries,
		index:              make(map[uint64]map[string]struct{}),
	}
}

func (p *PrefixAware) Name() string { return p.name }

func (p *PrefixAware) Route(req RouteRequest, pods []PodView) (PodView, error) {
	chosen, _, err := p.RouteWithReason(req, pods)
	return chosen, err
}

// RouteWithReason returns the chosen pod along with "hit", "fallback", or "miss".
func (p *PrefixAware) RouteWithReason(req RouteRequest, pods []PodView) (PodView, string, error) {
	if len(pods) == 0 {
		return PodView{}, "", ErrNoReadyPod
	}
	bestLoad := bestByScore(pods)
	hashes := p.prefixHashes(req.Prompt)
	if len(hashes) == 0 {
		// Prompts shorter than one engine KV block (<256 tokens) have no reusable
		// hash block in nano-vllm (block_manager.py:181-183) -> route by load.
		return bestLoad, "miss", nil
	}

	ready := make(map[string]PodView, len(pods))
	for _, pod := range pods {
		ready[pod.Addr] = pod
	}

	var matched []PodView
	p.mu.RLock()
	for i := len(hashes) - 1; i >= 0; i-- {
		if addrs, ok := p.index[hashes[i]]; ok {
			for addr := range addrs {
				if pod, alive := ready[addr]; alive {
					matched = append(matched, pod)
				}
			}
			if len(matched) > 0 {
				break
			}
		}
	}
	p.mu.RUnlock()

	if len(matched) == 0 {
		p.record(hashes, bestLoad.Addr)
		return bestLoad, "miss", nil
	}

	affinity := bestByScore(matched)
	if p.shouldFallback(affinity, bestLoad) {
		p.record(hashes, bestLoad.Addr)
		return bestLoad, "fallback", nil
	}
	p.record(hashes, affinity.Addr)
	return affinity, "hit", nil
}

func (p *PrefixAware) shouldFallback(affinity, bestLoad PodView) bool {
	if affinity.Addr == bestLoad.Addr {
		return false
	}
	affScore := podScore(affinity)
	bestScore := podScore(bestLoad)
	if math.IsInf(affScore, 1) && !math.IsInf(bestScore, 1) {
		return true
	}
	affKV, affHasKV := affinity.Metrics[KVUtilMetric]
	bestKV := bestLoad.Metrics[KVUtilMetric]
	if affHasKV && affKV >= KVWatermark && bestKV < KVWatermark {
		return true
	}
	affQ, okAff := effectiveLoad(affinity)
	bestQ, okBest := effectiveLoad(bestLoad)
	if okAff && okBest && (affQ-bestQ) > p.imbalanceThreshold {
		return true
	}
	return false
}

// effectiveLoad sums waiting queue depth and active running batch so continuous
// batching engines (where waiting drains immediately into running) still expose
// hotspot skew; falls back to queue_depth alone if running_batch is absent.
func effectiveLoad(p PodView) (float64, bool) {
	q, ok := p.Metrics[QueueDepthMetric]
	if !ok {
		return 0, false
	}
	return q + p.Metrics[RunningBatchMetric], true
}

func (p *PrefixAware) prefixHashes(prompt string) []uint64 {
	nBlocks := len(prompt) / p.blockSize
	if nBlocks == 0 {
		return nil
	}
	hashes := make([]uint64, nBlocks)
	seed := fnvOffset
	for i := 0; i < nBlocks; i++ {
		chunk := prompt[i*p.blockSize : (i+1)*p.blockSize]
		seed = fnv1a64([]byte(chunk), seed)
		hashes[i] = seed
	}
	return hashes
}

func (p *PrefixAware) record(hashes []uint64, addr string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, h := range hashes {
		set, ok := p.index[h]
		if !ok {
			if len(p.order) >= p.maxEntries {
				evict := p.order[0]
				p.order = p.order[1:]
				delete(p.index, evict)
			}
			set = make(map[string]struct{}, 2)
			p.index[h] = set
			p.order = append(p.order, h)
		}
		set[addr] = struct{}{}
	}
}

func bestByScore(pods []PodView) PodView {
	best := pods[0]
	bestScore := loadScore(best)
	for _, pod := range pods[1:] {
		s := loadScore(pod)
		if s < bestScore || (s == bestScore && pod.Addr < best.Addr) {
			best, bestScore = pod, s
		}
	}
	return best
}

func loadScore(p PodView) float64 {
	s := podScore(p)
	if math.IsInf(s, 1) {
		return s
	}
	return s + p.Metrics[RunningBatchMetric]
}
