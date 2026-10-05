package strategy

import "encoding/base64"

// fnv1a 64-bit constants — same as aibrix simple_session_affinity.go:120-123.
// Native uint64 overflow replaces the Python mask (the language tax from the
// Python port disappears in Go, platform/006).
const (
	fnvOffset uint64 = 14695981039346656037
	fnvPrime  uint64 = 1099511628211
)

func fnv1a64(data []byte, seed uint64) uint64 {
	h := seed
	for _, b := range data {
		h ^= uint64(b)
		h *= fnvPrime
	}
	return h
}

// rendezvousScore mirrors simple_session_affinity.go:124-136: score key bytes,
// mix, then score addr bytes — prevents ("ab","c") vs ("a","bc") aliasing.
func rendezvousScore(key, addr string) uint64 {
	score := fnv1a64([]byte(key), fnvOffset)
	score = (score ^ 0) * fnvPrime // ^0 kept for line-level parity with the aibrix source
	return fnv1a64([]byte(addr), score)
}

// SessionAffinity — stateless session affinity, Go port of the nano Python
// version (which itself is a port of aibrix session-affinity).
//
// Mechanism A (server-issued): x-session-id carries base64(addr); a client
// echoing it back is routed to exactly that pod if still ready.
// Mechanism B (caller-owned): x-aibrix-session-key -> rendezvous hashing;
// the same key deterministically picks the same pod with zero gateway state.
//
// Documented nano deviation (kept from the Python delivery): the no-header
// fallback is rendezvous over request_id instead of a random pick, so every
// routing decision stays machine-verifiable (C5 R4 discipline).
type SessionAffinity struct{}

func init() {
	if err := Register("session_affinity", func() Strategy { return &SessionAffinity{} }); err != nil {
		panic(err)
	}
}

func (*SessionAffinity) Name() string { return "session_affinity" }

func (*SessionAffinity) Route(req RouteRequest, pods []PodView) (PodView, error) {
	if len(pods) == 0 {
		return PodView{}, ErrNoReadyPod
	}

	if sessionID := req.Header.Get(HeaderSessionID); sessionID != "" {
		if target, err := base64.StdEncoding.DecodeString(sessionID); err == nil && len(target) > 0 {
			for _, pod := range pods {
				if pod.Addr == string(target) {
					return pod, nil // mechanism A hit
				}
			}
		}
	}

	if sessionKey := req.Header.Get(HeaderSessionKey); sessionKey != "" {
		return rendezvous(sessionKey, pods), nil // mechanism B
	}

	return rendezvous(req.RequestID, pods), nil // deterministic fallback
}

func rendezvous(key string, pods []PodView) PodView {
	best := pods[0]
	bestScore := rendezvousScore(key, best.Addr)
	for _, pod := range pods[1:] {
		score := rendezvousScore(key, pod.Addr)
		// higher score wins; equal scores break to the lexicographically
		// smaller addr (same tie-break as the Python delivery)
		if score > bestScore || (score == bestScore && pod.Addr < best.Addr) {
			best, bestScore = pod, score
		}
	}
	return best
}
