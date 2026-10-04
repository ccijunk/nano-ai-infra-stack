"""Routing strategies — the C2 v1.2 H1 hook ("router = pluggable strategy,
algorithms never inlined into gateway plumbing") made concrete.

Pure stdlib: qualifies for C5 LV1-a verification.

Source mapping (production reference, read-only):
- Strategy interface + registry pattern:
    repos/aibrix pkg/plugins/gateway/algorithms/simple_session_affinity.go:38-46
    (Register() inside init(), one file per algorithm)
- Rendezvous hashing (HRW), fnv1a with two-stage mixing + addr tie-break:
    simple_session_affinity.go:106-144
- Session header names:
    repos/aibrix pkg/constants/gateway.go:21,25
      x-session-id          = server-issued backend addr (base64), client echoes it back
      x-aibrix-session-key  = caller-owned opaque key, gateway stays stateless
"""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass

# fnv1a 64-bit constants, same as aibrix simple_session_affinity.go:120-123.
# Go uint64 overflow semantics are emulated with the mask.
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
_U64 = 0xFFFFFFFFFFFFFFFF

HEADER_SESSION_ID = "x-session-id"
HEADER_SESSION_KEY = "x-aibrix-session-key"

QUEUE_DEPTH_METRIC = "nano_queue_depth"


def fnv1a64(data: bytes, seed: int = FNV_OFFSET) -> int:
    h = seed & _U64
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & _U64
    return h


@dataclass(frozen=True)
class PodView:
    """Gateway-side snapshot of one engine pod."""

    name: str  # pod name (log / metrics label)
    addr: str  # "host:port" forwarding target
    metrics: Mapping[str, float]  # latest /metrics scrape (e.g. nano_queue_depth)


@dataclass(frozen=True)
class RouteRequest:
    request_id: str
    model: str
    headers: Mapping[str, str]


class NoReadyPodError(ValueError):
    pass


class Router(ABC):
    """C2 H1: route(request, pods) -> pod. One instance per gateway process."""

    name: str

    @abstractmethod
    def route(self, request: RouteRequest, pods: list[PodView]) -> PodView: ...


_STRATEGIES: dict[str, type[Router]] = {}


def register_strategy(cls: type[Router]) -> type[Router]:
    if cls.name in _STRATEGIES:
        raise ValueError(f"routing strategy already registered: {cls.name}")
    _STRATEGIES[cls.name] = cls
    return cls


def build_strategy(name: str) -> Router:
    if name not in _STRATEGIES:
        raise KeyError(f"unknown routing strategy: {name}")
    return _STRATEGIES[name]()


@register_strategy
class RoundRobin(Router):
    """Uniform baseline — the control group for cache-aware strategies."""

    name = "round_robin"

    def __init__(self) -> None:
        self._i = 0

    def route(self, request: RouteRequest, pods: list[PodView]) -> PodView:
        if not pods:
            raise NoReadyPodError("no ready pods")
        pod = pods[self._i % len(pods)]
        self._i += 1
        return pod


@register_strategy
class LeastQueue(Router):
    """Load-aware: pick the pod with the smallest nano_queue_depth."""

    name = "least_queue"

    def route(self, request: RouteRequest, pods: list[PodView]) -> PodView:
        if not pods:
            raise NoReadyPodError("no ready pods")
        # tie-break by addr keeps the choice deterministic across scrapes
        return min(
            pods, key=lambda p: (p.metrics.get(QUEUE_DEPTH_METRIC, 0.0), p.addr)
        )


@register_strategy
class SessionAffinity(Router):
    """Stateless session affinity, nano port of aibrix session-affinity.

    Mechanism A (server-issued): x-session-id carries base64(addr); a client
    echoing it back is routed to exactly that pod if still ready.
    Mechanism B (caller-owned): x-aibrix-session-key -> rendezvous hashing;
    the same key deterministically picks the same pod with zero gateway state.

    Deviation from aibrix (documented in impl-record): the no-header fallback
    is rendezvous over request_id instead of a random pick, so every routing
    decision stays machine-verifiable (C5 R4 discipline).
    """

    name = "session_affinity"

    @staticmethod
    def _rendezvous(key: str, pods: list[PodView]) -> PodView:
        best: tuple[int, str, PodView] | None = None
        for pod in pods:
            # two-stage mixing mirrors simple_session_affinity.go:124-136:
            # score key bytes, mix, then score addr bytes — prevents
            # ("ab","c") vs ("a","bc") aliasing.
            score = fnv1a64(key.encode())
            score = (score ^ 0) * FNV_PRIME & _U64
            score = fnv1a64(pod.addr.encode(), seed=score)
            if best is None or score > best[0] or (score == best[0] and pod.addr < best[1]):
                best = (score, pod.addr, pod)
        assert best is not None
        return best[2]

    def route(self, request: RouteRequest, pods: list[PodView]) -> PodView:
        if not pods:
            raise NoReadyPodError("no ready pods")

        session_id = request.headers.get(HEADER_SESSION_ID)
        if session_id:
            try:
                target = base64.b64decode(session_id).decode()
            except (ValueError, UnicodeDecodeError):
                target = ""
            if target:
                for pod in pods:
                    if pod.addr == target:
                        return pod  # mechanism A hit

        session_key = request.headers.get(HEADER_SESSION_KEY)
        if session_key:
            return self._rendezvous(session_key, pods)  # mechanism B

        return self._rendezvous(request.request_id, pods)  # deterministic fallback
