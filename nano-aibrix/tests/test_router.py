"""V1-V3: routing strategy verification (LV1-a, stdlib only)."""

import pytest

import nano_aibrix.router as router_mod
from nano_aibrix.router import (
    PodView,
    RouteRequest,
    SessionAffinity,
    build_strategy,
    register_strategy,
)


def pod(name: str, addr: str, queue: float = 0.0) -> PodView:
    return PodView(name=name, addr=addr, metrics={"nano_queue_depth": queue})


def req(rid: str = "r1", headers: dict | None = None) -> RouteRequest:
    return RouteRequest(request_id=rid, model="nano-model", headers=headers or {})


# V1: registry discipline (mirrors C3 registry rules)
def test_v1_unknown_strategy_keyerror():
    try:
        build_strategy("no_such_strategy")
        assert False, "expected KeyError"
    except KeyError:
        pass


def test_v1_duplicate_registration_valueerror():
    with pytest.raises(ValueError, match="already registered"):

        @register_strategy
        class Dup(SessionAffinity):
            name = "round_robin"  # already taken

    assert "round_robin" in router_mod._STRATEGIES  # registry unchanged


# V2a: round robin uniform coverage
def test_v2_round_robin_uniform():
    pods = [pod("a", "h:1"), pod("b", "h:2"), pod("c", "h:3")]
    r = build_strategy("round_robin")
    hits = {p.name: 0 for p in pods}
    for i in range(12):
        hits[r.route(req(f"r{i}"), pods).name] += 1
    assert hits == {"a": 4, "b": 4, "c": 4}


def test_v2_round_robin_no_pods():
    r = build_strategy("round_robin")
    try:
        r.route(req(), [])
        assert False, "expected NoReadyPodError"
    except router_mod.NoReadyPodError:
        pass


# V2b: least_queue picks minimum, deterministic tie-break by addr
def test_v2_least_queue_min_and_tiebreak():
    pods = [pod("busy", "a:1", queue=5.0), pod("idle", "b:2", queue=0.0)]
    r = build_strategy("least_queue")
    assert r.route(req(), pods).name == "idle"

    tied = [pod("x", "b:2", queue=3.0), pod("y", "a:1", queue=3.0)]
    assert r.route(req(), tied).addr == "a:1"  # tie -> lexicographically smaller addr


# V3: session affinity — both mechanisms + churn determinism
def test_v3_session_id_direct_hit():
    import base64

    pods = [pod("a", "h:1"), pod("b", "h:2")]
    r = build_strategy("session_affinity")
    echo = base64.b64encode(b"h:2").decode()
    assert r.route(req(headers={"x-session-id": echo}), pods).name == "b"


def test_v3_session_id_stale_pod_falls_through():
    import base64

    pods = [pod("a", "h:1")]  # h:2 is gone
    r = build_strategy("session_affinity")
    echo = base64.b64encode(b"h:2").decode()
    chosen = r.route(
        req("same-id", headers={"x-session-id": echo, "x-aibrix-session-key": "k"}),
        pods,
    )
    assert chosen.name == "a"  # mechanism A misses, mechanism B decides


def test_v3_rendezvous_deterministic_under_churn():
    r = build_strategy("session_affinity")
    pods5 = [pod(f"p{i}", f"h:{i}") for i in range(5)]
    # same key -> same pod across repeated calls (zero gateway state)
    first = r.route(req(headers={"x-aibrix-session-key": "user-42"}), pods5)
    for _ in range(10):
        assert r.route(req(headers={"x-aibrix-session-key": "user-42"}), pods5) is first

    # pod subset shrinks: key still maps to the same pod while it survives
    kept = [p for p in pods5 if p.name == first.name] + [
        p for p in pods5 if p.name not in (first.name, "p3")
    ][-2:]
    assert r.route(req(headers={"x-aibrix-session-key": "user-42"}), kept).name == first.name

    # surviving pod disappears -> deterministic landing on the remaining set
    without_first = [p for p in pods5 if p.name != first.name]
    again = r.route(req(headers={"x-aibrix-session-key": "user-42"}), without_first)
    assert r.route(req(headers={"x-aibrix-session-key": "user-42"}), without_first) is again


def test_v3_keys_distribute_across_pods():
    r = build_strategy("session_affinity")
    pods = [pod(f"p{i}", f"h:{i}") for i in range(5)]
    hits = {
        r.route(req(headers={"x-aibrix-session-key": f"user-{i}"}), pods).name
        for i in range(50)
    }
    assert len(hits) >= 3  # not degenerate: keys spread over several pods
