"""T5 phase 2 (LV1-b) — gateway HTTP orchestration over real mock engines.

Judgments (doc/topics/t5_nano_aibrix.md §3 LV1-b row):
- B1 forward passthrough: C2 body round-trips unchanged through the gateway;
  round_robin spreads two requests over two pods
- B2 failover: strategy's first choice 503 (engine_overloaded) → next pod
  answers; all-503 → last engine error passed through (C2 H2)
- B3 gateway metrics: nano_gateway_routed_total / nano_gateway_failover_total
  parse back with the phase-1 Prometheus text parser
- B4 least_queue picks the lower nano_queue_depth pod (canned-metrics stubs)
- B5 session_affinity e2e: same x-aibrix-session-key → same pod
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from nano_aibrix.gateway import create_app
from nano_aibrix.metrics import parse_prometheus_text
from nano_aibrix.mock_engine import MockEngine, _build_handler


def _spawn(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"127.0.0.1:{server.server_address[1]}"


class _StubHandler(BaseHTTPRequestHandler):
    """Canned /metrics (queue depth) + minimal 200 /v1/completions."""

    queue_depth = 0.0

    def _respond(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/metrics":
            text = f'# TYPE nano_queue_depth gauge\nnano_queue_depth{{engine="stub"}} {self.queue_depth}\n'
            self._respond(200, text.encode(), "text/plain")
        else:
            self._respond(404, b"{}", "application/json")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self._respond(200, json.dumps({"id": "cmpl-stub", "object": "text_completion"}).encode(), "application/json")

    def log_message(self, *args) -> None:
        pass


@pytest.fixture()
def two_engines():
    servers, addrs = [], []
    for name in ("mock-1", "mock-2"):
        server, addr = _spawn(_build_handler(MockEngine(engine_name=name)))
        servers.append(server)
        addrs.append(addr)
    yield addrs
    for server in servers:
        server.shutdown()


def _gateway(addrs: list[str], strategy: str = "round_robin") -> TestClient:
    return TestClient(create_app(addrs, strategy))


def _routed_total(client: TestClient, metric: str = "nano_gateway_routed_total") -> dict[tuple, float]:
    return parse_prometheus_text(client.get("/metrics").text)[metric]


def _count_for_pod(routed: dict[tuple, float], pod: str) -> float:
    return sum(value for labels, value in routed.items() if dict(labels)["pod"] == pod)


def test_b1_forward_and_round_robin_spread(two_engines):
    client = _gateway(two_engines)
    resp = client.post("/v1/completions", json={"model": "nano-model", "prompt": "abc", "max_tokens": 4})
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"].startswith("cmpl-")
    assert body["choices"][0]["text"] == "abcd"  # deterministic mock alphabet
    assert body["model"] == "nano-model"
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]

    client.post("/v1/completions", json={"model": "nano-model", "prompt": "a"})
    client.post("/v1/completions", json={"model": "nano-model", "prompt": "b"})
    routed = _routed_total(client)
    per_pod = [_count_for_pod(routed, addr) for addr in two_engines]
    # 3 posts total (1 + 2): round_robin alternates → [2, 1] over two pods
    assert sorted(per_pod) == [1.0, 2.0]
    assert sum(per_pod) == 3.0


def test_b2_failover_on_503(two_engines):
    dead_server, dead = _spawn(_build_handler(MockEngine(engine_name="mock-1", overload=True)))
    try:
        alive = two_engines[0]
        client = _gateway([dead, alive])
        resp = client.post("/v1/completions", json={"model": "nano-model", "prompt": "hi"})
        assert resp.status_code == 200  # failed over to the healthy pod
        assert resp.json()["id"].startswith("cmpl-")
        routed = _routed_total(client)
        assert (_count_for_pod(routed, dead), _count_for_pod(routed, alive)) == (1.0, 1.0)
        failed = _routed_total(client, "nano_gateway_failover_total")
        assert sum(failed.values()) == 1.0
    finally:
        dead_server.shutdown()


def test_b2_all_overloaded_passthrough():
    servers = [
        _spawn(_build_handler(MockEngine(engine_name=name, overload=True)))
        for name in ("mock-1", "mock-2")
    ]
    try:
        client = _gateway([addr for _, addr in servers])
        resp = client.post("/v1/completions", json={"prompt": "hi"})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "engine_overloaded"  # C2 H2: engine error untouched
    finally:
        for server, _ in servers:
            server.shutdown()


def test_b4_least_queue_uses_metrics():
    server_hi, addr_hi = _spawn(type("Hi", (_StubHandler,), {"queue_depth": 5.0}))
    server_lo, addr_lo = _spawn(type("Lo", (_StubHandler,), {"queue_depth": 0.0}))
    try:
        client = _gateway([addr_hi, addr_lo], "least_queue")
        resp = client.post("/v1/completions", json={"prompt": "hi"})
        assert resp.status_code == 200
        routed = _routed_total(client)
        assert (_count_for_pod(routed, addr_hi), _count_for_pod(routed, addr_lo)) == (0.0, 1.0)
    finally:
        server_hi.shutdown()
        server_lo.shutdown()


def test_b5_session_affinity_e2e(two_engines):
    client = _gateway(two_engines, "session_affinity")
    for _ in range(3):
        resp = client.post(
            "/v1/completions",
            json={"model": "nano-model", "prompt": "s"},
            headers={"x-aibrix-session-key": "user-42"},
        )
        assert resp.status_code == 200
    routed = _routed_total(client)
    per_pod = [_count_for_pod(routed, addr) for addr in two_engines]
    assert sorted(per_pod) == [0.0, 3.0]  # same key → same pod, zero spill


def test_b3_health_and_models(two_engines):
    client = _gateway(two_engines)
    assert client.get("/health").json() == {"status": "ok"}
    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["object"] == "list"
