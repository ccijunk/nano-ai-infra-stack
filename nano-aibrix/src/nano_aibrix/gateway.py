"""Gateway HTTP orchestration layer (T5 phase 2) — thin FastAPI adapter over the
phase-1 decision core.

Responsibilities (doc/topics/t5_nano_aibrix.md §1.5): receive C2 requests →
route via a registered strategy (C2 H1) → forward to the chosen engine →
pass responses and error bodies through UNCHANGED (C2 H2) → on connection
failure or 503 engine_overloaded, fail over to the next pod (each pod tried
at most once, strategy's choice first) → export gateway-own metrics
(`nano_gateway_routed_total{strategy,pod}` counts every forward attempt).

The gateway never validates or rewrites C2 payloads — engines own the contract
(H4: request-scoped). nano-scale tradeoff: sync httpx calls inside async
endpoints block the event loop; acceptable at mock scale, revisit with real
engines (phase 3 uses K8s watch, real engines bring real latency).

Source mapping: repos/aibrix gateway middleware shape (route decision in
algorithms/, HTTP orchestration outside) — same split as phase 1.
"""

from __future__ import annotations

import argparse
import os
import uuid
from collections.abc import Mapping

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, generate_latest

from nano_aibrix.metrics import parse_prometheus_text
from nano_aibrix.router import PodView, RouteRequest, build_strategy

_COMPLETIONS_PATH = "/v1/completions"
_MODELS_PATH = "/v1/models"
_SNAPSHOT_TIMEOUT = 1.0    # per-pod /metrics scrape
_FORWARD_TIMEOUT = 30.0    # completion forward


class EnginePool:
    """Static engine list + on-demand /metrics snapshot → PodView list.

    Phase 3 replaces the static list with K8s informer/list-watch (PLAN T5);
    the snapshot() → list[PodView] shape stays, so strategies are unaffected.
    An unreachable pod still appears with empty metrics (routing degrades to
    addr-ordered tie-breaks instead of disappearing silently).
    """

    def __init__(self, addrs: list[str], client: httpx.Client | None = None) -> None:
        if not addrs:
            raise ValueError("EnginePool needs at least one engine addr")
        self._addrs = list(addrs)
        self._client = client or httpx.Client(timeout=_SNAPSHOT_TIMEOUT)

    @property
    def addrs(self) -> list[str]:
        return list(self._addrs)

    def snapshot(self) -> list[PodView]:
        pods: list[PodView] = []
        for addr in self._addrs:
            metrics: dict[str, float] = {}
            try:
                resp = self._client.get(f"http://{addr}/metrics")
                if resp.status_code == 200:
                    for name, labelsets in parse_prometheus_text(resp.text).items():
                        metrics[name] = next(iter(labelsets.values()))
            except httpx.HTTPError:
                pass
            pods.append(PodView(name=addr, addr=addr, metrics=metrics))
        return pods


def _parse_engines(spec: str) -> list[str]:
    addrs = [a.strip() for a in spec.split(",") if a.strip()]
    if not addrs:
        raise ValueError(f"empty engine list: {spec!r}")
    return addrs


def create_app(
    engines: list[str],
    strategy_name: str = "round_robin",
    registry: CollectorRegistry | None = None,
) -> FastAPI:
    registry = registry or CollectorRegistry()
    strategy = build_strategy(strategy_name)
    pool = EnginePool(engines)
    client = httpx.Client(timeout=_FORWARD_TIMEOUT)
    routed = Counter(
        "nano_gateway_routed",
        "Forward attempts by strategy and target pod.",
        ("strategy", "pod"),
        registry=registry,
    )
    failover = Counter(
        "nano_gateway_failover",
        "Attempts that failed (connect error or 503) and moved to the next pod.",
        ("strategy", "pod"),
        registry=registry,
    )

    app = FastAPI(title="nano-aibrix gateway")
    app.state.pool = pool
    app.state.strategy_name = strategy_name

    def _route_order(body: Mapping, headers: Mapping[str, str]) -> list[PodView]:
        pods = pool.snapshot()
        chosen = strategy.route(
            RouteRequest(request_id=uuid.uuid4().hex, model=str(body.get("model", "")), headers=headers),
            pods,
        )
        return [chosen] + [p for p in pods if p.addr != chosen.addr]

    @app.post(_COMPLETIONS_PATH)
    async def completions(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": {
                "message": "Request body is not valid JSON.",
                "type": "invalid_request_error", "param": None, "code": None,
            }})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": {
                "message": "Request body must be a JSON object.",
                "type": "invalid_request_error", "param": None, "code": None,
            }})
        order = _route_order(body, dict(request.headers))
        last_response: Response | None = None
        for index, pod in enumerate(order):
            routed.labels(strategy_name, pod.addr).inc()
            try:
                upstream = client.post(f"http://{pod.addr}{_COMPLETIONS_PATH}", json=body)
            except httpx.HTTPError:
                failover.labels(strategy_name, pod.addr).inc()
                continue
            if upstream.status_code == 503 and index < len(order) - 1:
                failover.labels(strategy_name, pod.addr).inc()
                last_response = Response(upstream.content, status_code=upstream.status_code, media_type="application/json")
                continue
            return Response(upstream.content, status_code=upstream.status_code, media_type="application/json")
        if last_response is not None:  # every pod answered 503 → pass the last engine error through (C2 H2)
            return last_response
        return JSONResponse(status_code=502, content={"error": {
            "message": f"All {len(order)} engine(s) unreachable.",
            "type": "api_error", "param": None, "code": "gateway_unreachable",
        }})

    @app.get(_MODELS_PATH)
    async def models() -> Response:
        for pod in pool.snapshot():
            try:
                upstream = client.get(f"http://{pod.addr}{_MODELS_PATH}")
            except httpx.HTTPError:
                continue
            if upstream.status_code == 200:
                return Response(upstream.content, status_code=200, media_type="application/json")
        return JSONResponse(status_code=502, content={"error": {
            "message": "No engine reachable for /v1/models.",
            "type": "api_error", "param": None, "code": "gateway_unreachable",
        }})

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="nano-aibrix gateway (C2 transparent orchestrator)")
    parser.add_argument("--engines", default=os.environ.get("NANO_ENGINES", ""),
                        help="comma-separated engine addrs, e.g. 127.0.0.1:8001,127.0.0.1:8002")
    parser.add_argument("--strategy", default=os.environ.get("NANO_STRATEGY", "round_robin"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    app = create_app(_parse_engines(args.engines), args.strategy)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
