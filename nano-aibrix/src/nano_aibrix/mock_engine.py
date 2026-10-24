"""Mock engine — a C2 v1.2-compliant stub engine, pure stdlib.

Purpose (PLAN T5; DAG ruling 2026-10-02: "T5 starts against a mock
engine"): the platform line's acceptance surface (V10-V13) runs against
this deterministic C2 double; real engines (nano-vllm per T3,
mini-sglang per T4) wire in at T6 by launching pods that carry the model
label — the gateway informer picks them up, zero gateway/autoscaler code
change. This stub speaks the full C2
surface (endpoints, request
validation + defaults, error table, 7 nano_* metrics) so the gateway /
autoscaler have a real contract-conformant counterpart at LV1-a and as a
Deployment at LV2 (reuses the gateway image with a different command — no
extra entry in the C4 image list).

Deterministic by design: no sampling (fixed pseudo-text), no random latency.
`seed` is accepted for C2 conformance but has no effect. Ops-state counters
(request totals, queue depth) are metrics, not conversation state — engines
stay request-scoped (C2 H4).

Source mapping: doc/contracts/server_api.md is the spec; repos/vllm
vllm/entrypoints/openai/completion/protocol.py:61,64,281-282 anchors the
defaults it was frozen against.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_TOKENS_LIMIT = 256
DEFAULT_MAX_TOKENS = 16
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
OWNED_BY = "nano-ai-infra-stack"

_HIST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _error(status: int, message: str, param: str | None, code: str | None) -> tuple[int, dict]:
    return status, {
        "error": {
            "message": message,
            "type": "invalid_request_error" if status in (400, 404, 422) else "engine_overloaded" if status == 503 else "api_error",
            "param": param,
            "code": code,
        }
    }


class MockEngine:
    """Programmatic core; the HTTP shell in this module wraps this class."""

    def __init__(
        self,
        *,
        model: str = "nano-model",
        engine_name: str = "mock",
        max_position_embeddings: int = 1024,
        base_latency: float = 0.0,
        per_token_latency: float = 0.0,
        overload: bool = False,
    ) -> None:
        self.model = model
        self.engine_name = engine_name
        self.max_position_embeddings = max_position_embeddings
        self.base_latency = base_latency
        self.per_token_latency = per_token_latency
        self.overload = overload
        self._lock = threading.Lock()
        self._inflight = 0
        self._created = int(time.time())
        # metrics state (ops state, not conversation state)
        self._request_total = {"ok": 0, "error": 0}
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._ttft_sum = 0.0
        self._ttft_count = 0
        self._tpot_sum = 0.0
        self._tpot_count = 0

    def _bump(self, status: str) -> None:
        with self._lock:
            self._request_total[status] += 1

    # ---- request handling -------------------------------------------------

    def handle_completions(self, req: dict) -> tuple[int, dict]:
        """Validate + serve one completion; returns (http_status, body)."""
        # Contract, fixed by the issue #7 review: overload answers 503 BEFORE
        # request validation — an overloaded engine rejects at the door without
        # paying parse/validation cost, so an invalid request under overload
        # surfaces as 503 engine_overloaded, not 400.
        if self.overload:
            self._bump("error")
            return _error(503, "Engine is overloaded (queue limit reached).", None, "engine_overloaded")

        err = self._validate(req)
        if err is not None:
            self._bump("error")
            return err

        prompt: str = req["prompt"]
        max_tokens = int(req.get("max_tokens", DEFAULT_MAX_TOKENS))
        temperature = float(req.get("temperature", DEFAULT_TEMPERATURE))

        prompt_tokens = len(prompt)  # char-level tokenizer, per C1
        if prompt_tokens > self.max_position_embeddings:
            self._bump("error")
            return _error(
                422,
                f"This model's maximum context length is {self.max_position_embeddings} tokens, "
                f"however the prompt has {prompt_tokens} tokens.",
                None,
                "context_length_exceeded",
            )

        with self._lock:
            self._inflight += 1
        try:
            latency = self.base_latency + max_tokens * self.per_token_latency
            if latency > 0:
                time.sleep(latency)  # queue_depth is observable while inflight
            text = "".join(chr(97 + i % 26) for i in range(max_tokens))
            body = {
                "id": f"cmpl-{uuid.uuid4()}",
                "object": "text_completion",
                "created": self._created,
                "model": self.model,
                "choices": [{"index": 0, "text": text, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": max_tokens,
                    "total_tokens": prompt_tokens + max_tokens,
                },
            }
            with self._lock:
                self._request_total["ok"] += 1
                self._prompt_tokens += prompt_tokens
                self._completion_tokens += max_tokens
                self._ttft_sum += self.base_latency
                self._ttft_count += 1
                self._tpot_sum += self.per_token_latency
                self._tpot_count += 1
            return 200, body
        finally:
            with self._lock:
                self._inflight -= 1

    def _validate(self, req: dict) -> tuple[int, dict] | None:
        if not isinstance(req, dict):
            return _error(400, "Request body must be a JSON object.", None, None)
        for field in ("model", "prompt"):
            if field not in req:
                return _error(400, f"'{field}' is a required property.", field, None)
        if req["model"] != self.model:
            return _error(
                404,
                f"The model '{req['model']}' does not exist.",
                None,
                "model_not_found",
            )
        if not isinstance(req["prompt"], str):
            return _error(400, "'prompt' must be a string.", "prompt", None)
        max_tokens = req.get("max_tokens", DEFAULT_MAX_TOKENS)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            return _error(400, "'max_tokens' must be an integer.", "max_tokens", None)
        if not 1 <= max_tokens <= MAX_TOKENS_LIMIT:
            return _error(
                400,
                f"'max_tokens' must be between 1 and {MAX_TOKENS_LIMIT}.",
                "max_tokens",
                None,
            )
        for field, lo, hi, default in (
            ("temperature", 0.0, 2.0, DEFAULT_TEMPERATURE),
            ("top_p", 0.0, 1.0, DEFAULT_TOP_P),
        ):
            value = req.get(field, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return _error(400, f"'{field}' must be a number.", field, None)
            if not lo <= value <= hi:
                return _error(
                    400, f"'{field}' must be between {lo} and {hi}.", field, None
                )
        if "seed" in req and (
            isinstance(req["seed"], bool) or not isinstance(req["seed"], int)
        ):
            return _error(400, "'seed' must be an integer.", "seed", None)
        return None

    # ---- C2 read endpoints ------------------------------------------------

    def handle_models(self) -> tuple[int, dict]:
        return 200, {
            "object": "list",
            "data": [
                {
                    "id": self.model,
                    "object": "model",
                    "created": self._created,
                    "owned_by": OWNED_BY,
                }
            ],
        }

    def handle_health(self) -> tuple[int, dict]:
        return 200, {"status": "ok"}

    # ---- metrics (C2 §metrics: 7 nano_* families) --------------------------

    def _kv_utilization(self) -> float:
        with self._lock:
            inflight = self._inflight
        per_request = min(1.0, 64 / self.max_position_embeddings)
        return min(1.0, inflight * per_request)

    def _histogram_lines(self, name: str, help_text: str, total: float, count: int) -> list[str]:
        mean = total / count if count else 0.0
        lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        for bucket in _HIST_BUCKETS:
            # deterministic mock: every observation equals the mean, so each
            # bucket cumulative is either 0 or count
            cumulative = count if count and mean <= bucket else 0
            lines.append(f'{name}_bucket{{engine="{self.engine_name}",model="{self.model}",le="{bucket:g}"}} {cumulative}')
        lines.append(f'{name}_bucket{{engine="{self.engine_name}",model="{self.model}",le="+Inf"}} {count}')
        lines.append(f'{name}_sum{{engine="{self.engine_name}",model="{self.model}"}} {total}')
        lines.append(f'{name}_count{{engine="{self.engine_name}",model="{self.model}"}} {count}')
        return lines

    def metrics_text(self) -> str:
        with self._lock:
            inflight = self._inflight
            ok = self._request_total["ok"]
            err = self._request_total["error"]
            prompt = self._prompt_tokens
            completion = self._completion_tokens
            ttft_sum, ttft_count = self._ttft_sum, self._ttft_count
            tpot_sum, tpot_count = self._tpot_sum, self._tpot_count
        labels = f'engine="{self.engine_name}",model="{self.model}"'
        lines = [
            f"# HELP nano_request_total Request count by status.",
            f"# TYPE nano_request_total counter",
            f'nano_request_total{{{labels},status="ok"}} {ok}',
            f'nano_request_total{{{labels},status="error"}} {err}',
            f"# HELP nano_request_prompt_tokens Prompt token throughput.",
            f"# TYPE nano_request_prompt_tokens counter",
            f"nano_request_prompt_tokens{{{labels}}} {prompt}",
            f"# HELP nano_request_completion_tokens Completion token throughput.",
            f"# TYPE nano_request_completion_tokens counter",
            f"nano_request_completion_tokens{{{labels}}} {completion}",
            *self._histogram_lines("nano_ttft_seconds", "Time to first token.", ttft_sum, ttft_count),
            *self._histogram_lines("nano_tpot_seconds", "Per output token latency.", tpot_sum, tpot_count),
            f"# HELP nano_queue_depth Currently queued requests.",
            f"# TYPE nano_queue_depth gauge",
            f"nano_queue_depth{{{labels}}} {inflight}",
            f"# HELP nano_running_batch Requests in the running batch.",
            f"# TYPE nano_running_batch gauge",
            f"nano_running_batch{{{labels}}} {inflight}",
            f"# HELP nano_kv_cache_utilization KV pool utilization 0..1.",
            f"# TYPE nano_kv_cache_utilization gauge",
            f"nano_kv_cache_utilization{{{labels}}} {self._kv_utilization():.6f}",
        ]
        return "\n".join(lines) + "\n"


def _build_handler(engine: MockEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict | str) -> None:
            body = payload if isinstance(payload, str) else json.dumps(payload)
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json" if isinstance(payload, dict) else "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802 (stdlib naming)
            if self.path != "/v1/completions":
                self._send(404, _error(404, f"Unknown path: {self.path}", None, None)[1])
                return
            # A malformed Content-Length must answer 400, not kill the worker
            # (int() used to raise ValueError straight out of the handler and
            # drop the connection); negative lengths never reach rfile.read.
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                length = -1
            if length < 0:
                self._send(400, _error(400, "Request has an invalid Content-Length.", None, None)[1])
                return
            try:
                req = json.loads(self.rfile.read(length) or b"null")
            except json.JSONDecodeError:
                self._send(400, _error(400, "Request body is not valid JSON.", None, None)[1])
                return
            status, payload = engine.handle_completions(req)
            self._send(status, payload)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                self._send(*engine.handle_models())
            elif self.path == "/health":
                self._send(*engine.handle_health())
            elif self.path == "/metrics":
                self._send(200, engine.metrics_text())
            else:
                self._send(404, _error(404, f"Unknown path: {self.path}", None, None)[1])

        def log_message(self, *args) -> None:  # silence per-request stderr
            pass

    return Handler


def serve(
    *,
    host: str = "0.0.0.0",
    port: int = 8001,
    model: str = "nano-model",
    engine_name: str = "mock",
    max_position_embeddings: int = 1024,
    base_latency: float = 0.0,
    per_token_latency: float = 0.0,
    overload: bool = False,
) -> None:
    engine = MockEngine(
        model=model,
        engine_name=engine_name,
        max_position_embeddings=max_position_embeddings,
        base_latency=base_latency,
        per_token_latency=per_token_latency,
        overload=overload,
    )
    server = ThreadingHTTPServer((host, port), _build_handler(engine))
    print(f"mock engine '{engine_name}' serving model '{model}' on {host}:{port}", flush=True)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="C2-compliant mock engine (stdlib only)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", default="nano-model")
    parser.add_argument("--engine-name", default="mock")
    parser.add_argument("--max-position-embeddings", type=int, default=1024)
    parser.add_argument("--base-latency", type=float, default=0.0)
    parser.add_argument("--per-token-latency", type=float, default=0.0)
    parser.add_argument("--overload", action="store_true", help="always answer 503 engine_overloaded")
    args = parser.parse_args()
    serve(**vars(args))


if __name__ == "__main__":
    main()
