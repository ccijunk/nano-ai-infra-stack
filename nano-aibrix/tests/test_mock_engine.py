"""V5: mock engine C2 conformance (LV1-a; core class + real-socket smoke)."""

import http.client
import json
import threading

from nano_aibrix.mock_engine import MockEngine, ThreadingHTTPServer


def make_engine(**kw) -> MockEngine:
    return MockEngine(model="nano-model", engine_name="mock-a", **kw)


# V5a: happy path + envelope + usage self-consistency
def test_v5_happy_path_envelope():
    e = make_engine()
    status, body = e.handle_completions({"model": "nano-model", "prompt": "abc"})
    assert status == 200
    assert body["object"] == "text_completion"
    assert body["model"] == "nano-model"
    assert body["id"].startswith("cmpl-")
    choice = body["choices"][0]
    assert choice["index"] == 0 and choice["finish_reason"] == "length"
    usage = body["usage"]
    assert usage["prompt_tokens"] == 3
    assert usage["completion_tokens"] == 16  # C2 default max_tokens
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_v5_explicit_max_tokens():
    e = make_engine()
    _, body = e.handle_completions({"model": "nano-model", "prompt": "x", "max_tokens": 5})
    assert body["choices"][0]["text"] == "abcde"  # deterministic pseudo-text
    assert body["usage"]["completion_tokens"] == 5


# V5b: C2 error table
def test_v5_error_model_not_found():
    e = make_engine()
    status, body = e.handle_completions({"model": "other", "prompt": "x"})
    assert status == 404
    assert body["error"]["code"] == "model_not_found"
    assert body["error"]["type"] == "invalid_request_error"


def test_v5_error_context_length():
    e = make_engine(max_position_embeddings=8)
    status, body = e.handle_completions({"model": "nano-model", "prompt": "a" * 9})
    assert status == 422
    assert body["error"]["code"] == "context_length_exceeded"


def test_v5_error_overloaded():
    e = make_engine(overload=True)
    status, body = e.handle_completions({"model": "nano-model", "prompt": "x"})
    assert status == 503
    assert body["error"]["code"] == "engine_overloaded"


def test_v5_error_400_family():
    e = make_engine()
    # missing required field
    status, body = e.handle_completions({"model": "nano-model"})
    assert (status, body["error"]["param"], body["error"]["code"]) == (400, "prompt", None)
    # max_tokens out of range (C2: 1..256)
    status, body = e.handle_completions({"model": "nano-model", "prompt": "x", "max_tokens": 257})
    assert (status, body["error"]["param"]) == (400, "max_tokens")
    # wrong type (bool is not a valid int per C2)
    status, body = e.handle_completions({"model": "nano-model", "prompt": "x", "max_tokens": True})
    assert (status, body["error"]["param"]) == (400, "max_tokens")
    # temperature out of range
    status, body = e.handle_completions({"model": "nano-model", "prompt": "x", "temperature": 3.0})
    assert (status, body["error"]["param"]) == (400, "temperature")


# V5c: /models + /metrics
def test_v5_models_schema():
    e = make_engine()
    status, body = e.handle_models()
    assert status == 200
    assert body["object"] == "list"
    m = body["data"][0]
    assert (m["id"], m["object"], m["owned_by"]) == ("nano-model", "model", "nano-ai-infra-stack")


def test_v5_metrics_seven_families():
    e = make_engine()
    e.handle_completions({"model": "nano-model", "prompt": "abc"})
    e.handle_completions({"model": "other", "prompt": "x"})  # error path counts too
    text = e.metrics_text()
    for family in (
        "nano_request_total",
        "nano_request_prompt_tokens",
        "nano_request_completion_tokens",
        "nano_ttft_seconds",
        "nano_tpot_seconds",
        "nano_queue_depth",
        "nano_running_batch",
        "nano_kv_cache_utilization",
    ):
        assert family in text, family
    assert 'status="error"} 1' in text  # the 404 was counted


# V5d: real-socket smoke (loopback inside the LV1-a container; C5 R1 compliant)
def test_v5_http_shell_end_to_end():
    e = make_engine(base_latency=0.0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(e))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    port = server.server_address[1]
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload = json.dumps({"model": "nano-model", "prompt": "hi"})
        conn.request("POST", "/v1/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 200 and body["id"].startswith("cmpl-")

        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        assert resp.status == 200
        assert "nano_queue_depth" in resp.read().decode()

        conn.request("GET", "/health")
        resp = conn.getresponse()
        assert json.loads(resp.read()) == {"status": "ok"}
        conn.close()
    finally:
        server.shutdown()


def _handler_for(engine: MockEngine):
    from nano_aibrix.mock_engine import _build_handler

    return _build_handler(engine)
