"""V5: mock engine C2 conformance (LV1-a; core class + real-socket smoke)."""

import http.client
import json
import re
import socket
import threading

from nano_aibrix.mock_engine import MockEngine, ThreadingHTTPServer


def make_engine(**kw) -> MockEngine:
    return MockEngine(model="nano-model", engine_name="mock-a", **kw)


def _serve(engine: MockEngine) -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(engine))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def _stop(server: ThreadingHTTPServer) -> None:
    server.shutdown()
    server.server_close()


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


# ---- V5e–V5h — issue #7 additions ---------------------------------------

# Strict exposition-0.0.4 grammar walk (stdlib mirror of what prometheus_client
# would enforce; the base image has no prometheus_client — platform/018).
_NAME_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def _walk_exposition(text: str) -> list[tuple[str, dict, float]]:
    out = []
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("#"):
            head, rest = line[:7], line[7:]
            if head in ("# HELP ", "# TYPE "):
                name, _, doc = rest.partition(" ")
                assert _NAME_RE.match(name) and doc, f"bad comment: {line!r}"
            else:
                raise AssertionError(f"stray comment: {line!r}")
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})? (\S+)$", line)
        assert m, f"not a sample line: {line!r}"
        name, _, labelsrc, value = m.groups()
        out.append((name, dict(_LABEL_RE.findall(labelsrc or "")), float(value)))
    return out


# ThreadingHTTPServer under real concurrency: 8 overlapping requests must leave
# every counter exactly right (no lost updates) and inflight observable > 1.
def test_v5e_concurrent_requests_counter_integrity():
    e = make_engine(base_latency=0.15)
    server, port = _serve(e)
    peak = 0
    stop = threading.Event()

    def watch_inflight():
        nonlocal peak
        while not stop.is_set():
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/metrics")
            text = conn.getresponse().read().decode()
            conn.close()
            for line in text.splitlines():
                if line.startswith("nano_queue_depth{"):
                    peak = max(peak, int(float(line.rsplit(" ", 1)[1])))

    watcher = threading.Thread(target=watch_inflight, daemon=True)
    watcher.start()

    statuses, lock = [], threading.Lock()

    def worker():
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        payload = json.dumps({"model": "nano-model", "prompt": "hi"})
        conn.request("POST", "/v1/completions", body=payload,
                     headers={"Content-Type": "application/json"})
        status = conn.getresponse().status
        with lock:
            statuses.append(status)
        conn.close()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    watcher.join(timeout=5)
    _stop(server)

    assert statuses == [200] * 8
    assert peak >= 2, f"requests never overlapped (peak nano_queue_depth={peak})"
    # counter integrity: exact post-conditions, not just family presence
    text = e.metrics_text()
    assert 'nano_request_total{engine="mock-a",model="nano-model",status="ok"} 8' in text
    assert 'nano_request_prompt_tokens{engine="mock-a",model="nano-model"} 16' in text
    assert 'nano_ttft_seconds_count{engine="mock-a",model="nano-model"} 8' in text
    assert 'nano_queue_depth{engine="mock-a",model="nano-model"} 0' in text


# /metrics format-level contract: wire Content-Type + machine-parseable
# exposition (histogram invariants: le="+Inf" == count, sum/count present).
def test_v5f_metrics_format_level_contract():
    e = make_engine()
    e.handle_completions({"model": "nano-model", "prompt": "abc"})
    server, port = _serve(e)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        assert resp.getheader("Content-Type") == "text/plain; version=0.0.4; charset=utf-8"
        text = resp.read().decode()
        conn.close()
    finally:
        _stop(server)

    samples = _walk_exposition(text)
    by_name = {}
    for name, _labels, value in samples:
        by_name.setdefault(name, []).append(value)
    for hist in ("nano_ttft_seconds", "nano_tpot_seconds"):
        counts = by_name[f"{hist}_count"]
        assert len(counts) == 1
        inf_bucket = [
            v for name, labels, v in samples
            if name == f"{hist}_bucket" and labels.get("le") == "+Inf"
        ]
        assert inf_bucket == counts, f"{hist}: +Inf bucket must equal count"
        assert len(by_name[f"{hist}_sum"]) == 1
        buckets = [v for name, _l, v in samples if name == f"{hist}_bucket"]
        assert buckets == sorted(buckets), f"{hist}: cumulative buckets must not decrease"


# json.loads accepts a bare NaN literal; it is the temperature range check that
# rejects it (0.0 <= nan <= 2.0 is False) — pin that accidental defense as the
# regression (issue #7).
def test_v5f_json_nan_temperature_regression():
    e = make_engine()
    server, port = _serve(e)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/completions",
                     body='{"model":"nano-model","prompt":"x","temperature":NaN}',
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        payload = json.loads(resp.read())
        assert resp.status == 400
        assert payload["error"]["param"] == "temperature"
        conn.close()
    finally:
        _stop(server)


# unknown paths answer the C2 error envelope with 404, both methods.
def test_v5g_unknown_paths_404():
    e = make_engine()
    server, port = _serve(e)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/nope")
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 404 and body["error"]["type"] == "invalid_request_error"
        assert "Unknown path" in body["error"]["message"]
        conn.request("POST", "/nope", body="{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 404
        conn.close()
    finally:
        _stop(server)


# a malformed Content-Length answers 400 and the worker keeps serving — the
# old behavior let int() raise ValueError out of the handler and drop the
# connection (issue #7).
def test_v5h_invalid_content_length_400():
    e = make_engine()
    server, port = _serve(e)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: abc\r\n\r\n")
            data = s.recv(65536)
        status_line = data.split(b"\r\n", 1)[0]
        assert b" 400 " in status_line, status_line
        assert b"invalid_request_error" in data
        # the worker survived: a valid request still succeeds afterwards
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload = json.dumps({"model": "nano-model", "prompt": "hi"})
        conn.request("POST", "/v1/completions", body=payload,
                     headers={"Content-Type": "application/json"})
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        _stop(server)
