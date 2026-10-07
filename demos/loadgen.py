"""t6 loadgen — shared-prefix completion workload against the nano gateway.

stdlib-only (urllib + threading): C4 minimality, no third-party deps.
Workload shape (PLAN T6): a fraction of requests share one long prefix
(prefix-cache fuel semantics); the rest are unique short prompts.

Usage (Job): python3 loadgen.py --url http://nano-gateway:8000 \
    --model nano-model --concurrency 8 --requests 300 --prefix-ratio 0.4
Exit 0 iff ok-rate >= --min-ok-rate; JSON summary on stdout (E3 判定物).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

# Char-level vocab (65 itos) has NO digits except '3' and no OOV fallback — engine 400s
# on out-of-vocab chars (run8: "Prompt 41" → OOV '4'). Keep every prompt within
# [a-z ], '.', and size the prefix so prompt+max_tokens stays under the 1024 context:
# 46*12 = 552 prompt chars + " continue:" tail + 16 output tokens.
SHARED_PREFIX = "the quick brown fox jumps over the lazy dog. " * 12
UNIQUE_SEEDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]


def post_once(url: str, body: dict, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, "transport error"  # connection refused / reset / timeout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="gateway base, e.g. http://nano-gateway:8000")
    ap.add_argument("--model", default="nano-model")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--prefix-ratio", type=float, default=0.4,
                    help="fraction of requests carrying the shared long prefix")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--max-retry", type=int, default=60,
                    help="retries per request on transient failure (502/503/transport); "
                         "covers the scale-from-zero wake window")
    ap.add_argument("--retry-wait", type=float, default=2.0)
    ap.add_argument("--min-ok-rate", type=float, default=1.0)
    args = ap.parse_args()

    url = f"{args.url.rstrip('/')}/v1/completions"
    latencies: list[float] = []
    statuses: Counter[int] = Counter()
    lock = threading.Lock()
    counter = {"i": 0}
    retries = {"n": 0}

    def worker() -> None:
        while True:
            with lock:
                i = counter["i"]
                if i >= args.requests:
                    return
                counter["i"] = i + 1
            shared = (i % 100) < args.prefix_ratio * 100
            prompt = (SHARED_PREFIX + " continue:" if shared
                      else f"tell me about {UNIQUE_SEEDS[i % len(UNIQUE_SEEDS)]}")
            body = {"model": args.model, "prompt": prompt,
                    "max_tokens": args.max_tokens, "temperature": 0.0}
            # transient failures (502 no-upstream / 503 overloaded / transport) retry
            # with backoff — this doubles as the demand signal that wakes the engine
            # from zero; 4xx (vocab OOV, context overflow) are permanent, fail fast
            retryable = {0, 502, 503, 504}
            attempts = 0
            t0 = time.perf_counter()
            while True:
                status, _ = post_once(url, body, args.timeout)
                attempts += 1
                if status not in retryable or attempts > args.max_retry:
                    break
                with lock:
                    retries["n"] += 1
                time.sleep(args.retry_wait)
            dt = time.perf_counter() - t0
            with lock:
                statuses[status] += 1
                if status == 200:
                    latencies.append(dt)

    threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t_start

    ok = statuses[200]
    sent = sum(statuses.values())
    lat = sorted(latencies)
    pct = lambda p: lat[min(len(lat) - 1, int(len(lat) * p))] if lat else 0.0
    summary = {
        "sent": sent,
        "ok": ok,
        "retries": retries["n"],
        "status_codes": dict(statuses),
        "throughput_rps": round(sent / elapsed, 3) if elapsed else 0.0,
        "p50_s": round(pct(0.50), 4),
        "p95_s": round(pct(0.95), 4),
        "elapsed_s": round(elapsed, 3),
    }
    print("LOADGEN_JSON=" + json.dumps(summary))
    if sent and ok / sent >= args.min_ok_rate:
        raise SystemExit(0)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
