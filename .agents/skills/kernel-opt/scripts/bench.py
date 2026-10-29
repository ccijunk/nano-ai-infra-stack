#!/usr/bin/env python3
"""通用测速器：对零参可调用对象做 warmup + 重复测量，输出机器可读 JSON。

用法：
  python scripts/bench.py bench_spec:run_baseline --repeat 100
  python scripts/bench.py optimization.kda.kda_v1:run --kwargs '{"bt":16}'

约定（与 SKILL.md 一致）：
  - 目标必须是**零参**可调用对象，输入构造在 bench_spec 内完成 → 尺子与实现解耦
  - 只依赖标准库 + torch（宿主直接跑；C5 允许纯标准库辅助脚本）
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time


def _load(target: str):
    mod_name, sep, attr = target.partition(":")
    if not sep:
        sys.exit(f"target 需为 module:attr 形式，收到 {target!r}")
    return getattr(importlib.import_module(mod_name), attr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="module:attr，零参可调用")
    ap.add_argument("--kwargs", default="{}", help="标量参数 JSON（不要传张量）")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=100)
    args = ap.parse_args()

    try:
        import torch  # 延后导入：--help 与纯 CPU 场景不依赖 torch
    except ImportError:
        torch = None
        print("warn: 未找到 torch，退化为 perf_counter 计时（无 device 同步）",
              file=sys.stderr)

    fn = _load(args.target)
    kwargs = json.loads(args.kwargs)
    gpu = torch is not None and torch.cuda.is_available()
    device = torch.cuda.get_device_name(0) if gpu else "cpu"

    for _ in range(args.warmup):
        fn(**kwargs)
    if gpu:
        torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(args.repeat):
        if gpu:
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            fn(**kwargs)
            end.record()
            torch.cuda.synchronize()          # 回放只排队，必须同步后才能读时间
            samples.append(start.elapsed_time(end) * 1000.0)
        else:
            t0 = time.perf_counter()
            fn(**kwargs)
            samples.append((time.perf_counter() - t0) * 1e6)

    samples.sort()

    def pick(q: float) -> float:
        return samples[min(len(samples) - 1, int(q * len(samples)))]

    print(json.dumps({
        "target": args.target,
        "device": device,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "median_us": round(statistics.median(samples), 3),
        "p10_us": round(pick(0.10), 3),
        "p90_us": round(pick(0.90), 3),
        "min_us": round(samples[0], 3),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
