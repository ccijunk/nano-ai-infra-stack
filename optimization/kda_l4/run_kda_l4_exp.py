#!/usr/bin/env python3
"""Redesigned NVIDIA L4 (sm_89) KDA E1–E4 + E1b(PTX/CUPTI/ncu) experiment suite (DESIGN v3).

Implements every DESIGN v3 fairness & hardware-rigor upgrade:
  - E1  : Paired 58-SM overlap crossover at T=8192 (L4/910B4 parity) & T=32768 with --flush-l2
  - E1b : Triton 3.x compiled n_regs/n_spills/PTX .local ops + CUPTI overlap%/Stream-ID/G2 zero-fallback
  - E2  : 48 MiB L2 residency sweep across BH in {16, 32, 58}, paired with SyncFull at EVERY W
  - E3  : 22.03 GiB usable GDDR6 OOM scaling (BH=32 32K->512K & BH=16 512K->1M) with clean
          subprocess isolation for extreme points (T >= 448K) and 3-metric memory accounting
  - E4  : Symmetric 3-scope comparison vs fla.ops.kda.chunk_kda (+ PyTorch CUDA chunked):
            Scope A1: Identical in-loop allocation on native layout (+ ours_prealloc diagnostic)
            Scope A2: CUPTI pure GPU kernel-time sum (strips Python/allocator overhead)
            Scope B : Identical [B, T, H, D] E2E (B=1 zero-copy stride addressing for ours)
          + unified post-make_inputs 3-metric memory accounting & 72W nvidia-smi throttling audit
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernel"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_l4"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_910b4" / "baseline"))

from bench_spec import (  # noqa: E402
    CHUNK,
    E1_BH_SWEEP,
    E1_T_MAIN,
    E1_T_PARITY,
    E1_W,
    E2_BH_LIST,
    E2_T,
    E2_W_SWEEP,
    E3_1M_BH,
    E3_1M_T_SWEEP,
    E3_MAIN_BH,
    E3_MAIN_T_SWEEP,
    E2E_BYTES_LOWER,
    E2E_BYTES_UPPER,
    G4_L4_HEADLINE_SHAPES,
    HEAD_DIM,
    ITERS,
    K1_BYTES,
    K1_DOT_FLOPS,
    K2_BF16_FLOPS,
    K2_BYTES_HBM_MISS,
    K2_BYTES_L2_HIT,
    L4_L2_MIB_NOMINAL,
    L4_NUM_SMS,
    NUM_TRIALS,
    RECORD_BYTES,
    TIER_B_BF16_OUT_MAX,
    WARMUP,
    sha256_file,
)
from device_backend import DeviceBackend, get_software_versions, inspect_triton_compiled  # noqa: E402
from original_kda_l4 import (  # noqa: E402
    Workspace,
    kda_token_ref,
    launch_k1,
    launch_k2,
    make_inputs_inplace_bf16,
    run_async_ring,
    run_sync_full,
    run_sync_ring,
)
from pytorch_npu_chunked import pytorch_chunked_kda_bh  # noqa: E402


def load_hw_profile(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "empirical_roofline": {
            "bw_stream_gbs": 265.0,
            "peak_bf16_tflops": 110.0,
            "ridge_flops_per_byte": 415.0,
            "estimated_l2_knee_mib": L4_L2_MIB_NOMINAL,
        },
        "ncu": {"ncu_available": False},
    }


def maybe_cooldown(be: DeviceBackend, sec: float = 6.0) -> None:
    snap = be.hw_snapshot()
    powers = snap.get("powers_w") or []
    if powers and powers[0] >= 70.0:
        time.sleep(sec)


def roofline_metrics(
    bh: int, t_len: int, w_tiles: int | None, ms: float, bw_stream: float, peak_tflops: float, bv: int = 128
) -> dict[str, float]:
    n_chunks = math.ceil(t_len / CHUNK)
    n_ch = bh * n_chunks
    sec = ms * 1e-3
    if w_tiles is None:
        delta_s = 0.0
    else:
        n_win = math.ceil(n_chunks / w_tiles)
        delta_s = (2.0 - 1.0 / n_win) * 65536.0 / w_tiles
    delta_vsplit = max(0, HEAD_DIM // bv - 1) * RECORD_BYTES
    bw_lower = (n_ch * (E2E_BYTES_LOWER + delta_s)) / sec / 1e9
    bw_upper = (n_ch * (E2E_BYTES_UPPER + delta_s + delta_vsplit)) / sec / 1e9
    mfu_k2 = (n_ch * K2_BF16_FLOPS) / (sec * peak_tflops * 1e12) * 100.0
    mfu_tot = (n_ch * (K1_DOT_FLOPS + K2_BF16_FLOPS)) / (sec * peak_tflops * 1e12) * 100.0
    return {
        "bw_lower_gbs": bw_lower,
        "bw_upper_gbs": bw_upper,
        "bw_lower_pct": bw_lower / bw_stream * 100.0,
        "bw_upper_pct": bw_upper / bw_stream * 100.0,
        "mfu_bf16_k2_pct": mfu_k2,
        "mfu_total_dot_pct": mfu_tot,
    }


def _merge_and_overlap(
    iv_a: list[tuple[float, float]], iv_b: list[tuple[float, float]]
) -> tuple[float, float, float]:
    def merge(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not ivs:
            return []
        ivs = sorted(ivs)
        res = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= res[-1][1]:
                res[-1] = (res[-1][0], max(res[-1][1], e))
            else:
                res.append((s, e))
        return res

    ma, mb = merge(iv_a), merge(iv_b)
    tot_a = sum(e - s for s, e in ma)
    tot_b = sum(e - s for s, e in mb)
    ov = 0.0
    i = j = 0
    while i < len(ma) and j < len(mb):
        lo, hi = max(ma[i][0], mb[j][0]), min(ma[i][1], mb[j][1])
        if hi > lo:
            ov += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return tot_a, tot_b, ov


def cupti_kernel_sum_ms(fn: Any, *, warmup: int = 3) -> dict[str, Any]:
    """Measure pure GPU kernel duration sum (Scope A2) via torch.profiler CUPTI Chrome trace."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    trace_path = f"/tmp/kda_cupti_{os.getpid()}_{time.time_ns()}.json"
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace_path)
    data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    Path(trace_path).unlink(missing_ok=True)
    total_us = 0.0
    kernel_count = 0
    for ev in data.get("traceEvents", []):
        if ev.get("cat") == "kernel":
            total_us += float(ev.get("dur", 0.0))
            kernel_count += 1
    return {"gpu_kernel_sum_ms": total_us / 1e3, "kernel_count": kernel_count}


def run_e1(
    be: DeviceBackend,
    hw: dict[str, Any],
    *,
    t_len: int,
    bh_list: list[int],
    w_tiles: int,
    bv: int,
    num_trials: int,
    warmup: int,
    iters: int,
    flush_bytes: int,
) -> list[dict[str, Any]]:
    rf = hw["empirical_roofline"]
    bw_stream = float(rf["bw_stream_gbs"])
    peak_bf16 = float(rf["peak_bf16_tflops"])
    print(
        f"\n=== E1: 58-SM Overlap Crossover (T={t_len}, W={w_tiles}, BV={bv}, "
        f"flush_l2={flush_bytes // (1024*1024)}MiB) ==="
    )
    header = (
        f"{'BH':>4} {'BH/SM':>5} {'K1(ms)':>8} {'K2(ms)':>8} {'SyncFull':>9} {'SyncRing':>9} "
        f"{'AsyncRing':>10} {'L2Win%':>8} {'Async%':>8} {'Tot%':>8} {'MFU_E2E':>8} {'Sprd%':>6}"
    )
    print(header)
    print("-" * len(header))

    num_chunks = math.ceil(t_len / CHUNK)
    num_windows = math.ceil(num_chunks / w_tiles)
    side = be.new_stream()
    events = [be.new_event(enable_timing=False) for _ in range(2 * num_windows + 1)]
    rows = []

    for bh in bh_list:
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_full = Workspace.allocate(bh, num_chunks, be.device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)

        st_k1 = be.bench_single(
            lambda: launch_k1(be, q, k, g, beta, ws_full, 0, num_chunks, 0),
            warmup=warmup,
            iters=max(15, iters // 2),
        )
        st_k2 = be.bench_single(
            lambda: launch_k2(be, v, beta, out, state, ws_full, 0, num_chunks, 0, init_zero=True, bv=bv),
            warmup=warmup,
            iters=max(15, iters // 2),
        )
        paired = be.bench_paired(
            {
                "sync_full": lambda: run_sync_full(be, q, k, v, g, beta, out, state, ws_full, bv=bv),
                "sync_ring": lambda: run_sync_ring(be, q, k, v, g, beta, out, state, ws_ring, w_tiles, bv=bv),
                "async_ring": lambda: run_async_ring(
                    be, q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events, bv=bv
                ),
            },
            num_trials=num_trials,
            warmup=warmup,
            iters=iters,
            flush_bytes=flush_bytes,
        )
        sf_ms = paired["sync_full"]["median_ms"]
        sr_ms = paired["sync_ring"]["median_ms"]
        ar_ms = paired["async_ring"]["median_ms"]
        l2_pct = (sf_ms - sr_ms) / sf_ms * 100.0
        async_pct = (sr_ms - ar_ms) / sr_ms * 100.0
        tot_pct = (sf_ms - ar_ms) / sf_ms * 100.0
        max_spread = max(paired[m]["spread_pct"] for m in ("sync_full", "sync_ring", "async_ring"))

        n_ch = bh * num_chunks
        k1_bw = (n_ch * K1_BYTES) / (st_k1["median_ms"] * 1e-3) / 1e9
        k2_bw_miss = (n_ch * K2_BYTES_HBM_MISS) / (st_k2["median_ms"] * 1e-3) / 1e9
        k2_bw_hit = (n_ch * K2_BYTES_L2_HIT) / (st_k2["median_ms"] * 1e-3) / 1e9
        k2_mfu_single = (n_ch * K2_BF16_FLOPS) / (st_k2["median_ms"] * 1e-3 * peak_bf16 * 1e12) * 100.0
        rf_ar = roofline_metrics(bh, t_len, w_tiles, ar_ms, bw_stream, peak_bf16, bv=bv)
        rf_sf = roofline_metrics(bh, t_len, None, sf_ms, bw_stream, peak_bf16, bv=bv)

        print(
            f"{bh:4d} {bh / L4_NUM_SMS:5.2f} {st_k1['median_ms']:8.3f} {st_k2['median_ms']:8.3f} "
            f"{sf_ms:9.3f} {sr_ms:9.3f} {ar_ms:10.3f} {l2_pct:+7.2f}% {async_pct:+7.2f}% "
            f"{tot_pct:+7.2f}% {rf_ar['mfu_bf16_k2_pct']:7.2f}% {max_spread:5.1f}%"
        )
        rows.append(
            {
                "bh": bh,
                "t": t_len,
                "w": w_tiles,
                "bh_per_sm": bh / L4_NUM_SMS,
                "k1": {k: v for k, v in st_k1.items() if k != "samples_ms"},
                "k2": {k: v for k, v in st_k2.items() if k != "samples_ms"},
                "k1_bw_gbs": k1_bw,
                "k1_bw_pct": k1_bw / bw_stream * 100.0,
                "k2_bw_miss_gbs": k2_bw_miss,
                "k2_bw_hit_gbs": k2_bw_hit,
                "k2_mfu_single_pct": k2_mfu_single,
                "paired": paired,
                "l2_win_pct": l2_pct,
                "async_gain_pct": async_pct,
                "total_gain_pct": tot_pct,
                "roofline_sync_full": rf_sf,
                "roofline_async_ring": rf_ar,
            }
        )
        del q, k, v, g, beta, out, state, ws_full, ws_ring
        be.empty_cache()
    return rows


def run_e1b_cupti_and_ptx(be: DeviceBackend, *, t_len: int = E1_T_MAIN, w_tiles: int = E1_W, bv: int = 128) -> dict[str, Any]:
    print(f"\n=== E1b: Triton PTX/Register Audit & CUPTI Concurrency Proof (T={t_len}, W={w_tiles}, BV={bv}) ===")
    bh_list = [8, 32, 58]
    num_chunks = math.ceil(t_len / CHUNK)
    num_win = math.ceil(num_chunks / w_tiles)
    side = be.new_stream()
    events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
    rows = []
    compile_meta: dict[str, Any] = {}

    for bh in bh_list:
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)

        if not compile_meta:
            k1c = launch_k1(be, q, k, g, beta, ws_ring, 0, w_tiles, 0)
            k2c = launch_k2(be, v, beta, out, state, ws_ring, 0, w_tiles, 0, init_zero=True, bv=bv)
            compile_meta = {"k1": inspect_triton_compiled(k1c), "k2": inspect_triton_compiled(k2c)}
            print(f"  [PTX/Compile] K1={compile_meta['k1']} | K2={compile_meta['k2']}")

        for _ in range(3):
            run_async_ring(be, q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events, bv=bv)
        be.synchronize()

        trace_path = f"/tmp/kda_l4_e1b_bh{bh}.json"
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            run_async_ring(be, q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events, bv=bv)
            be.synchronize()
        prof.export_chrome_trace(trace_path)
        trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
        Path(trace_path).unlink(missing_ok=True)

        k1_ivs, k2_ivs = [], []
        k1_streams, k2_streams = set(), set()
        unexpected_aten = []
        for ev in trace.get("traceEvents", []):
            if ev.get("cat") == "kernel":
                name = ev.get("name", "")
                ts, dur = float(ev.get("ts", 0.0)), float(ev.get("dur", 0.0))
                sid = str(ev.get("args", {}).get("stream", ev.get("tid", "")))
                if "_k1_prepare_kernel" in name:
                    k1_ivs.append((ts, ts + dur))
                    k1_streams.add(sid)
                elif "_k2_recurrence_kernel" in name:
                    k2_ivs.append((ts, ts + dur))
                    k2_streams.add(sid)
                elif any(bad in name.lower() for bad in ("cublas", "cutlass", "gemm", "cumsum")):
                    unexpected_aten.append(name)

        k1_us, k2_us, ov_us = _merge_and_overlap(k1_ivs, k2_ivs)
        ov_pct = (ov_us / k1_us * 100.0) if k1_us > 0 else 0.0
        distinct = bool(k1_streams and k2_streams and k1_streams.isdisjoint(k2_streams))
        g2_ok = bool(k1_ivs and k2_ivs and distinct and not unexpected_aten)
        print(
            f"  BH={bh:2d} ({bh / L4_NUM_SMS:.2f}x SMs): K1={k1_us:8.1f}us K2={k2_us:8.1f}us "
            f"Overlap={ov_us:8.1f}us ({ov_pct:5.1f}% of K1) | streams={sorted(k1_streams)}/{sorted(k2_streams)} "
            f"| G2={'PASS' if g2_ok else 'FAIL'}"
        )
        rows.append(
            {
                "bh": bh,
                "k1_us": k1_us,
                "k2_us": k2_us,
                "overlap_us": ov_us,
                "overlap_pct_of_k1": ov_pct,
                "k1_streams": sorted(k1_streams),
                "k2_streams": sorted(k2_streams),
                "distinct_streams": distinct,
                "unexpected_fallback_count": len(unexpected_aten),
                "g2_dispatch_ok": g2_ok,
            }
        )
        del q, k, v, g, beta, out, state, ws_ring
        be.empty_cache()

    return {"compile_meta": compile_meta, "rows": rows, "g2_all_pass": all(r["g2_dispatch_ok"] for r in rows)}


def run_e2(
    be: DeviceBackend,
    hw: dict[str, Any],
    *,
    bh_list: list[int],
    t_len: int,
    w_list: list[int],
    bv: int,
    num_trials: int,
    warmup: int,
    iters: int,
    flush_bytes: int,
) -> dict[str, Any]:
    l2_mib = float(hw["empirical_roofline"].get("estimated_l2_knee_mib") or L4_L2_MIB_NOMINAL)
    num_chunks = math.ceil(t_len / CHUNK)
    side = be.new_stream()
    out_all: dict[str, Any] = {}

    for bh in bh_list:
        print(f"\n=== E2: L2 Residency Sweep (BH={bh}, T={t_len}, L2={l2_mib:.0f} MiB, paired per W) ===")
        header = (
            f"{'W':>4} {'RingMiB':>8} {'Ring/L2':>8} {'dB_S':>7} {'SyncFull':>9} "
            f"{'SyncRing':>9} {'AsyncRing':>10} {'L2Win%':>8} {'Async%':>8} {'Tot%':>8}"
        )
        print(header)
        print("-" * len(header))
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_full = Workspace.allocate(bh, num_chunks, be.device)
        rows = []

        for w_tiles in w_list:
            num_win = math.ceil(num_chunks / w_tiles)
            events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
            ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)
            ring_mib = bh * (2 * w_tiles) * RECORD_BYTES / (1024.0 * 1024.0)
            delta_s = (2.0 - 1.0 / num_win) * 65536.0 / w_tiles

            paired = be.bench_paired(
                {
                    "sync_full": lambda: run_sync_full(be, q, k, v, g, beta, out, state, ws_full, bv=bv),
                    "sync_ring": lambda: run_sync_ring(be, q, k, v, g, beta, out, state, ws_ring, w_tiles, bv=bv),
                    "async_ring": lambda: run_async_ring(
                        be, q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events, bv=bv
                    ),
                },
                num_trials=num_trials,
                warmup=warmup,
                iters=iters,
                flush_bytes=flush_bytes,
            )
            sf_ms = paired["sync_full"]["median_ms"]
            sr_ms = paired["sync_ring"]["median_ms"]
            ar_ms = paired["async_ring"]["median_ms"]
            l2_pct = (sf_ms - sr_ms) / sf_ms * 100.0
            async_pct = (sr_ms - ar_ms) / sr_ms * 100.0
            tot_pct = (sf_ms - ar_ms) / sf_ms * 100.0
            print(
                f"{w_tiles:4d} {ring_mib:8.2f} {ring_mib / l2_mib:7.2f}x {delta_s:7.0f} "
                f"{sf_ms:9.3f} {sr_ms:9.3f} {ar_ms:10.3f} {l2_pct:+7.2f}% {async_pct:+7.2f}% {tot_pct:+7.2f}%"
            )
            rows.append(
                {
                    "bh": bh,
                    "w": w_tiles,
                    "num_windows": num_win,
                    "ring_mib": ring_mib,
                    "ring_to_l2": ring_mib / l2_mib,
                    "delta_s_bytes": delta_s,
                    "paired": paired,
                    "l2_win_pct": l2_pct,
                    "async_gain_pct": async_pct,
                    "total_gain_pct": tot_pct,
                }
            )
            del ws_ring
            be.empty_cache()

        best_row = min(rows, key=lambda r: r["paired"]["async_ring"]["median_ms"])
        out_all[str(bh)] = {"rows": rows, "best_w": best_row["w"]}
        del q, k, v, g, beta, out, state, ws_full
        be.empty_cache()
        maybe_cooldown(be)
    return out_all


def run_e3_single_point(be: DeviceBackend, bh: int, t_len: int, w_tiles: int, mode: str, bv: int) -> dict[str, Any]:
    num_chunks = math.ceil(t_len / CHUNK)
    num_win = math.ceil(num_chunks / w_tiles)
    gc.collect()
    be.empty_cache()
    be.reset_peak_memory_stats()
    try:
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        if mode == "sync-full":
            ws = Workspace.allocate(bh, num_chunks, be.device)
            fn = lambda: run_sync_full(be, q, k, v, g, beta, out, state, ws, bv=bv)
        else:
            ws = Workspace.allocate(bh, 2 * w_tiles, be.device)
            side = be.new_stream()
            events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
            fn = lambda: run_async_ring(be, q, k, v, g, beta, out, state, ws, w_tiles, side, events, bv=bv)
        fn()
        be.synchronize()
        s0, e0 = be.new_event(enable_timing=True), be.new_event(enable_timing=True)
        s0.record()
        fn()
        e0.record()
        be.synchronize()
        ms = float(s0.elapsed_time(e0))
        return {
            "status": "OK",
            "ms": ms,
            "tok_per_s": t_len / (ms * 1e-3),
            "alloc_mib": be.max_memory_allocated_mib(),
            "reserved_mib": be.max_memory_reserved_mib(),
            "phys_used_mib": be.mem_get_info_mib()["used_mib"],
        }
    except Exception as exc:
        msg = str(exc).lower()
        st = "OOM" if ("out of memory" in msg or "oom" in msg) else f"ERR:{msg[:32]}"
        return {"status": st, "error": str(exc)[:200]}
    finally:
        gc.collect()
        be.empty_cache()


def run_e3(be: DeviceBackend, *, w_tiles: int, bv: int) -> dict[str, list[dict[str, Any]]]:
    lanes = [("main_bh32", E3_MAIN_BH, list(E3_MAIN_T_SWEEP)), ("lane_1m_bh16", E3_1M_BH, list(E3_1M_T_SWEEP))]
    out_lanes: dict[str, list[dict[str, Any]]] = {}
    script = str(Path(__file__).resolve())

    for lane_name, bh, t_list in lanes:
        print(f"\n=== E3: 22.03 GiB Usable GDDR6 Scaling ({lane_name}: BH={bh}, W={w_tiles}) ===")
        header = (
            f"{'T':>8} {'SF_WS(GiB)':>10} {'SF_Alloc':>9} {'SF_Resv':>9} {'AR_WS(MiB)':>10} "
            f"{'AR_Alloc':>9} {'AR_Resv':>9} {'AR_tok/s':>10} {'Status':>12}"
        )
        print(header)
        print("-" * len(header))
        rows = []
        for t_len in t_list:
            num_chunks = math.ceil(t_len / CHUNK)
            sf_ws_gib = bh * num_chunks * RECORD_BYTES / (1024.0**3)
            ar_ws_mib = bh * (2 * w_tiles) * RECORD_BYTES / (1024.0**2)
            use_subproc = t_len >= 458752  # Isolate extreme points near 22.03 GiB cliff

            def run_mode(mode: str) -> dict[str, Any]:
                if not use_subproc:
                    res = run_e3_single_point(be, bh, t_len, w_tiles, mode, bv)
                    gc.collect()
                    be.empty_cache()
                    return res
                # Release all cached parent allocator blocks before spawning isolated child
                gc.collect()
                be.empty_cache()
                env = dict(os.environ)
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                proc = subprocess.run(
                    [
                        sys.executable,
                        script,
                        "--device",
                        be.kind,
                        "--e3-point",
                        f"{bh},{t_len},{w_tiles},{mode},{bv}",
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=180,
                )
                for line in reversed(proc.stdout.splitlines()):
                    if line.startswith("E3_POINT_JSON "):
                        return json.loads(line[len("E3_POINT_JSON ") :])
                return {"status": "OOM" if "out of memory" in proc.stderr.lower() else "ERR", "error": proc.stderr[-200:]}

            sf_r = run_mode("sync-full")
            ar_r = run_mode("async-ring")
            sf_a = f"{sf_r['alloc_mib']/1024:.2f}GiB" if sf_r["status"] == "OK" else "OOM"
            sf_rv = f"{sf_r['reserved_mib']/1024:.2f}GiB" if sf_r["status"] == "OK" else "OOM"
            ar_a = f"{ar_r['alloc_mib']/1024:.2f}GiB" if ar_r["status"] == "OK" else "OOM"
            ar_rv = f"{ar_r['reserved_mib']/1024:.2f}GiB" if ar_r["status"] == "OK" else "OOM"
            ar_tps = f"{ar_r['tok_per_s']:10.0f}" if ar_r["status"] == "OK" else f"{'OOM':>10}"
            print(
                f"{t_len:8d} {sf_ws_gib:10.2f} {sf_a:>9} {sf_rv:>9} {ar_ws_mib:10.2f} "
                f"{ar_a:>9} {ar_rv:>9} {ar_tps} {sf_r['status'] + '/' + ar_r['status']:>12}"
            )
            rows.append(
                {
                    "bh": bh,
                    "t": t_len,
                    "isolated_subprocess": use_subproc,
                    "sync_full_ws_gib": sf_ws_gib,
                    "async_ring_ws_mib": ar_ws_mib,
                    "sync_full": sf_r,
                    "async_ring": ar_r,
                }
            )
        out_lanes[lane_name] = rows
    return out_lanes


def run_e4(
    be: DeviceBackend,
    *,
    shapes: list[tuple[int, int]],
    w_tiles: int,
    bv: int,
    num_trials: int,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    print("\n=== E4: Symmetric 3-Scope Fair Comparison vs fla.ops.kda.chunk_kda ===")
    q0, k0, v0, g0, b0 = make_inputs_inplace_bf16(4, 256, be.device)
    ref_o, ref_s = kda_token_ref(q0, k0, v0, g0, b0)

    fla_fn = None
    fla_info: dict[str, Any] = {"available": False}
    try:
        import fla
        from fla.ops.kda import chunk_kda

        qf = q0.transpose(0, 1).unsqueeze(0).contiguous()
        kf = k0.transpose(0, 1).unsqueeze(0).contiguous()
        vf = v0.transpose(0, 1).unsqueeze(0).contiguous()
        gf = g0.transpose(0, 1).unsqueeze(0).contiguous()
        bf = b0.transpose(0, 1).unsqueeze(0).contiguous()
        o_fla, _ = chunk_kda(qf, kf, vf, gf, bf, scale=1.0, output_final_state=True, use_qk_l2norm_in_kernel=False)
        be.synchronize()
        fla_err = (o_fla.squeeze(0).transpose(0, 1).float() - ref_o).abs().max().item()
        fla_info = {
            "available": True,
            "version": getattr(fla, "__version__", "unknown"),
            "parity_out_max": fla_err,
            "compatible": fla_err <= TIER_B_BF16_OUT_MAX,
        }
        if fla_info["compatible"]:
            fla_fn = chunk_kda
            print(f"  [fla {fla_info['version']}] Parity PASS (out_max={fla_err:.3e})")
    except Exception as exc:
        fla_info = {"available": False, "reason": str(exc)[:240]}
        print(f"  [fla] Unavailable: {fla_info['reason']}")

    del q0, k0, v0, g0, b0, ref_o, ref_s
    be.empty_cache()

    header = (
        f"{'BH':>4} {'T':>7} {'fla_A1':>8} {'AR_A1':>8} {'Spd_A1':>7} {'AR_Pre':>8} "
        f"{'fla_A2':>8} {'AR_A2':>8} {'AR_B':>8} {'fla_Inc':>8} {'AR_Inc':>8}"
    )
    print(header)
    print("-" * len(header))

    side = be.new_stream()
    rows = []
    for bh, t_len in shapes:
        num_chunks = math.ceil(t_len / CHUNK)
        num_win = math.ceil(num_chunks / w_tiles)
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        q_bthd = q.transpose(0, 1).unsqueeze(0).contiguous()
        k_bthd = k.transpose(0, 1).unsqueeze(0).contiguous()
        v_bthd = v.transpose(0, 1).unsqueeze(0).contiguous()
        g_bthd = g.transpose(0, 1).unsqueeze(0).contiguous()
        b_bth = beta.transpose(0, 1).unsqueeze(0).contiguous()

        out_pre = torch.empty_like(q)
        st_pre = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_pre = Workspace.allocate(bh, 2 * w_tiles, be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]

        # Scope A1: symmetric in-loop allocation on native contiguous inputs
        def ours_ar_a1() -> tuple[torch.Tensor, torch.Tensor]:
            o = torch.empty_like(q)
            s = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
            ws = Workspace.allocate(bh, 2 * w_tiles, be.device)
            run_async_ring(be, q, k, v, g, beta, o, s, ws, w_tiles, side, events, bv=bv)
            return o, s

        def ours_sf_a1() -> tuple[torch.Tensor, torch.Tensor]:
            o = torch.empty_like(q)
            s = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
            ws = Workspace.allocate(bh, num_chunks, be.device)
            run_sync_full(be, q, k, v, g, beta, o, s, ws, bv=bv)
            return o, s

        # Scope B: identical [1, T, H, D] zero-copy input & output + in-loop allocation
        def ours_ar_b() -> tuple[torch.Tensor, torch.Tensor]:
            o = torch.empty_like(q_bthd)
            s = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
            ws = Workspace.allocate(bh, 2 * w_tiles, be.device)
            run_async_ring(be, q_bthd, k_bthd, v_bthd, g_bthd, b_bth, o, s, ws, w_tiles, side, events, bv=bv)
            return o, s

        fns: dict[str, Any] = {
            "ours_ar_a1": ours_ar_a1,
            "ours_ar_prealloc": lambda: run_async_ring(
                be, q, k, v, g, beta, out_pre, st_pre, ws_pre, w_tiles, side, events, bv=bv
            ),
            "ours_ar_b": ours_ar_b,
        }
        # Avoid holding an extra 3.4+ GiB SyncFull WS buffer alongside 10+ GiB fla peak at T>=128K on 22.03 GiB L4
        if t_len < 131072:
            fns["ours_sf_a1"] = ours_sf_a1
        if fla_fn is not None:
            fns["fla_a1_b"] = lambda: fla_fn(
                q_bthd, k_bthd, v_bthd, g_bthd, b_bth, scale=1.0, output_final_state=True, use_qk_l2norm_in_kernel=False
            )

        paired = be.bench_paired(fns, num_trials=num_trials, warmup=warmup, iters=iters)

        # Measure slow PyTorch chunk64 reference separately (1 warmup + 3 iters) on T <= 32768
        # so it never stalls 70x paired loops or triggers OOM/Colab disconnects at 128K.
        if t_len <= 32768:
            st_pt = be.bench_single(
                lambda: pytorch_chunked_kda_bh(q, k, v, g, beta, chunk_size=64),
                warmup=1,
                iters=3,
            )
            paired["pytorch_chunk64_a1"] = {k: v for k, v in st_pt.items() if k != "samples_ms"}

        # Scope A2: CUPTI pure GPU kernel-time sum
        a2_ar = cupti_kernel_sum_ms(fns["ours_ar_prealloc"])
        a2_fla = cupti_kernel_sum_ms(fns["fla_a1_b"]) if fla_fn is not None else None

        # Unified 3-metric memory probe (reset AFTER make_inputs)
        del out_pre, st_pre, ws_pre
        be.empty_cache()

        def mem_probe(target: str) -> dict[str, Any]:
            gc.collect()
            be.empty_cache()
            base_mib = float(be.mod.memory_allocated(be.device)) / (1024.0 * 1024.0)
            be.reset_peak_memory_stats()
            try:
                if target == "fla" and fla_fn is not None:
                    _ = fla_fn(
                        q_bthd, k_bthd, v_bthd, g_bthd, b_bth, scale=1.0, output_final_state=True, use_qk_l2norm_in_kernel=False
                    )
                elif target == "ar_b":
                    _ = ours_ar_b()
                elif target == "sf_a1":
                    _ = ours_sf_a1()
                be.synchronize()
                tot_mib = be.max_memory_allocated_mib()
                return {
                    "inc_alloc_mib": max(0.0, tot_mib - base_mib),
                    "total_alloc_mib": tot_mib,
                    "reserved_mib": be.max_memory_reserved_mib(),
                    "phys_used_mib": be.mem_get_info_mib()["used_mib"],
                }
            except Exception as exc:
                return {"inc_alloc_mib": -1.0, "oom": True, "error": str(exc)[:160]}
            finally:
                gc.collect()
                be.empty_cache()

        mem_ar = mem_probe("ar_b")
        mem_sf = mem_probe("sf_a1")
        mem_fla = mem_probe("fla") if fla_fn is not None else None

        ar_a1 = paired["ours_ar_a1"]["median_ms"]
        ar_pre = paired["ours_ar_prealloc"]["median_ms"]
        ar_b = paired["ours_ar_b"]["median_ms"]
        fla_ms = paired["fla_a1_b"]["median_ms"] if "fla_a1_b" in paired else None
        spd_a1 = f"{fla_ms / ar_a1:6.2f}x" if fla_ms is not None else "    N/A"
        fla_s = f"{fla_ms:8.3f}" if fla_ms is not None else f"{'N/A':>8}"
        fla_a2_s = f"{a2_fla['gpu_kernel_sum_ms']:8.3f}" if a2_fla is not None else f"{'N/A':>8}"
        fla_inc_s = f"{mem_fla['inc_alloc_mib']:8.1f}" if mem_fla is not None else f"{'N/A':>8}"
        print(
            f"{bh:4d} {t_len:7d} {fla_s} {ar_a1:8.3f} {spd_a1} {ar_pre:8.3f} "
            f"{fla_a2_s} {a2_ar['gpu_kernel_sum_ms']:8.3f} {ar_b:8.3f} {fla_inc_s} {mem_ar['inc_alloc_mib']:8.1f}"
        )
        rows.append(
            {
                "bh": bh,
                "t": t_len,
                "paired": paired,
                "scope_a2_cupti": {"ours_ar": a2_ar, "fla": a2_fla},
                "speedup_vs_fla_a1": (fla_ms / ar_a1) if fla_ms is not None else None,
                "speedup_vs_fla_b": (fla_ms / ar_b) if fla_ms is not None else None,
                "speedup_vs_fla_a2_cupti": (
                    a2_fla["gpu_kernel_sum_ms"] / a2_ar["gpu_kernel_sum_ms"]
                )
                if a2_fla is not None and a2_ar["gpu_kernel_sum_ms"] > 0
                else None,
                "mem_fla": mem_fla,
                "mem_ar_b": mem_ar,
                "mem_sf_a1": mem_sf,
            }
        )
        del q, k, v, g, beta, q_bthd, k_bthd, v_bthd, g_bthd, b_bth
        be.empty_cache()
        maybe_cooldown(be)

    return {"fla_info": fla_info, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["auto", "cuda", "npu"])
    ap.add_argument("--hw-profile", default="kernel/l4_hw_profile.json")
    ap.add_argument("--only", default="all", choices=["all", "e1", "e1b", "e2", "e3", "e4"])
    ap.add_argument("--bv", type=int, default=128)
    ap.add_argument("--w", type=int, default=0)
    ap.add_argument("--flush-l2", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--e3-point", default="")
    ap.add_argument("--out", default="kernel/l4_v2_results.json")
    args = ap.parse_args()

    be = DeviceBackend.create(args.device)
    if args.e3_point:
        bh_s, t_s, w_s, mode, bv_s = args.e3_point.split(",")
        res = run_e3_single_point(be, int(bh_s), int(t_s), int(w_s), mode, int(bv_s))
        print("E3_POINT_JSON " + json.dumps(res))
        return 0

    hw = load_hw_profile(Path(args.hw_profile))
    num_trials = 3 if args.quick else NUM_TRIALS
    warmup = 10 if args.quick else WARMUP
    iters = 20 if args.quick else ITERS
    l2_mib = int(hw["empirical_roofline"].get("estimated_l2_knee_mib") or L4_L2_MIB_NOMINAL)
    flush_bytes = (2 * l2_mib * 1024 * 1024) if args.flush_l2 else 0

    hw_before = be.hw_snapshot()
    results: dict[str, Any] = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": be.kind,
            "device_name": be.device_name(),
            "bv": args.bv,
            "flush_l2_mib": flush_bytes // (1024 * 1024),
            "num_trials": num_trials,
            "warmup": warmup,
            "iters": iters,
            "bench_spec_sha256": sha256_file(ROOT / "optimization/kda_l4/bench_spec.py"),
            "original_sha256": sha256_file(ROOT / "optimization/kda_l4/original_kda_l4.py"),
            "software": get_software_versions(),
        },
        "hw_profile": hw.get("empirical_roofline", {}),
        "hw_before": hw_before,
    }

    if args.only in ("all", "e1"):
        results["e1_t8k_parity"] = run_e1(
            be, hw, t_len=E1_T_PARITY, bh_list=list(E1_BH_SWEEP), w_tiles=E1_W, bv=args.bv,
            num_trials=num_trials, warmup=warmup, iters=iters, flush_bytes=flush_bytes,
        )
        maybe_cooldown(be)
        results["e1_t32k_main"] = run_e1(
            be, hw, t_len=E1_T_MAIN, bh_list=list(E1_BH_SWEEP), w_tiles=E1_W, bv=args.bv,
            num_trials=num_trials, warmup=warmup, iters=iters, flush_bytes=flush_bytes,
        )

    g2_ok = True
    if args.only in ("all", "e1b"):
        results["e1b"] = run_e1b_cupti_and_ptx(be, t_len=E1_T_MAIN, w_tiles=E1_W, bv=args.bv)
        g2_ok = bool(results["e1b"]["g2_all_pass"])

    best_w = args.w if args.w > 0 else E1_W
    if args.only in ("all", "e2"):
        results["e2"] = run_e2(
            be, hw, bh_list=list(E2_BH_LIST), t_len=E2_T, w_list=list(E2_W_SWEEP), bv=args.bv,
            num_trials=num_trials, warmup=warmup, iters=iters, flush_bytes=flush_bytes,
        )
        if args.w <= 0:
            best_w = int(results["e2"].get("32", {}).get("best_w", E1_W))

    if args.only in ("all", "e3"):
        results["e3"] = run_e3(be, w_tiles=best_w, bv=args.bv)

    if args.only in ("all", "e4"):
        results["e4"] = run_e4(
            be, shapes=list(G4_L4_HEADLINE_SHAPES), w_tiles=best_w, bv=args.bv,
            num_trials=num_trials, warmup=warmup, iters=iters,
        )

    results["hw_after"] = be.hw_snapshot()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved L4 results to {out_p}")
    print(
        "VERIFY_JSON "
        + json.dumps({"level": "LV2", "hw": "NVIDIA_L4", "only": args.only, "g2_dispatch_ok": g2_ok, "pass": g2_ok})
    )
    return 0 if g2_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
