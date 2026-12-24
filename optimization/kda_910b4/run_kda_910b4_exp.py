#!/usr/bin/env python3
"""Controlled Ascend 910B4 KDA E1–E4 + E1b msprof benchmark suite (DESIGN v2).

Implements:
  - E1  : AI Core overlap crossover across BH (20 AIC) at T=8192 (L4 parity) & T=32768
  - E1b : Clean unprofiled-by-torch runner for external `msprof --aic-metrics=PipeUtilization`
          plus `--parse-msprof <dir>` CSV analyzer (real overlap%, Stream-ID check, G2 dispatch)
  - E2  : L2 Cache residency sweep across W in {4..512} at BH in {16, 20}, paired with SyncFull at EVERY W
  - E3  : 32 GiB HBM2e long-context scaling & OOM boundary (BH=32 32K->704K + BH=16 512K->1M)
          using in-place BF16 allocation and reporting allocated / reserved / physical HBM
  - E4  : Fair external comparison (Tier 1 vectorized PyTorch NPU chunked + optional Tier 2 fla)
          reporting Scope A (preallocated hot path) & Scope B (E2E [B,T,H,D] + alloc) + 3 memory metrics
"""

from __future__ import annotations

import argparse
import csv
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
sys.path.insert(0, str(ROOT / "optimization" / "kda_910b4"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_910b4" / "baseline"))

from bench_spec import (  # noqa: E402
    CHUNK,
    E1_BH_SWEEP,
    E1_T_MAIN,
    E1_T_PARITY_L4,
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
    G4_HEADLINE_SHAPES,
    HEAD_DIM,
    ITERS,
    K1_BYTES,
    K1_DOT_FLOPS,
    K2_BF16_FLOPS,
    K2_BYTES_HBM_MISS,
    K2_BYTES_L2_HIT,
    NUM_TRIALS,
    RECORD_BYTES,
    TIER_B_BF16_OUT_MAX,
    TIER_B_BF16_S_MAX,
    WARMUP,
    sha256_file,
)
from device_backend import DeviceBackend, get_software_versions  # noqa: E402
from original_kda_910b4 import (  # noqa: E402
    Workspace,
    kda_token_ref,
    launch_k1,
    launch_k2,
    make_inputs_inplace_bf16,
    run_async_ring,
    run_sync_full,
    run_sync_ring,
)
from pytorch_npu_chunked import (  # noqa: E402
    pytorch_chunked_kda_bh,
    pytorch_chunked_kda_bthd,
)


def load_hw_profile(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "empirical_roofline": {
            "bw_stream_gbs": 617.2,
            "peak_bf16_tflops": 234.3,
            "ridge_flops_per_byte": 379.6,
            "estimated_l2_knee_mib": 96,
        }
    }


def roofline_metrics(
    bh: int, t_len: int, w_tiles: int | None, ms: float, bw_stream: float, peak_tflops: float
) -> dict[str, float]:
    n_chunks = math.ceil(t_len / CHUNK)
    n_ch = bh * n_chunks
    sec = ms * 1e-3
    if w_tiles is None:
        delta_s = 0.0
    else:
        n_win = math.ceil(n_chunks / w_tiles)
        delta_s = (2.0 - 1.0 / n_win) * 65536.0 / w_tiles
    bw_lower = (n_ch * (E2E_BYTES_LOWER + delta_s)) / sec / 1e9
    bw_upper = (n_ch * (E2E_BYTES_UPPER + delta_s)) / sec / 1e9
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


def run_e1(
    be: DeviceBackend,
    hw: dict[str, Any],
    *,
    t_len: int,
    bh_list: list[int],
    w_tiles: int,
    bv: int,
    multibuffer: bool | None,
    num_trials: int,
    warmup: int,
    iters: int,
    flush_bytes: int,
    num_cores: int = 20,
) -> list[dict[str, Any]]:
    rf = hw["empirical_roofline"]
    bw_stream = float(rf["bw_stream_gbs"])
    peak_bf16 = float(rf["peak_bf16_tflops"])
    print(
        f"\n=== E1: AI Core Overlap Crossover (T={t_len}, W={w_tiles}, BV={bv}, "
        f"cores={num_cores}, flush_l2={flush_bytes // (1024*1024)}MiB) ==="
    )
    header = (
        f"{'BH':>4} {'BH/C':>5} {'K1(ms)':>8} {'K2(ms)':>8} {'SyncFull':>9} {'SyncRing':>9} "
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

        # Diagnostic standalone K1 / K2 (handle Triton-Ascend CV-workspace OOM on large full grid gracefully)
        k1_oom = False
        try:
            st_k1 = be.bench_single(
                lambda: launch_k1(be, q, k, g, beta, ws_full, 0, num_chunks, 0, multibuffer=multibuffer),
                warmup=warmup,
                iters=max(15, iters // 2),
            )
        except Exception as exc:
            k1_oom = True
            st_k1 = {"median_ms": float("nan"), "status": "OOM", "error": str(exc)[:200]}
            be.empty_cache()

        try:
            st_k2 = be.bench_single(
                lambda: launch_k2(
                    be,
                    v,
                    beta,
                    out,
                    state,
                    ws_full,
                    0,
                    num_chunks,
                    0,
                    init_zero=True,
                    bv=bv,
                    multibuffer=multibuffer,
                ),
                warmup=warmup,
                iters=max(15, iters // 2),
            )
        except Exception as exc:
            st_k2 = {"median_ms": float("nan"), "status": "OOM", "error": str(exc)[:200]}
            be.empty_cache()

        # Interleaved paired measurement (drop sync_full if full-grid K1 OOMed, still measure ring modes!)
        mode_fns: dict[str, Any] = {}
        if not k1_oom:
            mode_fns["sync_full"] = lambda: run_sync_full(
                be, q, k, v, g, beta, out, state, ws_full, bv=bv, multibuffer=multibuffer
            )
        mode_fns["sync_ring"] = lambda: run_sync_ring(
            be, q, k, v, g, beta, out, state, ws_ring, w_tiles, bv=bv, multibuffer=multibuffer
        )
        mode_fns["async_ring"] = lambda: run_async_ring(
            be,
            q,
            k,
            v,
            g,
            beta,
            out,
            state,
            ws_ring,
            w_tiles,
            side,
            events,
            bv=bv,
            multibuffer=multibuffer,
        )
        if k1_oom:
            del ws_full
            ws_full = None
            be.empty_cache()

        paired = be.bench_paired(
            mode_fns,
            num_trials=num_trials,
            warmup=warmup,
            iters=iters,
            flush_bytes=flush_bytes,
        )

        sf_ms = paired["sync_full"]["median_ms"] if "sync_full" in paired else None
        sr_ms = paired["sync_ring"]["median_ms"]
        ar_ms = paired["async_ring"]["median_ms"]
        l2_pct = ((sf_ms - sr_ms) / sf_ms * 100.0) if sf_ms is not None else None
        async_pct = (sr_ms - ar_ms) / sr_ms * 100.0
        tot_pct = ((sf_ms - ar_ms) / sf_ms * 100.0) if sf_ms is not None else None
        max_spread = max(paired[m]["spread_pct"] for m in paired)

        n_ch = bh * num_chunks
        k1_bw_gbs = ((n_ch * K1_BYTES) / (st_k1["median_ms"] * 1e-3) / 1e9) if not k1_oom else None
        k2_bw_miss_gbs = (
            ((n_ch * K2_BYTES_HBM_MISS) / (st_k2["median_ms"] * 1e-3) / 1e9)
            if not math.isnan(st_k2["median_ms"])
            else None
        )
        k2_bw_hit_gbs = (
            ((n_ch * K2_BYTES_L2_HIT) / (st_k2["median_ms"] * 1e-3) / 1e9)
            if not math.isnan(st_k2["median_ms"])
            else None
        )
        k2_mfu_single = (
            ((n_ch * K2_BF16_FLOPS) / (st_k2["median_ms"] * 1e-3 * peak_bf16 * 1e12) * 100.0)
            if not math.isnan(st_k2["median_ms"])
            else None
        )

        rf_ar = roofline_metrics(bh, t_len, w_tiles, ar_ms, bw_stream, peak_bf16)
        rf_sf = roofline_metrics(bh, t_len, None, sf_ms, bw_stream, peak_bf16) if sf_ms is not None else None

        k1_s = f"{st_k1['median_ms']:8.3f}" if not k1_oom else f"{'OOM':>8}"
        k2_s = f"{st_k2['median_ms']:8.3f}" if not math.isnan(st_k2["median_ms"]) else f"{'OOM':>8}"
        sf_s = f"{sf_ms:9.3f}" if sf_ms is not None else f"{'OOM':>9}"
        l2_s = f"{l2_pct:+7.2f}%" if l2_pct is not None else f"{'OOM':>8}"
        tot_s = f"{tot_pct:+7.2f}%" if tot_pct is not None else f"{'OOM':>8}"
        print(
            f"{bh:4d} {bh / num_cores:5.2f} {k1_s} {k2_s} "
            f"{sf_s} {sr_ms:9.3f} {ar_ms:10.3f} {l2_s} {async_pct:+7.2f}% "
            f"{tot_s} {rf_ar['mfu_bf16_k2_pct']:7.2f}% {max_spread:5.1f}%"
        )
        rows.append(
            {
                "bh": bh,
                "t": t_len,
                "w": w_tiles,
                "bh_per_core": bh / num_cores,
                "k1": st_k1,
                "k2": st_k2,
                "k1_bw_gbs": k1_bw_gbs,
                "k1_bw_pct": (k1_bw_gbs / bw_stream * 100.0) if k1_bw_gbs is not None else None,
                "k2_bw_miss_gbs": k2_bw_miss_gbs,
                "k2_bw_hit_gbs": k2_bw_hit_gbs,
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


def run_e2(
    be: DeviceBackend,
    hw: dict[str, Any],
    *,
    bh_list: list[int],
    t_len: int,
    w_list: list[int],
    bv: int,
    multibuffer: bool | None,
    num_trials: int,
    warmup: int,
    iters: int,
    flush_bytes: int,
) -> dict[str, Any]:
    l2_mib = float(hw["empirical_roofline"].get("estimated_l2_knee_mib") or 96)
    num_chunks = math.ceil(t_len / CHUNK)
    side = be.new_stream()
    all_bh: dict[str, Any] = {}

    for bh in bh_list:
        print(f"\n=== E2: L2 Residency Sweep (BH={bh}, T={t_len}, L2_knee={l2_mib:.0f} MiB, paired per W) ===")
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
            num_windows = math.ceil(num_chunks / w_tiles)
            events = [be.new_event(enable_timing=False) for _ in range(2 * num_windows + 1)]
            ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)
            ring_mib = bh * (2 * w_tiles) * RECORD_BYTES / (1024.0 * 1024.0)
            delta_s = (2.0 - 1.0 / num_windows) * 65536.0 / w_tiles

            paired = be.bench_paired(
                {
                    "sync_full": lambda: run_sync_full(
                        be, q, k, v, g, beta, out, state, ws_full, bv=bv, multibuffer=multibuffer
                    ),
                    "sync_ring": lambda: run_sync_ring(
                        be, q, k, v, g, beta, out, state, ws_ring, w_tiles, bv=bv, multibuffer=multibuffer
                    ),
                    "async_ring": lambda: run_async_ring(
                        be,
                        q,
                        k,
                        v,
                        g,
                        beta,
                        out,
                        state,
                        ws_ring,
                        w_tiles,
                        side,
                        events,
                        bv=bv,
                        multibuffer=multibuffer,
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
                    "num_windows": num_windows,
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
        all_bh[str(bh)] = {"rows": rows, "best_w": best_row["w"]}
        del q, k, v, g, beta, out, state, ws_full
        be.empty_cache()
    return all_bh


def run_e3(
    be: DeviceBackend,
    *,
    lanes: list[tuple[str, int, list[int]]],
    w_tiles: int,
    bv: int,
    multibuffer: bool | None,
) -> dict[str, list[dict[str, Any]]]:
    side = be.new_stream()
    out_lanes: dict[str, list[dict[str, Any]]] = {}

    for lane_name, bh, t_list in lanes:
        print(f"\n=== E3: 32 GiB HBM2e Scaling ({lane_name}: BH={bh}, W={w_tiles}) ===")
        header = (
            f"{'T':>8} {'SF_WS(GiB)':>10} {'SF_Alloc':>9} {'SF_Resv':>9} {'AR_WS(MiB)':>10} "
            f"{'AR_Alloc':>9} {'AR_Resv':>9} {'AR_tok/s':>10} {'Status':>14}"
        )
        print(header)
        print("-" * len(header))
        rows = []

        for t_len in t_list:
            num_chunks = math.ceil(t_len / CHUNK)
            num_windows = math.ceil(num_chunks / w_tiles)
            sf_ws_gib = bh * num_chunks * RECORD_BYTES / (1024.0**3)
            ar_ws_mib = bh * (2 * w_tiles) * RECORD_BYTES / (1024.0**2)

            def measure(mode: str) -> dict[str, Any]:
                gc.collect()
                be.empty_cache()
                be.reset_peak_memory_stats()
                try:
                    q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
                    out = torch.empty_like(q)
                    state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
                    if mode == "sync-full":
                        ws = Workspace.allocate(bh, num_chunks, be.device)
                        run_fn = lambda: run_sync_full(
                            be, q, k, v, g, beta, out, state, ws, bv=bv, multibuffer=multibuffer
                        )
                    else:
                        ws = Workspace.allocate(bh, 2 * w_tiles, be.device)
                        events = [be.new_event(enable_timing=False) for _ in range(2 * num_windows + 1)]
                        run_fn = lambda: run_async_ring(
                            be,
                            q,
                            k,
                            v,
                            g,
                            beta,
                            out,
                            state,
                            ws,
                            w_tiles,
                            side,
                            events,
                            bv=bv,
                            multibuffer=multibuffer,
                        )
                    run_fn()
                    be.synchronize()
                    s0, e0 = be.new_event(enable_timing=True), be.new_event(enable_timing=True)
                    s0.record()
                    run_fn()
                    e0.record()
                    be.synchronize()
                    ms = float(s0.elapsed_time(e0))
                    alloc_mib = be.max_memory_allocated_mib()
                    resv_mib = be.max_memory_reserved_mib()
                    phys_mib = be.mem_get_info_mib()["used_mib"]
                    return {
                        "status": "OK",
                        "ms": ms,
                        "tok_per_s": t_len / (ms * 1e-3),
                        "alloc_mib": alloc_mib,
                        "reserved_mib": resv_mib,
                        "phys_used_mib": phys_mib,
                    }
                except Exception as exc:
                    msg = str(exc).lower()
                    st = "OOM" if ("out of memory" in msg or "oom" in msg or "alloc" in msg) else f"ERR:{msg[:30]}"
                    return {"status": st, "error": str(exc)[:200]}

            sf_r = measure("sync-full")
            gc.collect()
            be.empty_cache()
            ar_r = measure("async-ring")
            gc.collect()
            be.empty_cache()

            sf_a = f"{sf_r['alloc_mib'] / 1024:.2f}GiB" if sf_r["status"] == "OK" else "OOM"
            sf_rv = f"{sf_r['reserved_mib'] / 1024:.2f}GiB" if sf_r["status"] == "OK" else "OOM"
            ar_a = f"{ar_r['alloc_mib'] / 1024:.2f}GiB" if ar_r["status"] == "OK" else "OOM"
            ar_rv = f"{ar_r['reserved_mib'] / 1024:.2f}GiB" if ar_r["status"] == "OK" else "OOM"
            ar_tps = f"{ar_r['tok_per_s']:10.0f}" if ar_r["status"] == "OK" else f"{'OOM':>10}"
            print(
                f"{t_len:8d} {sf_ws_gib:10.2f} {sf_a:>9} {sf_rv:>9} {ar_ws_mib:10.2f} "
                f"{ar_a:>9} {ar_rv:>9} {ar_tps} {sf_r['status'] + '/' + ar_r['status']:>14}"
            )
            rows.append(
                {
                    "bh": bh,
                    "t": t_len,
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
    multibuffer: bool | None,
    num_trials: int,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    print("\n=== E4: Fair External Comparison (Tier 1 Vectorized PyTorch NPU + Optional Tier 2 FLA) ===")
    # 1. Verify Tier 1 correctness & pick best chunk size in {16, 64}
    q0, k0, v0, g0, b0 = make_inputs_inplace_bf16(4, 256, be.device)
    ref_o, ref_s = kda_token_ref(q0, k0, v0, g0, b0)
    tier1_chunk = 64
    best_t1_ms = float("inf")
    tier1_parity: dict[str, Any] = {}
    for cs in (16, 64):
        o_t1, s_t1 = pytorch_chunked_kda_bh(q0, k0, v0, g0, b0, chunk_size=cs)
        be.synchronize()
        o_err = (o_t1.float() - ref_o).abs().max().item()
        s_err = (s_t1 - ref_s).abs().max().item()
        st = be.bench_single(lambda: pytorch_chunked_kda_bh(q0, k0, v0, g0, b0, chunk_size=cs), warmup=5, iters=15)
        tier1_parity[str(cs)] = {"out_max_err": o_err, "s_max_err": s_err, "probe_ms": st["median_ms"]}
        print(f"  [Tier 1 parity] chunk={cs}: out_max={o_err:.3e}, S_max={s_err:.3e}, probe={st['median_ms']:.3f} ms")
        if o_err <= TIER_B_BF16_OUT_MAX and s_err <= TIER_B_BF16_S_MAX and st["median_ms"] < best_t1_ms:
            best_t1_ms = st["median_ms"]
            tier1_chunk = cs
    print(f"  [Tier 1 selected strong baseline] chunk_size={tier1_chunk}")

    # 2. Check optional Tier 2 (fla)
    fla_fn = None
    fla_status: dict[str, Any] = {"available": False}
    try:
        from fla.ops.kda import chunk_kda

        qf = q0.transpose(0, 1).unsqueeze(0).contiguous()
        kf = k0.transpose(0, 1).unsqueeze(0).contiguous()
        vf = v0.transpose(0, 1).unsqueeze(0).contiguous()
        gf = g0.transpose(0, 1).unsqueeze(0).contiguous()
        bf = b0.transpose(0, 1).unsqueeze(0).contiguous()
        o_fla, s_fla = chunk_kda(qf, kf, vf, gf, bf, scale=1.0, output_final_state=True, use_qk_l2norm_in_kernel=False)
        be.synchronize()
        o_fla_bh = o_fla.squeeze(0).transpose(0, 1)
        fla_err = (o_fla_bh.float() - ref_o).abs().max().item()
        fla_status = {"available": True, "parity_out_max": fla_err, "compatible": fla_err <= TIER_B_BF16_OUT_MAX}
        if fla_status["compatible"]:
            fla_fn = chunk_kda
            print(f"  [Tier 2 fla] Available & parity PASS (out_max={fla_err:.3e})")
        else:
            print(f"  [Tier 2 fla] Parity FAIL (out_max={fla_err:.3e}); skipped")
    except Exception as exc:
        fla_status = {"available": False, "reason": str(exc)[:240]}
        print(f"  [Tier 2 fla] Unavailable/incompatible on NPU: {fla_status['reason']}")

    del q0, k0, v0, g0, b0, ref_o, ref_s
    be.empty_cache()

    header = (
        f"{'BH':>4} {'T':>7} {'T1_A(ms)':>9} {'SF_A(ms)':>9} {'AR_A(ms)':>9} {'AR/T1_A':>8} "
        f"{'T1_B(ms)':>9} {'AR_B(ms)':>9} {'AR/T1_B':>8} {'T1_IncMB':>9} {'AR_IncMB':>9}"
    )
    print(header)
    print("-" * len(header))

    side = be.new_stream()
    rows = []
    for bh, t_len in shapes:
        num_chunks = math.ceil(t_len / CHUNK)
        num_windows = math.ceil(num_chunks / w_tiles)
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        # Unified [B=1, T, H=bh, D] layout for Scope B
        q_bthd = q.transpose(0, 1).unsqueeze(0).contiguous()
        k_bthd = k.transpose(0, 1).unsqueeze(0).contiguous()
        v_bthd = v.transpose(0, 1).unsqueeze(0).contiguous()
        g_bthd = g.transpose(0, 1).unsqueeze(0).contiguous()
        b_bth = beta.transpose(0, 1).unsqueeze(0).contiguous()

        out_a = torch.empty_like(q)
        state_a = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_full = Workspace.allocate(bh, num_chunks, be.device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_windows + 1)]

        # Scope A: preallocated hot path on [BH, T, D] (catch SyncFull Triton-Ascend CV-WS OOM gracefully)
        sf_a_ok = True
        try:
            run_sync_full(be, q, k, v, g, beta, out_a, state_a, ws_full, bv=bv, multibuffer=multibuffer)
            be.synchronize()
        except Exception:
            sf_a_ok = False
            del ws_full
            ws_full = None
            be.empty_cache()

        scope_a_fns: dict[str, Any] = {
            "tier1_a": lambda: pytorch_chunked_kda_bh(
                q, k, v, g, beta, out=out_a, state=state_a, chunk_size=tier1_chunk
            ),
            "async_ring_a": lambda: run_async_ring(
                be, q, k, v, g, beta, out_a, state_a, ws_ring, w_tiles, side, events, bv=bv, multibuffer=multibuffer
            ),
        }
        if sf_a_ok:
            scope_a_fns["sync_full_a"] = lambda: run_sync_full(
                be, q, k, v, g, beta, out_a, state_a, ws_full, bv=bv, multibuffer=multibuffer
            )
        scope_a = be.bench_paired(scope_a_fns, num_trials=num_trials, warmup=warmup, iters=iters)

        # Scope B: E2E [B, T, H, D] layout transpose + allocation inside timed closure
        def ours_scope_b() -> tuple[torch.Tensor, torch.Tensor]:
            qb = q_bthd.squeeze(0).transpose(0, 1).contiguous()
            kb = k_bthd.squeeze(0).transpose(0, 1).contiguous()
            vb = v_bthd.squeeze(0).transpose(0, 1).contiguous()
            gb = g_bthd.squeeze(0).transpose(0, 1).contiguous()
            bb = b_bth.squeeze(0).transpose(0, 1).contiguous()
            ob = torch.empty_like(qb)
            sb = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
            wsb = Workspace.allocate(bh, 2 * w_tiles, be.device)
            run_async_ring(be, qb, kb, vb, gb, bb, ob, sb, wsb, w_tiles, side, events, bv=bv, multibuffer=multibuffer)
            return ob.transpose(0, 1).unsqueeze(0).contiguous(), sb

        scope_b_fns = {
            "tier1_b": lambda: pytorch_chunked_kda_bthd(
                q_bthd, k_bthd, v_bthd, g_bthd, b_bth, chunk_size=tier1_chunk
            ),
            "async_ring_b": ours_scope_b,
        }
        if fla_fn is not None:
            scope_b_fns["fla_b"] = lambda: fla_fn(
                q_bthd, k_bthd, v_bthd, g_bthd, b_bth, scale=1.0, output_final_state=True, use_qk_l2norm_in_kernel=False
            )
        scope_b = be.bench_paired(scope_b_fns, num_trials=num_trials, warmup=min(10, warmup), iters=max(15, iters // 2))

        # Unified peak memory measurement (reset AFTER make_inputs -> incremental peak + total/reserved/phys)
        del out_a, state_a, ws_full, ws_ring
        be.empty_cache()

        def mem_probe(fn_kind: str) -> dict[str, float]:
            gc.collect()
            be.empty_cache()
            base_alloc = float(be.mod.memory_allocated(be.device)) / (1024.0 * 1024.0)
            be.reset_peak_memory_stats()
            if fn_kind == "tier1":
                _ = pytorch_chunked_kda_bthd(q_bthd, k_bthd, v_bthd, g_bthd, b_bth, chunk_size=tier1_chunk)
            elif fn_kind == "async_ring":
                _ = ours_scope_b()
            elif fn_kind == "fla" and fla_fn is not None:
                _ = fla_fn(
                    q_bthd, k_bthd, v_bthd, g_bthd, b_bth, scale=1.0, output_final_state=True, use_qk_l2norm_in_kernel=False
                )
            be.synchronize()
            tot_alloc = be.max_memory_allocated_mib()
            return {
                "inc_alloc_mib": max(0.0, tot_alloc - base_alloc),
                "total_alloc_mib": tot_alloc,
                "reserved_mib": be.max_memory_reserved_mib(),
                "phys_used_mib": be.mem_get_info_mib()["used_mib"],
            }

        mem_t1 = mem_probe("tier1")
        mem_ar = mem_probe("async_ring")
        mem_fla = mem_probe("fla") if fla_fn is not None else None

        t1_a = scope_a["tier1_a"]["median_ms"]
        sf_a = scope_a["sync_full_a"]["median_ms"] if "sync_full_a" in scope_a else None
        ar_a = scope_a["async_ring_a"]["median_ms"]
        t1_b = scope_b["tier1_b"]["median_ms"]
        ar_b = scope_b["async_ring_b"]["median_ms"]
        sf_a_str = f"{sf_a:9.3f}" if sf_a is not None else f"{'OOM':>9}"
        print(
            f"{bh:4d} {t_len:7d} {t1_a:9.3f} {sf_a_str} {ar_a:9.3f} {t1_a / ar_a:7.2f}x "
            f"{t1_b:9.3f} {ar_b:9.3f} {t1_b / ar_b:7.2f}x {mem_t1['inc_alloc_mib']:9.1f} {mem_ar['inc_alloc_mib']:9.1f}"
        )
        rows.append(
            {
                "bh": bh,
                "t": t_len,
                "tier1_chunk": tier1_chunk,
                "scope_a": scope_a,
                "scope_b": scope_b,
                "speedup_ar_vs_tier1_scope_a": t1_a / ar_a,
                "speedup_ar_vs_tier1_scope_b": t1_b / ar_b,
                "mem_tier1": mem_t1,
                "mem_async_ring": mem_ar,
                "mem_fla": mem_fla,
            }
        )
        del q, k, v, g, beta, q_bthd, k_bthd, v_bthd, g_bthd, b_bth
        be.empty_cache()

    return {"tier1_parity": tier1_parity, "tier1_chunk": tier1_chunk, "fla_status": fla_status, "rows": rows}


def run_e1b_workload(
    be: DeviceBackend, *, bh_list: list[int], t_len: int, w_tiles: int, bv: int, multibuffer: bool | None
) -> None:
    """Clean E1b workload intended to be wrapped externally by `msprof --application=...`."""
    num_chunks = math.ceil(t_len / CHUNK)
    num_windows = math.ceil(num_chunks / w_tiles)
    side = be.new_stream()
    events = [be.new_event(enable_timing=False) for _ in range(2 * num_windows + 1)]
    for bh in bh_list:
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)
        # Warmup compilation + run one clean profiled iteration
        for _ in range(2):
            run_async_ring(be, q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events, bv=bv, multibuffer=multibuffer)
        be.synchronize()
        run_async_ring(be, q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events, bv=bv, multibuffer=multibuffer)
        be.synchronize()
        del q, k, v, g, beta, out, state, ws_ring
        be.empty_cache()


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
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            ov += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return tot_a, tot_b, ov


def parse_msprof_dir(msprof_dir: Path) -> dict[str, Any]:
    csvs = sorted(msprof_dir.rglob("op_summary_*.csv"))
    if not csvs:
        return {"ok": False, "error": f"No op_summary_*.csv found under {msprof_dir}"}

    k1_ivs: list[tuple[float, float]] = []
    k2_ivs: list[tuple[float, float]] = []
    k1_streams: set[str] = set()
    k2_streams: set[str] = set()
    k1_metrics: list[dict[str, Any]] = []
    k2_metrics: list[dict[str, Any]] = []
    unexpected_aclnn: list[str] = []

    def fval(row: dict[str, str], keys: tuple[str, ...]) -> float | None:
        for k in keys:
            if k in row and row[k] not in ("", "N/A", None):
                try:
                    return float(row[k])
                except ValueError:
                    pass
        return None

    for path in csvs:
        with open(path, encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("Op Name") or row.get("Name") or ""
                ttype = row.get("Task Type") or ""
                sid = str(row.get("Stream ID") or row.get("Stream Id") or "")
                start = fval(row, ("Task Start Time(us)", "Task Start Time"))
                dur = fval(row, ("Task Duration(us)", "Task Duration"))
                wait = fval(row, ("Task Wait Time(us)", "Task Wait Time"))
                rec = {
                    "name": name,
                    "task_type": ttype,
                    "stream_id": sid,
                    "block_dim": row.get("Block Dim", ""),
                    "dur_us": dur,
                    "wait_us": wait,
                    "aic_mac_ratio": fval(row, ("aic_mac_ratio", "mac_ratio")),
                    "aiv_vec_ratio": fval(row, ("aiv_vec_ratio", "vec_ratio")),
                    "aic_mte2_ratio": fval(row, ("aic_mte2_ratio", "mte2_ratio")),
                    "aiv_mte2_ratio": fval(row, ("aiv_mte2_ratio",)),
                    "aic_fixpipe_ratio": fval(row, ("aic_fixpipe_ratio",)),
                }
                if "_k1_prepare_kernel" in name:
                    k1_streams.add(sid)
                    k1_metrics.append(rec)
                    if start is not None and dur is not None:
                        k1_ivs.append((start, start + dur))
                elif "_k2_recurrence_kernel" in name:
                    k2_streams.add(sid)
                    k2_metrics.append(rec)
                    if start is not None and dur is not None:
                        k2_ivs.append((start, start + dur))
                elif any(bad in name.lower() for bad in ("aclnnmatmul", "aclnncumsum", "aclnnbmm")):
                    unexpected_aclnn.append(name)

    def avg_field(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [x[key] for x in items if x.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    k1_us, k2_us, ov_us = _merge_and_overlap(k1_ivs, k2_ivs)
    ov_pct = (ov_us / k1_us * 100.0) if k1_us > 0 else 0.0
    distinct_streams = bool(k1_streams and k2_streams and k1_streams.isdisjoint(k2_streams))
    g2_dispatch_ok = bool(k1_metrics and k2_metrics and not unexpected_aclnn)

    summary = {
        "ok": True,
        "csv_files": [str(p) for p in csvs],
        "k1_count": len(k1_metrics),
        "k2_count": len(k2_metrics),
        "k1_streams": sorted(k1_streams),
        "k2_streams": sorted(k2_streams),
        "distinct_streams_no_aliasing": distinct_streams,
        "k1_total_us": k1_us,
        "k2_total_us": k2_us,
        "overlap_us": ov_us,
        "overlap_pct_of_k1": ov_pct,
        "unexpected_aclnn_count": len(unexpected_aclnn),
        "g2_dispatch_ok": g2_dispatch_ok,
        "k1_avg": {
            "task_types": sorted({x["task_type"] for x in k1_metrics}),
            "dur_us": avg_field(k1_metrics, "dur_us"),
            "wait_us": avg_field(k1_metrics, "wait_us"),
            "aic_mac_ratio": avg_field(k1_metrics, "aic_mac_ratio"),
            "aiv_vec_ratio": avg_field(k1_metrics, "aiv_vec_ratio"),
            "aic_mte2_ratio": avg_field(k1_metrics, "aic_mte2_ratio"),
            "aiv_mte2_ratio": avg_field(k1_metrics, "aiv_mte2_ratio"),
            "aic_fixpipe_ratio": avg_field(k1_metrics, "aic_fixpipe_ratio"),
        },
        "k2_avg": {
            "task_types": sorted({x["task_type"] for x in k2_metrics}),
            "dur_us": avg_field(k2_metrics, "dur_us"),
            "wait_us": avg_field(k2_metrics, "wait_us"),
            "aic_mac_ratio": avg_field(k2_metrics, "aic_mac_ratio"),
            "aiv_vec_ratio": avg_field(k2_metrics, "aiv_vec_ratio"),
            "aic_mte2_ratio": avg_field(k2_metrics, "aic_mte2_ratio"),
            "aiv_mte2_ratio": avg_field(k2_metrics, "aiv_mte2_ratio"),
            "aic_fixpipe_ratio": avg_field(k2_metrics, "aic_fixpipe_ratio"),
        },
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "npu", "cuda"])
    ap.add_argument("--hw-profile", default="kernel/910b4_hw_profile.json")
    ap.add_argument("--only", default="all", choices=["all", "e1", "e1b", "e2", "e3", "e4"])
    ap.add_argument("--e1b-bh", default="8,20,40")
    ap.add_argument("--bv", type=int, default=128)
    ap.add_argument("--multibuffer", default="none", choices=["none", "false", "true"])
    ap.add_argument("--flush-l2", action="store_true")
    ap.add_argument("--no-torch-profiler", action="store_true")
    ap.add_argument("--parse-msprof", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="kernel/910b4_v0_results.json")
    args = ap.parse_args()

    if args.parse_msprof:
        res = parse_msprof_dir(Path(args.parse_msprof))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if res.get("ok") and res.get("g2_dispatch_ok") else 2

    be = DeviceBackend.create(args.device)
    hw = load_hw_profile(Path(args.hw_profile))
    mb = None if args.multibuffer == "none" else (args.multibuffer == "true")

    if args.only == "e1b":
        bhs = [int(x) for x in args.e1b_bh.split(",") if x.strip()]
        run_e1b_workload(be, bh_list=bhs, t_len=E1_T_MAIN, w_tiles=E1_W, bv=args.bv, multibuffer=mb)
        return 0

    num_trials = 3 if args.quick else NUM_TRIALS
    warmup = 10 if args.quick else WARMUP
    iters = 20 if args.quick else ITERS
    l2_mib = int(hw["empirical_roofline"].get("estimated_l2_knee_mib") or 96)
    flush_bytes = (2 * l2_mib * 1024 * 1024) if args.flush_l2 else 0

    hw_before = be.hw_snapshot()
    results: dict[str, Any] = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": be.kind,
            "device_name": be.device_name(),
            "bv": args.bv,
            "multibuffer": mb,
            "flush_l2_mib": flush_bytes // (1024 * 1024),
            "num_trials": num_trials,
            "warmup": warmup,
            "iters": iters,
            "bench_spec_sha256": sha256_file(ROOT / "optimization/kda_910b4/bench_spec.py"),
            "original_sha256": sha256_file(ROOT / "optimization/kda_910b4/original_kda_910b4.py"),
            "software": get_software_versions(),
        },
        "hw_profile": hw.get("empirical_roofline", {}),
        "hw_before": hw_before,
    }

    if args.only in ("all", "e1"):
        results["e1_t8k_l4_parity"] = run_e1(
            be,
            hw,
            t_len=E1_T_PARITY_L4,
            bh_list=list(E1_BH_SWEEP),
            w_tiles=E1_W,
            bv=args.bv,
            multibuffer=mb,
            num_trials=num_trials,
            warmup=warmup,
            iters=iters,
            flush_bytes=flush_bytes,
        )
        results["e1_t32k_main"] = run_e1(
            be,
            hw,
            t_len=E1_T_MAIN,
            bh_list=list(E1_BH_SWEEP),
            w_tiles=E1_W,
            bv=args.bv,
            multibuffer=mb,
            num_trials=num_trials,
            warmup=warmup,
            iters=iters,
            flush_bytes=flush_bytes,
        )

    best_w = E1_W
    if args.only in ("all", "e2"):
        results["e2"] = run_e2(
            be,
            hw,
            bh_list=list(E2_BH_LIST),
            t_len=E2_T,
            w_list=list(E2_W_SWEEP),
            bv=args.bv,
            multibuffer=mb,
            num_trials=num_trials,
            warmup=warmup,
            iters=iters,
            flush_bytes=flush_bytes,
        )
        best_w = int(results["e2"].get("20", {}).get("best_w", E1_W))

    if args.only in ("all", "e3"):
        results["e3"] = run_e3(
            be,
            lanes=[
                ("main_bh32", E3_MAIN_BH, list(E3_MAIN_T_SWEEP)),
                ("lane_1m_bh16", E3_1M_BH, list(E3_1M_T_SWEEP)),
            ],
            w_tiles=best_w,
            bv=args.bv,
            multibuffer=mb,
        )

    if args.only in ("all", "e4"):
        results["e4"] = run_e4(
            be,
            shapes=list(G4_HEADLINE_SHAPES),
            w_tiles=best_w,
            bv=args.bv,
            multibuffer=mb,
            num_trials=num_trials,
            warmup=warmup,
            iters=iters,
        )

    results["hw_after"] = be.hw_snapshot()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E1-E4 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
