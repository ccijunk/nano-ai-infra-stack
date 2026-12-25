#!/usr/bin/env python3
"""Step 0: Ascend 910B4 (or CUDA) empirical Roofline & runtime calibration probe.

Measures directly on the target card instead of relying on datasheet estimates:
  1. Environment fingerprint (npu-smi, CANN, torch_npu, triton-ascend, msprof CLI flags)
  2. HBM Bandwidth: SDMA/copy (2x512 MiB) vs AIV Triad (3x512 MiB, z = x + alpha*y -> BW_STREAM)
  3. BF16 Cube Dense GEMM peak (8192^3) + empirical I_ridge + 15s thermal cooldown check
  4. L2 Cache effective knee sweep (4 MiB -> 256 MiB repeated AIV read/write)
  5. Host dispatch rate (1000 ops pipelined) vs dual-stream Event RTT vs NPUGraph replay
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device_backend import DeviceBackend, get_software_versions


def check_msprof_cli() -> dict[str, object]:
    try:
        res = subprocess.run(["msprof", "--help"], capture_output=True, text=True, timeout=10)
        txt = res.stdout + "\n" + res.stderr
        return {
            "available": res.returncode == 0,
            "has_application_flag": "--application" in txt,
            "has_aic_metrics_flag": "--aic-metrics" in txt,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def check_ncu_cli() -> dict[str, object]:
    """Probe Nsight Compute (ncu) binary and hardware PMU counter permission (Colab ERR_NVGPUCTRPERM)."""
    try:
        ver = subprocess.run(["ncu", "--version"], capture_output=True, text=True, timeout=10)
        if ver.returncode != 0:
            return {"ncu_available": False, "ncu_err": ver.stderr.strip()[:200]}
        probe = subprocess.run(
            [
                "ncu",
                "--metrics",
                "launch__registers_per_thread",
                "--launch-count",
                "1",
                sys.executable,
                "-c",
                "import torch; x=torch.ones(1024, device='cuda'); y=x+1; torch.cuda.synchronize()",
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        combined = probe.stdout + "\n" + probe.stderr
        perm_denied = "ERR_NVGPUCTRPERM" in combined or "permission" in combined.lower()
        ok = probe.returncode == 0 and not perm_denied and "launch__registers_per_thread" in combined
        return {
            "ncu_available": bool(ok),
            "ncu_version": ver.stdout.strip().splitlines()[-1] if ver.stdout.strip() else "",
            "ncu_err": "" if ok else combined.strip()[-240:],
        }
    except Exception as exc:
        return {"ncu_available": False, "ncu_err": str(exc)}


def bench_hbm_bandwidth(be: DeviceBackend, size_mib: int = 512, iters: int = 30) -> dict[str, object]:
    n_elems = (size_mib * 1024 * 1024) // 4  # FP32 elements
    x = torch.ones((n_elems,), dtype=torch.float32, device=be.device)
    y = torch.full((n_elems,), 2.0, dtype=torch.float32, device=be.device)
    z = torch.empty_like(x)

    # 1. Copy: 1 read + 1 write = 2 * size_bytes (may route via SDMA on Ascend)
    copy_st = be.bench_single(lambda: z.copy_(x), warmup=10, iters=iters)
    copy_bytes = 2 * n_elems * 4
    bw_copy_gbs = (copy_bytes / (copy_st["median_ms"] * 1e-3)) / 1e9

    # 2. AIV Triad: z = x + 1.25 * y -> 2 reads + 1 write = 3 * size_bytes (forces AI Core Vector)
    triad_st = be.bench_single(lambda: torch.add(x, y, alpha=1.25, out=z), warmup=10, iters=iters)
    triad_bytes = 3 * n_elems * 4
    bw_triad_gbs = (triad_bytes / (triad_st["median_ms"] * 1e-3)) / 1e9

    del x, y, z
    be.empty_cache()
    return {
        "tensor_mib": size_mib,
        "bw_copy_gbs": bw_copy_gbs,
        "bw_copy_stats": copy_st,
        "bw_triad_gbs": bw_triad_gbs,
        "bw_triad_stats": triad_st,
    }


def bench_bf16_gemm(
    be: DeviceBackend, dim: int = 8192, iters: int = 30, cooldown_s: float = 15.0
) -> dict[str, object]:
    a = torch.randn((dim, dim), dtype=torch.bfloat16, device=be.device)
    b = torch.randn((dim, dim), dtype=torch.bfloat16, device=be.device)
    st = be.bench_single(lambda: torch.matmul(a, b), warmup=10, iters=iters)
    flops = 2.0 * (dim**3)
    tflops = (flops / (st["median_ms"] * 1e-3)) / 1e12
    del a, b
    be.empty_cache()

    if cooldown_s > 0:
        time.sleep(cooldown_s)
    post_snap = be.hw_snapshot()
    return {
        "dim": dim,
        "peak_bf16_tflops": tflops,
        "stats": st,
        "cooldown_s": cooldown_s,
        "post_gemm_hw": {
            k: post_snap.get(k)
            for k in ("temps_c", "powers_w", "power_limit_w", "clocks_sm_mhz", "throttle_reasons", "mem_info")
        },
    }


def bench_l2_knee(be: DeviceBackend, sizes_mib: list[int]) -> dict[str, object]:
    rows = []
    for sz in sizes_mib:
        n_elems = (sz * 1024 * 1024) // 4
        x = torch.ones((n_elems,), dtype=torch.float32, device=be.device)
        y = torch.empty_like(x)
        # 2 tensors read+write = 2 * sz MiB total working set
        st = be.bench_single(lambda: torch.add(x, 1.0, out=y), warmup=15, iters=30)
        total_bytes = 2 * n_elems * 4
        bw_gbs = (total_bytes / (st["median_ms"] * 1e-3)) / 1e9
        rows.append(
            {
                "tensor_mib": sz,
                "working_set_mib": 2 * sz,
                "median_ms": st["median_ms"],
                "bw_gbs": bw_gbs,
            }
        )
        del x, y
        be.empty_cache()

    # Estimate knee as largest working_set_mib retaining >= 1.35x of tail HBM bandwidth
    tail_bw = rows[-1]["bw_gbs"] if rows else 0.0
    knee_mib = None
    for r in rows:
        if tail_bw > 0 and r["bw_gbs"] >= 1.35 * tail_bw:
            knee_mib = r["working_set_mib"]
    return {"rows": rows, "tail_bw_gbs": tail_bw, "estimated_l2_knee_mib": knee_mib}


def bench_dispatch_and_events(be: DeviceBackend) -> dict[str, object]:
    tiny_a = torch.ones((1024,), dtype=torch.float32, device=be.device)
    tiny_b = torch.ones((1024,), dtype=torch.float32, device=be.device)

    # 1. Pipelined launch rate: 1000 ops, single sync outside loop
    n_ops = 1000
    for _ in range(20):
        torch.add(tiny_a, 1.0, out=tiny_a)
    be.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_ops):
        torch.add(tiny_a, 1.0, out=tiny_a)
    be.synchronize()
    pipelined_us = (time.perf_counter() - t0) * 1e6 / n_ops

    # 2. Dual-stream Event sync RTT (200 cycles)
    side = be.new_stream()
    main = be.current_stream()
    ev_a = be.new_event(enable_timing=False)
    ev_b = be.new_event(enable_timing=False)
    n_sync = 200
    for _ in range(10):
        with be.stream_ctx(side):
            torch.add(tiny_b, 1.0, out=tiny_b)
            ev_a.record(side)
        main.wait_event(ev_a)
        torch.add(tiny_a, 1.0, out=tiny_a)
        ev_b.record(main)
        side.wait_event(ev_b)
    be.synchronize()
    t1 = time.perf_counter()
    for _ in range(n_sync):
        with be.stream_ctx(side):
            torch.add(tiny_b, 1.0, out=tiny_b)
            ev_a.record(side)
        main.wait_event(ev_a)
        torch.add(tiny_a, 1.0, out=tiny_a)
        ev_b.record(main)
        side.wait_event(ev_b)
        be.synchronize()
    dual_event_rtt_us = (time.perf_counter() - t1) * 1e6 / n_sync

    # 3. Graph capture/replay probe (NPUGraph or CUDAGraph)
    graph_info: dict[str, object] = {"supported": False}
    graph_cls = getattr(be.mod, "NPUGraph" if be.kind == "npu" else "CUDAGraph", None)
    if graph_cls is not None:
        try:
            g = graph_cls()
            for _ in range(5):
                torch.add(tiny_a, 1.0, out=tiny_a)
            be.synchronize()
            with be.mod.graph(g):
                for _ in range(100):
                    torch.add(tiny_a, 1.0, out=tiny_a)
            be.synchronize()
            for _ in range(10):
                g.replay()
            be.synchronize()
            t2 = time.perf_counter()
            for _ in range(50):
                g.replay()
            be.synchronize()
            graph_us = (time.perf_counter() - t2) * 1e6 / (50 * 100)
            graph_info = {"supported": True, "amortized_us_per_op": graph_us}
        except Exception as exc:
            graph_info = {"supported": False, "error": str(exc)}

    del tiny_a, tiny_b
    be.empty_cache()
    return {
        "pipelined_launch_us": pipelined_us,
        "dual_stream_event_rtt_us": dual_event_rtt_us,
        "graph_replay": graph_info,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "npu", "cuda"])
    ap.add_argument("--cooldown", type=float, default=15.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="kernel/910b4_hw_profile.json")
    args = ap.parse_args()

    be = DeviceBackend.create(args.device)
    print(f"=== Step 0 Hardware Roofline Probe ({be.kind}: {be.device_name()}) ===")
    hw_before = be.hw_snapshot()
    sw = get_software_versions()
    try:
        import fla

        sw["fla"] = getattr(fla, "__version__", "installed")
    except Exception:
        sw["fla"] = "not_installed"
    profiler_probe = check_msprof_cli() if be.kind == "npu" else check_ncu_cli()

    iters = 10 if args.quick else 30
    cooldown = 2.0 if args.quick else args.cooldown
    if be.kind == "cuda":
        sizes_mib = [2, 4, 8, 16, 24, 32, 48, 64] if args.quick else [2, 4, 8, 16, 24, 32, 48, 64, 96]
    else:
        sizes_mib = [4, 8, 16, 32, 64, 128, 256] if args.quick else [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256]

    hbm = bench_hbm_bandwidth(be, size_mib=256 if args.quick else 512, iters=iters)
    print(f"  HBM BW_copy  = {hbm['bw_copy_gbs']:.1f} GB/s")
    print(f"  HBM BW_triad = {hbm['bw_triad_gbs']:.1f} GB/s  (Roofline BW_STREAM)")

    gemm = bench_bf16_gemm(be, dim=4096 if args.quick else 8192, iters=iters, cooldown_s=cooldown)
    i_ridge = (gemm["peak_bf16_tflops"] * 1e3) / hbm["bw_triad_gbs"]
    print(f"  BF16 Dense   = {gemm['peak_bf16_tflops']:.1f} TFLOPS -> I_ridge = {i_ridge:.1f} FLOPs/B")

    l2 = bench_l2_knee(be, sizes_mib)
    print(f"  L2 Knee est. = {l2['estimated_l2_knee_mib']} MiB (tail BW = {l2['tail_bw_gbs']:.1f} GB/s)")

    disp = bench_dispatch_and_events(be)
    print(
        f"  Dispatch     = {disp['pipelined_launch_us']:.2f} us/op pipelined, "
        f"{disp['dual_stream_event_rtt_us']:.2f} us dual-event RTT, "
        f"graph={disp['graph_replay']}"
    )

    hw_after = be.hw_snapshot()
    result = {
        "hardware_before": hw_before,
        "hardware_after": hw_after,
        "software": sw,
        "msprof": profiler_probe if be.kind == "npu" else {"available": False},
        "ncu": profiler_probe if be.kind == "cuda" else {"ncu_available": False},
        "hbm": hbm,
        "gemm": gemm,
        "empirical_roofline": {
            "bw_stream_gbs": hbm["bw_triad_gbs"],
            "peak_bf16_tflops": gemm["peak_bf16_tflops"],
            "ridge_flops_per_byte": i_ridge,
            "estimated_l2_knee_mib": l2["estimated_l2_knee_mib"],
        },
        "l2_sweep": l2,
        "dispatch": disp,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved hardware profile to {out_path}")
    print(
        "VERIFY_JSON "
        + json.dumps(
            {
                "step": "Step0",
                "device": be.kind,
                "bw_stream_gbs": round(hbm["bw_triad_gbs"], 2),
                "peak_bf16_tflops": round(gemm["peak_bf16_tflops"], 2),
                "i_ridge": round(i_ridge, 2),
                "l2_knee_mib": l2["estimated_l2_knee_mib"],
                "msprof_ok": bool(profiler_probe.get("available")) if be.kind == "npu" else False,
                "ncu_available": bool(profiler_probe.get("ncu_available")) if be.kind == "cuda" else False,
                "pass": True,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
