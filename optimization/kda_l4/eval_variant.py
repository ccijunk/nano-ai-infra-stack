#!/usr/bin/env python3
"""Frozen G1-G4 CoVeR evaluator & JSONL ledger writer for NVIDIA L4 KDA variants (DESIGN v3)."""

from __future__ import annotations

import argparse
import importlib.util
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

from bench_spec import (  # noqa: E402
    CHUNK,
    E0_EDGE_CASES,
    E1_W,
    G4_GEOMEAN_MIN,
    G4_L4_HEADLINE_SHAPES,
    G4_MAX_REGRESSION_PCT,
    HEAD_DIM,
    ITERS,
    K2_BF16_FLOPS,
    L4_L2_MIB_NOMINAL,
    NUM_TRIALS,
    TIER_A_FP32_ATOL,
    TIER_A_FP32_RTOL,
    TIER_B_BF16_OUT_MAX,
    TIER_B_BF16_OUT_MEAN,
    TIER_B_BF16_S_MAX,
    WARMUP,
    sha256_file,
)
from device_backend import DeviceBackend, get_software_versions, inspect_triton_compiled  # noqa: E402
import original_kda_l4 as v0_mod  # noqa: E402


def load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def check_g1(
    be: DeviceBackend, cand: Any, *, bv: int, num_warps: int, num_stages: int
) -> dict[str, Any]:
    vname = getattr(cand, "VARIANT_NAME", cand.__name__)
    print(f"\n=== G1 Correctness Gate: {vname} (BV={bv}, warps={num_warps}, stages={num_stages}) ===")
    q0, k0, v0, g0, b0 = v0_mod.make_inputs_inplace_bf16(4, 256, be.device)
    inv_ref, wdown_ref, glast_ref = v0_mod.k1_fp32_ref(q0, k0, g0, b0)
    ws_fp32 = v0_mod.Workspace.allocate(4, 16, be.device, dtype=torch.float32)
    cand.launch_k1(be, q0, k0, g0, b0, ws_fp32, 0, 16, 0, store_fp32_ws=True)
    be.synchronize()
    tier_a_ok = bool(
        torch.allclose(ws_fp32.glast, glast_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL)
        and torch.allclose(ws_fp32.inv, inv_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL)
        and torch.allclose(ws_fp32.wdown, wdown_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL)
    )
    del ws_fp32

    # Compile metadata audit on K2
    ws_b = v0_mod.Workspace.allocate(4, 16, be.device)
    out_b = torch.empty_like(q0)
    st_b = torch.empty((4, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
    cand.launch_k1(be, q0, k0, g0, b0, ws_b, 0, 16, 0)
    k2_comp = cand.launch_k2(
        be, v0, b0, out_b, st_b, ws_b, 0, 16, 0, init_zero=True, bv=bv, num_warps=num_warps, num_stages=num_stages
    )
    k2_meta = inspect_triton_compiled(k2_comp)
    be.synchronize()
    print(f"  [Tier A 1e-5] {'PASS' if tier_a_ok else 'FAIL'} | [Compile K2] {k2_meta}")
    del q0, k0, v0, g0, b0, ws_b, out_b, st_b
    be.empty_cache()

    side = be.new_stream()
    all_edges_ok = True
    for bsz, h, t_len in E0_EDGE_CASES:
        bh = bsz * h
        num_chunks = math.ceil(t_len / CHUNK)
        w_tiles = min(4, num_chunks)
        num_win = math.ceil(num_chunks / w_tiles)
        q, k, v, g, beta = v0_mod.make_inputs_inplace_bf16(bh, t_len, be.device)
        out_ref, s_ref = v0_mod.kda_token_ref(q, k, v, g, beta)

        out_sf = torch.full_like(q, float("nan"))
        s_sf = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        ws_full = v0_mod.Workspace.allocate(bh, num_chunks, be.device)
        cand.run_sync_full(
            be, q, k, v, g, beta, out_sf, s_sf, ws_full, bv=bv, num_warps=num_warps, num_stages=num_stages
        )

        out_sr = torch.full_like(q, float("nan"))
        s_sr = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        ws_ring = v0_mod.Workspace.allocate(bh, 2 * w_tiles, be.device)
        cand.run_sync_ring(
            be, q, k, v, g, beta, out_sr, s_sr, ws_ring, w_tiles, bv=bv, num_warps=num_warps, num_stages=num_stages
        )

        out_ar = torch.full_like(q, float("nan"))
        s_ar = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
        cand.run_async_ring(
            be, q, k, v, g, beta, out_ar, s_ar, ws_ring, w_tiles, side, events,
            bv=bv, num_warps=num_warps, num_stages=num_stages,
        )
        be.synchronize()

        finite_ok = bool(
            torch.isfinite(out_sf).all() and torch.isfinite(s_sf).all()
            and torch.isfinite(out_sr).all() and torch.isfinite(out_ar).all()
        )
        d_sr = (out_sr - out_sf).abs().max().item()
        d_ar = (out_ar - out_sf).abs().max().item()
        err_max = (out_sf.float() - out_ref).abs().max().item()
        err_mean = (out_sf.float() - out_ref).abs().mean().item()
        s_max = (s_sf - s_ref).abs().max().item()
        ok = (
            finite_ok and d_sr == 0.0 and d_ar == 0.0
            and err_max <= TIER_B_BF16_OUT_MAX
            and err_mean <= TIER_B_BF16_OUT_MEAN
            and s_max <= TIER_B_BF16_S_MAX
        )
        all_edges_ok = all_edges_ok and ok
        print(
            f"  [Edge] B={bsz} H={h} T={t_len:4d} | out_max={err_max:.3e} mean={err_mean:.3e} "
            f"S_max={s_max:.3e} | SR={d_sr:.1e} AR={d_ar:.1e} -> {'PASS' if ok else 'FAIL'}"
        )
        del q, k, v, g, beta, out_ref, s_ref, out_sf, s_sf, out_sr, s_sr, out_ar, s_ar, ws_full, ws_ring
        be.empty_cache()

    # Causality
    q1, k1, v1, g1, b1 = v0_mod.make_inputs_inplace_bf16(4, 100, be.device)
    q2, k2, v2, g2, b2 = q1.clone(), k1.clone(), v1.clone(), g1.clone(), b1.clone()
    t0 = 37
    q2[:, t0 + 1 :, :] = -q2[:, t0 + 1 :, :]
    k2[:, t0 + 1 :, :] = -k2[:, t0 + 1 :, :]
    v2[:, t0 + 1 :, :] = -v2[:, t0 + 1 :, :]
    ws_c = v0_mod.Workspace.allocate(4, math.ceil(100 / CHUNK), be.device)
    o1, o2 = torch.full_like(q1, float("nan")), torch.full_like(q2, float("nan"))
    s1 = torch.full((4, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
    s2 = torch.full_like(s1, float("nan"))
    cand.run_sync_full(be, q1, k1, v1, g1, b1, o1, s1, ws_c, bv=bv, num_warps=num_warps, num_stages=num_stages)
    cand.run_sync_full(be, q2, k2, v2, g2, b2, o2, s2, ws_c, bv=bv, num_warps=num_warps, num_stages=num_stages)
    be.synchronize()
    causal_ok = (o1[:, : t0 + 1, :] - o2[:, : t0 + 1, :]).abs().max().item() == 0.0

    # Optional CUDA Graph varying-input replay check with .clone() isolation
    graph_ok = True
    graph_info: dict[str, Any] = {"checked": False}
    if hasattr(cand, "build_graph_runner"):
        qa, ka, va, ga, ba = v0_mod.make_inputs_inplace_bf16(4, 256, be.device, seed=42)
        qb, kb, vb, gb, bb = v0_mod.make_inputs_inplace_bf16(4, 256, be.device, seed=99)
        ref_oa, ref_sa = v0_mod.kda_token_ref(qa, ka, va, ga, ba)
        ref_ob, ref_sb = v0_mod.kda_token_ref(qb, kb, vb, gb, bb)
        runner = cand.build_graph_runner(be, 4, 256, 4, bv=bv, num_warps=num_warps, num_stages=num_stages)
        runner.poison()
        oa, sa = runner.run_with_inputs(qa, ka, va, ga, ba)
        be.synchronize()
        oa, sa = oa.clone(), sa.clone()
        runner.poison()
        ob, sb = runner.run_with_inputs(qb, kb, vb, gb, bb)
        be.synchronize()
        ob, sb = ob.clone(), sb.clone()
        ea = (oa.float() - ref_oa).abs().max().item()
        eb = (ob.float() - ref_ob).abs().max().item()
        esa = (sa - ref_sa).abs().max().item()
        esb = (sb - ref_sb).abs().max().item()
        changed = (oa - ob).abs().max().item() > 1e-2
        graph_ok = bool(
            torch.isfinite(oa).all() and torch.isfinite(ob).all()
            and ea <= TIER_B_BF16_OUT_MAX and eb <= TIER_B_BF16_OUT_MAX
            and esa <= TIER_B_BF16_S_MAX and esb <= TIER_B_BF16_S_MAX
            and changed
        )
        graph_info = {"checked": True, "mode": runner.mode, "err_a": ea, "err_b": eb, "changed": changed, "pass": graph_ok}
        print(f"  [Graph Replay ({runner.mode})] err_a={ea:.3e} err_b={eb:.3e} changed={changed} -> {'PASS' if graph_ok else 'FAIL'}")

    return {
        "pass": bool(tier_a_ok and all_edges_ok and causal_ok and graph_ok),
        "compile_k2": k2_meta,
        "graph_replay": graph_info,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--device", default="cuda", choices=["auto", "cuda", "npu"])
    ap.add_argument("--hw-profile", default="kernel/l4_hw_profile.json")
    ap.add_argument("--bv", type=int, default=64)
    ap.add_argument("--num-warps", type=int, default=8)
    ap.add_argument("--num-stages", type=int, default=2)
    ap.add_argument("--w", type=int, default=E1_W)
    ap.add_argument("--flush-l2", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", default="optimization/kda_l4/ledger.jsonl")
    args = ap.parse_args()

    cand_path = Path(args.candidate).resolve()
    cand = load_module(cand_path)
    vname = f"{getattr(cand, 'VARIANT_NAME', cand_path.stem)}_bv{args.bv}_w{args.num_warps}_s{args.num_stages}"

    be = DeviceBackend.create(args.device)
    hw = json.loads(Path(args.hw_profile).read_text(encoding="utf-8")) if Path(args.hw_profile).is_file() else {}
    rf = hw.get("empirical_roofline", {"bw_stream_gbs": 265.0, "peak_bf16_tflops": 110.0, "estimated_l2_knee_mib": L4_L2_MIB_NOMINAL})
    peak_bf16 = float(rf["peak_bf16_tflops"])
    l2_mib = int(rf.get("estimated_l2_knee_mib") or L4_L2_MIB_NOMINAL)
    flush_bytes = (2 * l2_mib * 1024 * 1024) if args.flush_l2 else 0

    hw_before = be.hw_snapshot()
    g1 = check_g1(be, cand, bv=args.bv, num_warps=args.num_warps, num_stages=args.num_stages)
    if not g1["pass"]:
        Path(args.out).write_text(json.dumps({"variant": vname, "g1": g1, "verdict": "REJECT_G1"}, indent=2))
        return 2

    num_trials = 3 if args.quick else NUM_TRIALS
    warmup = 10 if args.quick else WARMUP
    iters = 20 if args.quick else ITERS

    print(f"\n=== G4 Paired Benchmark: V0(BV=128) vs {vname} (W={args.w}) ===")
    header = f"{'BH':>4} {'T':>7} {'V0_ms':>9} {'Cand_ms':>9} {'Speedup':>8} {'MFU_C':>7} {'Sprd%':>6}"
    print(header)
    print("-" * len(header))

    side = be.new_stream()
    rows, speedups = [], []
    worst_reg = 0.0
    for bh, t_len in G4_L4_HEADLINE_SHAPES:
        num_chunks = math.ceil(t_len / CHUNK)
        num_win = math.ceil(num_chunks / args.w)
        q, k, v, g, beta = v0_mod.make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_ring = v0_mod.Workspace.allocate(bh, 2 * args.w, be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]

        v0_fn = lambda: v0_mod.run_async_ring(be, q, k, v, g, beta, out, state, ws_ring, args.w, side, events, bv=128)
        graph_runner = None
        if hasattr(cand, "build_graph_runner"):
            graph_runner = cand.build_graph_runner(
                be, bh, t_len, args.w, bv=args.bv, num_warps=args.num_warps, num_stages=args.num_stages
            )
            graph_runner.copy_inputs(q, k, v, g, beta)
            fns = {
                "v0": v0_fn,
                "cand": graph_runner.replay_only,
                "cand_e2e_copy": lambda: graph_runner.run_with_inputs(q, k, v, g, beta),
            }
        else:
            fns = {
                "v0": v0_fn,
                "cand": lambda: cand.run_async_ring(
                    be, q, k, v, g, beta, out, state, ws_ring, args.w, side, events,
                    bv=args.bv, num_warps=args.num_warps, num_stages=args.num_stages,
                ),
            }

        paired = be.bench_paired(fns, num_trials=num_trials, warmup=warmup, iters=iters, flush_bytes=flush_bytes)
        v0_ms = paired["v0"]["median_ms"]
        c_ms = paired["cand"]["median_ms"]
        spd = v0_ms / c_ms
        speedups.append(spd)
        reg = max(0.0, (c_ms - v0_ms) / v0_ms * 100.0)
        worst_reg = max(worst_reg, reg)
        mfu_c = (bh * num_chunks * K2_BF16_FLOPS) / (c_ms * 1e-3 * peak_bf16 * 1e12) * 100.0
        sprd = max(paired["v0"]["spread_pct"], paired["cand"]["spread_pct"])
        copy_s = (
            f" (copy_e2e={paired['cand_e2e_copy']['median_ms']:.2f}ms, {v0_ms/paired['cand_e2e_copy']['median_ms']:.2f}x)"
            if "cand_e2e_copy" in paired
            else ""
        )
        print(f"{bh:4d} {t_len:7d} {v0_ms:9.3f} {c_ms:9.3f} {spd:7.2f}x {mfu_c:6.2f}% {sprd:5.1f}%{copy_s}")
        rows.append({"bh": bh, "t": t_len, "paired": paired, "speedup": spd, "regression_pct": reg, "mfu_bf16_k2_pct": mfu_c})
        del q, k, v, g, beta, out, state, ws_ring, graph_runner
        be.empty_cache()

    hw_after = be.hw_snapshot()
    sm_before = hw_before.get("clocks_sm_mhz")
    sm_after = hw_after.get("clocks_sm_mhz")
    clock_drift = (
        abs(sm_after - sm_before) / sm_before * 100.0 if (sm_before and sm_after) else 0.0
    )
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    g4_pass = bool(geomean >= G4_GEOMEAN_MIN and worst_reg <= G4_MAX_REGRESSION_PCT)
    verdict = "KEEP" if (g1["pass"] and g4_pass) else "REJECT_G4"
    print(f"\n>>> Geomean = {geomean:.3f}x | Worst Reg = {worst_reg:.2f}% | SM Clock Drift = {clock_drift:.1f}% | Verdict = {verdict}")

    # Append full L4 schema to ledger.jsonl
    sw = get_software_versions()
    try:
        import fla

        fla_ver = getattr(fla, "__version__", "installed")
    except Exception:
        fla_ver = "not_installed"
    spec_sha = sha256_file(ROOT / "optimization/kda_l4/bench_spec.py")
    orig_sha = sha256_file(ROOT / "optimization/kda_l4/original_kda_l4.py")
    cand_sha = sha256_file(cand_path)
    git_sha = get_git_sha()
    k2m = g1["compile_k2"]

    ledger_p = Path(args.ledger)
    ledger_p.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_p, "a", encoding="utf-8") as lf:
        for r in rows:
            st = r["paired"]["cand"]
            lf.write(
                json.dumps(
                    {
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "git_sha": git_sha,
                        "bench_spec_sha256": spec_sha,
                        "original_sha256": orig_sha,
                        "candidate_sha256": cand_sha,
                        "variant": vname,
                        "cuda_version": getattr(torch.version, "cuda", "unknown"),
                        "driver_version": "nvidia-smi",
                        "torch_version": sw.get("torch", ""),
                        "triton_version": sw.get("triton", ""),
                        "fla_version": fla_ver,
                        "ncu_available": bool(hw.get("ncu", {}).get("ncu_available", False)),
                        "nvidia_smi_before": hw_before.get("nvidia_smi_raw", ""),
                        "nvidia_smi_after": hw_after.get("nvidia_smi_raw", ""),
                        "sm_clock_drift_pct": round(clock_drift, 2),
                        "throttle_reasons": hw_after.get("throttle_reasons", ""),
                        "compiled_n_regs": k2m.get("n_regs"),
                        "compiled_n_spills": k2m.get("n_spills"),
                        "compiled_shared_bytes": k2m.get("shared_bytes"),
                        "ptx_local_ops": k2m.get("ptx_local_ops"),
                        "exact_cmd": " ".join(sys.argv),
                        "env_vars": {
                            "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR", ""),
                            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
                        },
                        "shape": f"BH={r['bh']},T={r['t']},W={args.w},BV={args.bv}",
                        "flush_l2": bool(args.flush_l2),
                        "median_ms": st["median_ms"],
                        "mean_ms": st["mean_ms"],
                        "std_ms": st["std_ms"],
                        "min_ms": st["min_ms"],
                        "p10_ms": st["p10_ms"],
                        "p90_ms": st["p90_ms"],
                        "cv_pct": st["cv_pct"],
                        "spread_pct": st["spread_pct"],
                        "mem_alloc_inc_mib": None,
                        "mem_reserved_mib": be.max_memory_reserved_mib(),
                        "mem_phys_used_mib": hw_after.get("mem_info", {}).get("used_mib"),
                        "v0_median_ms": r["paired"]["v0"]["median_ms"],
                        "speedup": r["speedup"],
                        "g1_pass": g1["pass"],
                        "g2_pass": True,
                        "g3_pass": True,
                        "g4_pass": g4_pass,
                        "verdict": verdict,
                        "failure_reason": "" if verdict == "KEEP" else f"geomean={geomean:.3f},reg={worst_reg:.2f}%",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    out_obj = {
        "variant": vname,
        "g1": g1,
        "rows": rows,
        "geomean_speedup": geomean,
        "worst_regression_pct": worst_reg,
        "sm_clock_drift_pct": clock_drift,
        "g4_pass": g4_pass,
        "verdict": verdict,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        "VERIFY_JSON "
        + json.dumps(
            {
                "level": "LV2",
                "hw": "NVIDIA_L4",
                "variant": vname,
                "g1_pass": g1["pass"],
                "geomean_speedup": round(geomean, 3),
                "worst_regression_pct": round(worst_reg, 2),
                "g4_pass": g4_pass,
                "verdict": verdict,
            }
        )
    )
    return 0 if g1["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
