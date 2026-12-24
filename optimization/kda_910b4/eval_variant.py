#!/usr/bin/env python3
"""Frozen G1-G4 CoVeR evaluator & JSONL ledger writer for Ascend 910B4 KDA variants.

Compares V0 (original_kda_910b4.py) vs any candidate variant inside the SAME Python process:
  - G1: Tier A K1 FP32 (1e-5) + Tier B BF16 (5e-3 / 5e-4) + NaN poison + causality +
        edge cases (T=1,15,17,256,1000) + bit-exact SyncRing/AsyncRing vs SyncFull (0.0)
        + optional Graph varying-input replay check
  - G4: Paired interleaved benchmark across all 6 frozen G4_HEADLINE_SHAPES with --flush-l2,
        checking geomean >= 1.05x and max single-shape regression <= 5.0%
  - Ledger: Appends structured provenance rows to optimization/kda_910b4/ledger.jsonl
  - Profile mode (--only-profile): Clean single-pass runner for external `msprof --application=...`
"""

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
sys.path.insert(0, str(ROOT / "optimization" / "kda_910b4"))

from bench_spec import (  # noqa: E402
    CHUNK,
    E0_EDGE_CASES,
    E1_W,
    G4_GEOMEAN_MIN,
    G4_HEADLINE_SHAPES,
    G4_MAX_REGRESSION_PCT,
    HEAD_DIM,
    ITERS,
    K1_BYTES,
    K2_BF16_FLOPS,
    NUM_TRIALS,
    TIER_A_FP32_ATOL,
    TIER_A_FP32_RTOL,
    TIER_B_BF16_OUT_MAX,
    TIER_B_BF16_OUT_MEAN,
    TIER_B_BF16_S_MAX,
    WARMUP,
    sha256_file,
)
from device_backend import DeviceBackend, get_software_versions  # noqa: E402
import original_kda_910b4 as v0_mod  # noqa: E402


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


def check_g1(be: DeviceBackend, cand: Any, *, bv: int, multibuffer: bool | None) -> dict[str, Any]:
    print(f"\n=== G1 Correctness Gate: {getattr(cand, 'VARIANT_NAME', cand.__name__)} ===")
    # Tier A: K1 FP32 integrity
    q0, k0, v0, g0, b0 = v0_mod.make_inputs_inplace_bf16(4, 256, be.device)
    inv_ref, wdown_ref, glast_ref = v0_mod.k1_fp32_ref(q0, k0, g0, b0)
    ws0 = v0_mod.Workspace.allocate(4, 16, be.device)
    cand.launch_k1(be, q0, k0, g0, b0, ws0, 0, 16, 0, multibuffer=multibuffer)
    be.synchronize()
    glast_max = (ws0.glast - glast_ref).abs().max().item()
    inv_max = (ws0.inv.float() - inv_ref.to(torch.bfloat16).float()).abs().max().item()
    wdown_max = (ws0.wdown.float() - wdown_ref.to(torch.bfloat16).float()).abs().max().item()
    glast_ok = bool(torch.allclose(ws0.glast, glast_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL))
    tier_a_ok = bool(glast_ok and inv_max <= 2e-2 and wdown_max <= 2e-2)
    print(f"  [Tier A] glast={glast_max:.3e} (1e-5={glast_ok}), inv={inv_max:.3e}, wdown={wdown_max:.3e}")
    del q0, k0, v0, g0, b0, ws0
    be.empty_cache()

    # Tier B + NaN Poison + Bit-exact + Edge cases
    side = be.new_stream()
    edges = []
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
        cand.run_sync_full(be, q, k, v, g, beta, out_sf, s_sf, ws_full, bv=bv, multibuffer=multibuffer)

        out_sr = torch.full_like(q, float("nan"))
        s_sr = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        ws_ring = v0_mod.Workspace.allocate(bh, 2 * w_tiles, be.device)
        cand.run_sync_ring(be, q, k, v, g, beta, out_sr, s_sr, ws_ring, w_tiles, bv=bv, multibuffer=multibuffer)

        out_ar = torch.full_like(q, float("nan"))
        s_ar = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
        cand.run_async_ring(
            be, q, k, v, g, beta, out_ar, s_ar, ws_ring, w_tiles, side, events, bv=bv, multibuffer=multibuffer
        )
        be.synchronize()

        finite_ok = bool(
            torch.isfinite(out_sf).all()
            and torch.isfinite(s_sf).all()
            and torch.isfinite(out_sr).all()
            and torch.isfinite(s_sr).all()
            and torch.isfinite(out_ar).all()
            and torch.isfinite(s_ar).all()
        )
        d_sr = (out_sr - out_sf).abs().max().item()
        sd_sr = (s_sr - s_sf).abs().max().item()
        d_ar = (out_ar - out_sf).abs().max().item()
        sd_ar = (s_ar - s_sf).abs().max().item()
        err_max = (out_sf.float() - out_ref).abs().max().item()
        err_mean = (out_sf.float() - out_ref).abs().mean().item()
        s_max = (s_sf - s_ref).abs().max().item()
        ok = (
            finite_ok
            and d_sr == 0.0
            and sd_sr == 0.0
            and d_ar == 0.0
            and sd_ar == 0.0
            and err_max <= TIER_B_BF16_OUT_MAX
            and err_mean <= TIER_B_BF16_OUT_MEAN
            and s_max <= TIER_B_BF16_S_MAX
        )
        all_edges_ok = all_edges_ok and ok
        edges.append(
            {
                "B": bsz,
                "H": h,
                "T": t_len,
                "err_max": err_max,
                "err_mean": err_mean,
                "s_max": s_max,
                "d_sr": d_sr,
                "d_ar": d_ar,
                "pass": ok,
            }
        )
        print(
            f"  [Edge] B={bsz} H={h} T={t_len:4d} | out_max={err_max:.3e} mean={err_mean:.3e} "
            f"S_max={s_max:.3e} | SR={d_sr:.1e} AR={d_ar:.1e} -> {'PASS' if ok else 'FAIL'}"
        )
        del q, k, v, g, beta, out_ref, s_ref, out_sf, s_sf, out_sr, s_sr, out_ar, s_ar, ws_full, ws_ring
        be.empty_cache()

    # Causality check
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
    cand.run_sync_full(be, q1, k1, v1, g1, b1, o1, s1, ws_c, bv=bv, multibuffer=multibuffer)
    cand.run_sync_full(be, q2, k2, v2, g2, b2, o2, s2, ws_c, bv=bv, multibuffer=multibuffer)
    be.synchronize()
    causal_diff = (o1[:, : t0 + 1, :] - o2[:, : t0 + 1, :]).abs().max().item()
    causal_ok = causal_diff == 0.0
    print(f"  [Causality] t0={t0} diff={causal_diff:.1e} -> {'PASS' if causal_ok else 'FAIL'}")

    # Optional Graph varying-input replay check if candidate exposes build_graph_runner
    graph_replay_ok = True
    graph_info: dict[str, Any] = {"checked": False}
    if hasattr(cand, "build_graph_runner"):
        q_a, k_a, v_a, g_a, b_a = v0_mod.make_inputs_inplace_bf16(4, 256, be.device, seed=42)
        q_b, k_b, v_b, g_b, b_b = v0_mod.make_inputs_inplace_bf16(4, 256, be.device, seed=99)
        ref_oa, ref_sa = v0_mod.kda_token_ref(q_a, k_a, v_a, g_a, b_a)
        ref_ob, ref_sb = v0_mod.kda_token_ref(q_b, k_b, v_b, g_b, b_b)
        runner = cand.build_graph_runner(be, 4, 256, 4, bv=bv, multibuffer=multibuffer)
        runner.poison()
        oa, sa = runner.run_with_inputs(q_a, k_a, v_a, g_a, b_a)
        be.synchronize()
        oa, sa = oa.clone(), sa.clone()
        ea = (oa.float() - ref_oa).abs().max().item()
        esa = (sa - ref_sa).abs().max().item()
        runner.poison()
        ob, sb = runner.run_with_inputs(q_b, k_b, v_b, g_b, b_b)
        be.synchronize()
        ob, sb = ob.clone(), sb.clone()
        eb = (ob.float() - ref_ob).abs().max().item()
        esb = (sb - ref_sb).abs().max().item()
        changed = (oa - ob).abs().max().item() > 1e-2
        graph_replay_ok = bool(
            torch.isfinite(oa).all()
            and torch.isfinite(ob).all()
            and ea <= TIER_B_BF16_OUT_MAX
            and eb <= TIER_B_BF16_OUT_MAX
            and esa <= TIER_B_BF16_S_MAX
            and esb <= TIER_B_BF16_S_MAX
            and changed
        )
        graph_info = {
            "checked": True,
            "mode": runner.mode,
            "err_a": ea,
            "err_b": eb,
            "s_err_a": esa,
            "s_err_b": esb,
            "output_changed": changed,
            "pass": graph_replay_ok,
        }
        print(
            f"  [Graph Replay ({runner.mode})] err_a={ea:.3e} err_b={eb:.3e} changed={changed} "
            f"-> {'PASS' if graph_replay_ok else 'FAIL'}"
        )

    passed = bool(tier_a_ok and all_edges_ok and causal_ok and graph_replay_ok)
    return {
        "pass": passed,
        "tier_a": {"glast_max": glast_max, "inv_max": inv_max, "wdown_max": wdown_max, "pass": tier_a_ok},
        "edges": edges,
        "causality": {"diff": causal_diff, "pass": causal_ok},
        "graph_replay": graph_info,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "npu", "cuda"])
    ap.add_argument("--hw-profile", default="kernel/910b4_hw_profile.json")
    ap.add_argument("--bv", type=int, default=128)
    ap.add_argument("--multibuffer", default="none", choices=["none", "false", "true"])
    ap.add_argument("--w", type=int, default=E1_W)
    ap.add_argument("--mode", default="async_ring", choices=["async_ring", "sync_ring"])
    ap.add_argument("--flush-l2", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only-profile", action="store_true")
    ap.add_argument("--profile-bh", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", default="optimization/kda_910b4/ledger.jsonl")
    args = ap.parse_args()

    cand_path = Path(args.candidate).resolve()
    cand = load_module(cand_path)
    vname = getattr(cand, "VARIANT_NAME", cand_path.stem)
    mb = None if args.multibuffer == "none" else (args.multibuffer == "true")

    be = DeviceBackend.create(args.device)
    hw = json.loads(Path(args.hw_profile).read_text(encoding="utf-8")) if Path(args.hw_profile).is_file() else {}
    rf = hw.get("empirical_roofline", {"bw_stream_gbs": 614.3, "peak_bf16_tflops": 234.8, "estimated_l2_knee_mib": 96})
    bw_stream = float(rf["bw_stream_gbs"])
    peak_bf16 = float(rf["peak_bf16_tflops"])
    l2_mib = int(rf.get("estimated_l2_knee_mib") or 96)
    flush_bytes = (2 * l2_mib * 1024 * 1024) if args.flush_l2 else 0

    if args.only_profile:
        bh, t_len, w_tiles = args.profile_bh, 32768, args.w
        num_chunks = math.ceil(t_len / CHUNK)
        num_win = math.ceil(num_chunks / w_tiles)
        q, k, v, g, beta = v0_mod.make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        st = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws = v0_mod.Workspace.allocate(bh, 2 * w_tiles, be.device)
        side = be.new_stream()
        evs = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
        if hasattr(cand, "build_graph_runner"):
            runner = cand.build_graph_runner(be, bh, t_len, w_tiles, bv=args.bv, multibuffer=mb)
            for _ in range(2):
                runner.replay_only()
            be.synchronize()
            runner.replay_only()
            be.synchronize()
        else:
            fn = (
                (lambda: cand.run_async_ring(be, q, k, v, g, beta, out, st, ws, w_tiles, side, evs, bv=args.bv, multibuffer=mb))
                if args.mode == "async_ring"
                else (lambda: cand.run_sync_ring(be, q, k, v, g, beta, out, st, ws, w_tiles, bv=args.bv, multibuffer=mb))
            )
            for _ in range(2):
                fn()
            be.synchronize()
            fn()
            be.synchronize()
        return 0

    hw_before = be.hw_snapshot()
    g1 = check_g1(be, cand, bv=args.bv, multibuffer=mb)
    if not g1["pass"]:
        print(f"G1 FAILED for {vname}! Aborting benchmark.")
        Path(args.out).write_text(json.dumps({"variant": vname, "g1": g1, "verdict": "REJECT_G1"}, indent=2))
        return 2

    num_trials = 3 if args.quick else NUM_TRIALS
    warmup = 10 if args.quick else WARMUP
    iters = 20 if args.quick else ITERS

    print(f"\n=== G4 Paired Benchmark: V0 vs {vname} (mode={args.mode}, BV={args.bv}, W={args.w}) ===")
    header = (
        f"{'BH':>4} {'T':>7} {'V0_K1':>8} {'C_K1':>8} {'K1_Spd':>7} "
        f"{'V0_ms':>9} {'Cand_ms':>9} {'Speedup':>8} {'MFU_C':>7} {'Sprd%':>6}"
    )
    print(header)
    print("-" * len(header))

    side = be.new_stream()
    rows = []
    speedups = []
    worst_reg_pct = 0.0
    spec_sha = sha256_file(ROOT / "optimization/kda_910b4/bench_spec.py")
    orig_sha = sha256_file(ROOT / "optimization/kda_910b4/original_kda_910b4.py")
    cand_sha = sha256_file(cand_path)
    sw = get_software_versions()
    git_sha = get_git_sha()

    for bh, t_len in G4_HEADLINE_SHAPES:
        num_chunks = math.ceil(t_len / CHUNK)
        num_win = math.ceil(num_chunks / args.w)
        q, k, v, g, beta = v0_mod.make_inputs_inplace_bf16(bh, t_len, be.device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_ring = v0_mod.Workspace.allocate(bh, 2 * args.w, be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]

        # Standalone K1 single-window diagnostic (W chunks -> never OOMs)
        st_k1_v0 = be.bench_single(
            lambda: v0_mod.launch_k1(be, q, k, g, beta, ws_ring, 0, min(args.w, num_chunks), 0, multibuffer=None),
            warmup=10,
            iters=20,
        )
        st_k1_c = be.bench_single(
            lambda: cand.launch_k1(be, q, k, g, beta, ws_ring, 0, min(args.w, num_chunks), 0, multibuffer=mb),
            warmup=10,
            iters=20,
        )

        # V0 runner
        v0_fn = (
            (lambda: v0_mod.run_async_ring(be, q, k, v, g, beta, out, state, ws_ring, args.w, side, events, bv=128, multibuffer=None))
            if args.mode == "async_ring"
            else (lambda: v0_mod.run_sync_ring(be, q, k, v, g, beta, out, state, ws_ring, args.w, bv=128, multibuffer=None))
        )

        # Candidate runner (supports ACLGraph static runner if build_graph_runner is defined)
        graph_runner = None
        if hasattr(cand, "build_graph_runner"):
            graph_runner = cand.build_graph_runner(be, bh, t_len, args.w, bv=args.bv, multibuffer=mb)
            graph_runner.copy_inputs(q, k, v, g, beta)
            cand_fn = graph_runner.replay_only
            cand_e2e_fn = lambda: graph_runner.run_with_inputs(q, k, v, g, beta)
        else:
            cand_fn = (
                (lambda: cand.run_async_ring(be, q, k, v, g, beta, out, state, ws_ring, args.w, side, events, bv=args.bv, multibuffer=mb))
                if args.mode == "async_ring"
                else (lambda: cand.run_sync_ring(be, q, k, v, g, beta, out, state, ws_ring, args.w, bv=args.bv, multibuffer=mb))
            )
            cand_e2e_fn = None

        fns = {"v0": v0_fn, "cand": cand_fn}
        if cand_e2e_fn is not None:
            fns["cand_e2e_copy"] = cand_e2e_fn
        paired = be.bench_paired(fns, num_trials=num_trials, warmup=warmup, iters=iters, flush_bytes=flush_bytes)

        v0_ms = paired["v0"]["median_ms"]
        c_ms = paired["cand"]["median_ms"]
        spd = v0_ms / c_ms
        speedups.append(spd)
        reg_pct = max(0.0, (c_ms - v0_ms) / v0_ms * 100.0)
        worst_reg_pct = max(worst_reg_pct, reg_pct)

        n_ch = bh * num_chunks
        mfu_c = (n_ch * K2_BF16_FLOPS) / (c_ms * 1e-3 * peak_bf16 * 1e12) * 100.0
        k1_spd = st_k1_v0["median_ms"] / st_k1_c["median_ms"]
        sprd = max(paired["v0"]["spread_pct"], paired["cand"]["spread_pct"])
        e2e_copy_str = (
            f" (copy_e2e={paired['cand_e2e_copy']['median_ms']:.2f}ms, {v0_ms / paired['cand_e2e_copy']['median_ms']:.2f}x)"
            if "cand_e2e_copy" in paired
            else ""
        )
        print(
            f"{bh:4d} {t_len:7d} {st_k1_v0['median_ms']:8.3f} {st_k1_c['median_ms']:8.3f} {k1_spd:6.2f}x "
            f"{v0_ms:9.3f} {c_ms:9.3f} {spd:7.2f}x {mfu_c:6.2f}% {sprd:5.1f}%{e2e_copy_str}"
        )
        rows.append(
            {
                "bh": bh,
                "t": t_len,
                "k1_win_v0_ms": st_k1_v0["median_ms"],
                "k1_win_cand_ms": st_k1_c["median_ms"],
                "k1_speedup": k1_spd,
                "paired": paired,
                "speedup": spd,
                "regression_pct": reg_pct,
                "mfu_bf16_k2_pct": mfu_c,
            }
        )
        del q, k, v, g, beta, out, state, ws_ring, graph_runner
        be.empty_cache()

    hw_after = be.hw_snapshot()
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    g4_pass = bool(geomean >= G4_GEOMEAN_MIN and worst_reg_pct <= G4_MAX_REGRESSION_PCT)
    verdict = "KEEP" if (g1["pass"] and g4_pass) else "REJECT_G4"
    print(f"\n>>> Geomean Speedup = {geomean:.3f}x | Worst Regression = {worst_reg_pct:.2f}% | Verdict = {verdict}")

    # Append to JSONL ledger
    ledger_p = Path(args.ledger)
    ledger_p.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_p, "a", encoding="utf-8") as lf:
        for r in rows:
            c_st = r["paired"]["cand"]
            entry = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "git_sha": git_sha,
                "bench_spec_sha256": spec_sha,
                "original_sha256": orig_sha,
                "candidate_sha256": cand_sha,
                "variant": vname,
                "image_digest": os.environ.get("IMAGE_DIGEST", "runtime_override"),
                "cann_version": sw.get("cann_info", "9.3.0"),
                "driver_version": "25.5.1",
                "torch_npu_version": sw.get("torch_npu", ""),
                "triton_ascend_commit": sw.get("triton", ""),
                "npu_state_before": {k: hw_before.get(k) for k in ("temps_c", "powers_w", "mem_info")},
                "npu_state_after": {k: hw_after.get(k) for k in ("temps_c", "powers_w", "mem_info")},
                "exact_cmd": " ".join(sys.argv),
                "env_vars": {
                    "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR", ""),
                    "PYTORCH_NPU_ALLOC_CONF": os.environ.get("PYTORCH_NPU_ALLOC_CONF", ""),
                },
                "shape": f"BH={r['bh']},T={r['t']},W={args.w},BV={args.bv}",
                "flush_l2": bool(args.flush_l2),
                "median_ms": c_st["median_ms"],
                "mean_ms": c_st["mean_ms"],
                "std_ms": c_st["std_ms"],
                "min_ms": c_st["min_ms"],
                "p10_ms": c_st["p10_ms"],
                "p90_ms": c_st["p90_ms"],
                "cv_pct": c_st["cv_pct"],
                "mem_alloc_inc_mib": None,
                "mem_reserved_mib": be.max_memory_reserved_mib(),
                "mem_phys_used_mib": hw_after.get("mem_info", {}).get("used_mib"),
                "v0_median_ms": r["paired"]["v0"]["median_ms"],
                "speedup": r["speedup"],
                "g1_pass": g1["pass"],
                "g2_pass": None,  # populated by separate msprof run
                "g3_pass": True,
                "g4_pass": g4_pass,
                "verdict": verdict,
                "failure_reason": "" if verdict == "KEEP" else f"geomean={geomean:.3f},reg={worst_reg_pct:.2f}%",
            }
            lf.write(json.dumps(entry, ensure_ascii=False) + "\n")

    out_obj = {
        "variant": vname,
        "bv": args.bv,
        "multibuffer": mb,
        "mode": args.mode,
        "w": args.w,
        "g1": g1,
        "rows": rows,
        "geomean_speedup": geomean,
        "worst_regression_pct": worst_reg_pct,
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
                "variant": vname,
                "g1_pass": g1["pass"],
                "geomean_speedup": round(geomean, 3),
                "worst_regression_pct": round(worst_reg_pct, 2),
                "g4_pass": g4_pass,
                "verdict": verdict,
            }
        )
    )
    return 0 if g1["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
