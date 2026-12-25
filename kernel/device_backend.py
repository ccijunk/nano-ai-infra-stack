#!/usr/bin/env python3
"""Device abstraction layer for CUDA and Ascend NPU (torch_npu) KDA experiments.

Isolates:
  - Stream / Event / synchronize / memory accounting APIs
  - CUDA-only Triton launch hints (num_warps, num_stages) vs triton-ascend options (multibuffer)
  - Paired interleaved timing with inner-loop amplification (< 1 ms) and optional L2 flush
  - Pre/post hardware state snapshots (npu-smi / nvidia-smi)
"""

from __future__ import annotations

import math
import os
import re
import statistics
import subprocess
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable

import torch


@dataclass
class DeviceBackend:
    kind: str  # "npu" or "cuda"
    device: torch.device
    mod: Any

    @classmethod
    def create(cls, requested: str = "auto", device_index: int = 0) -> "DeviceBackend":
        req = requested.lower()
        if req in ("auto", "npu"):
            try:
                import torch_npu  # noqa: F401

                if hasattr(torch, "npu") and torch.npu.is_available():
                    torch.npu.set_device(device_index)
                    return cls(kind="npu", device=torch.device(f"npu:{device_index}"), mod=torch.npu)
            except ImportError:
                if req == "npu":
                    raise RuntimeError("Requested --device npu, but torch_npu is not installed.")
        if req in ("auto", "cuda"):
            if torch.cuda.is_available():
                torch.cuda.set_device(device_index)
                return cls(kind="cuda", device=torch.device(f"cuda:{device_index}"), mod=torch.cuda)
        raise RuntimeError(f"No supported accelerator available for requested device='{requested}'.")

    def synchronize(self) -> None:
        self.mod.synchronize(self.device)

    def empty_cache(self) -> None:
        self.mod.empty_cache()

    def current_stream(self) -> Any:
        return self.mod.current_stream(self.device)

    def new_stream(self) -> Any:
        return self.mod.Stream(device=self.device)

    def stream_ctx(self, stream: Any) -> Any:
        return self.mod.stream(stream) if stream is not None else nullcontext()

    def new_event(self, enable_timing: bool = False) -> Any:
        return self.mod.Event(enable_timing=enable_timing)

    def reset_peak_memory_stats(self) -> None:
        self.mod.reset_peak_memory_stats(self.device)

    def max_memory_allocated_mib(self) -> float:
        return float(self.mod.max_memory_allocated(self.device)) / (1024.0 * 1024.0)

    def max_memory_reserved_mib(self) -> float:
        return float(self.mod.max_memory_reserved(self.device)) / (1024.0 * 1024.0)

    def mem_get_info_mib(self) -> dict[str, float]:
        free_b, total_b = self.mod.mem_get_info(self.device)
        used_b = total_b - free_b
        scale = 1024.0 * 1024.0
        return {
            "free_mib": free_b / scale,
            "used_mib": used_b / scale,
            "total_mib": total_b / scale,
        }

    def device_name(self) -> str:
        if hasattr(self.mod, "get_device_name"):
            return str(self.mod.get_device_name(self.device))
        return self.kind

    def launch_kwargs(
        self,
        *,
        num_warps: int | None = None,
        num_stages: int | None = None,
        multibuffer: bool | None = None,
    ) -> dict[str, Any]:
        """Isolate CUDA-only launch hints from triton-ascend compile options."""
        if self.kind == "cuda":
            kw: dict[str, Any] = {}
            if num_warps is not None:
                kw["num_warps"] = num_warps
            if num_stages is not None:
                kw["num_stages"] = num_stages
            return kw
        # Ascend NPU (triton-ascend): omit CUDA num_warps/num_stages; pass multibuffer only if requested
        kw = {}
        if multibuffer is not None:
            kw["multibuffer"] = multibuffer
        return kw

    def hw_snapshot(self) -> dict[str, Any]:
        """Capture lightweight pre/post hardware health & frequency snapshot."""
        snap: dict[str, Any] = {"kind": self.kind, "device": str(self.device), "name": self.device_name()}
        if self.kind == "npu":
            try:
                out = subprocess.run(
                    ["npu-smi", "info"], capture_output=True, text=True, timeout=10, check=False
                )
                snap["npu_smi_rc"] = out.returncode
                snap["npu_smi_raw"] = out.stdout[:2000]
                temps = re.findall(r"\b(\d{2,3})\s*C\b", out.stdout)
                if temps:
                    snap["temps_c"] = [int(t) for t in temps]
                powers = re.findall(r"\b(\d+(?:\.\d+)?)\s*W\b", out.stdout)
                if powers:
                    snap["powers_w"] = [float(p) for p in powers]
            except Exception as exc:
                snap["npu_smi_err"] = str(exc)
        else:
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,clocks_throttle_reasons.active",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                raw = out.stdout.strip()
                snap["nvidia_smi_raw"] = raw
                if raw:
                    parts = [p.strip() for p in raw.splitlines()[0].split(",")]
                    if len(parts) >= 7:
                        snap["gpu_name"] = parts[0]
                        try:
                            snap["temps_c"] = [int(float(parts[1]))]
                        except ValueError:
                            pass
                        try:
                            snap["powers_w"] = [float(parts[2])]
                        except ValueError:
                            pass
                        try:
                            snap["power_limit_w"] = float(parts[3])
                        except ValueError:
                            pass
                        try:
                            snap["clocks_sm_mhz"] = int(float(parts[4]))
                            snap["clocks_mem_mhz"] = int(float(parts[5]))
                        except ValueError:
                            pass
                        snap["throttle_reasons"] = parts[6]
            except Exception as exc:
                snap["nvidia_smi_err"] = str(exc)
        snap["mem_info"] = self.mem_get_info_mib()
        return snap

    def bench_single(
        self,
        fn: Callable[[], Any],
        *,
        warmup: int = 20,
        iters: int = 50,
        flush_buf: torch.Tensor | None = None,
        min_window_ms: float = 1.0,
    ) -> dict[str, Any]:
        """Measure one callable with Event timing, inner-loop amplification, and optional L2 flush."""
        for _ in range(warmup):
            fn()
        self.synchronize()

        # Probe single-call latency to decide inner-loop amplification
        s0 = self.new_event(enable_timing=True)
        e0 = self.new_event(enable_timing=True)
        s0.record()
        fn()
        e0.record()
        self.synchronize()
        probe_ms = max(float(s0.elapsed_time(e0)), 1e-4)
        inner = max(1, int(math.ceil(min_window_ms / probe_ms))) if probe_ms < min_window_ms else 1

        samples_ms: list[float] = []
        for _ in range(iters):
            if flush_buf is not None:
                flush_buf.fill_(1)
            s = self.new_event(enable_timing=True)
            e = self.new_event(enable_timing=True)
            s.record()
            for _ in range(inner):
                fn()
            e.record()
            self.synchronize()
            samples_ms.append(float(s.elapsed_time(e)) / inner)

        samples_sorted = sorted(samples_ms)
        n = len(samples_sorted)
        med = statistics.median(samples_sorted)
        mean = statistics.fmean(samples_sorted)
        std = statistics.stdev(samples_sorted) if n > 1 else 0.0
        p10 = samples_sorted[max(0, int(0.10 * (n - 1)))]
        p90 = samples_sorted[min(n - 1, int(0.90 * (n - 1)))]
        spread_pct = ((p90 - p10) / med * 100.0) if med > 0 else 0.0
        cv_pct = (std / mean * 100.0) if mean > 0 else 0.0
        return {
            "median_ms": med,
            "mean_ms": mean,
            "std_ms": std,
            "min_ms": samples_sorted[0],
            "p10_ms": p10,
            "p90_ms": p90,
            "cv_pct": cv_pct,
            "spread_pct": spread_pct,
            "inner": inner,
            "noisy": spread_pct > 5.0,
            "samples_ms": samples_ms,
        }

    def bench_paired(
        self,
        fns: dict[str, Callable[[], Any]],
        *,
        num_trials: int = 5,
        warmup: int = 20,
        iters: int = 50,
        flush_bytes: int = 0,
    ) -> dict[str, dict[str, Any]]:
        """Interleaved paired A/B(/C) timing across num_trials alternating orders (pooled p10/p90)."""
        flush_buf = (
            torch.empty((flush_bytes // 4,), dtype=torch.int32, device=self.device)
            if flush_bytes > 0
            else None
        )
        names = list(fns.keys())
        # Warm up all candidates first so compilation never leaks into trial 0
        for name in names:
            for _ in range(warmup):
                fns[name]()
        self.synchronize()

        per_trial_meds: dict[str, list[float]] = {k: [] for k in names}
        pooled_samples: dict[str, list[float]] = {k: [] for k in names}
        all_stats: dict[str, list[dict[str, Any]]] = {k: [] for k in names}
        iters_per_trial = max(10, iters // num_trials)

        for trial in range(num_trials):
            order = names if (trial % 2 == 0) else list(reversed(names))
            for name in order:
                st = self.bench_single(
                    fns[name],
                    warmup=2,
                    iters=iters_per_trial,
                    flush_buf=flush_buf,
                )
                per_trial_meds[name].append(st["median_ms"])
                pooled_samples[name].extend(st["samples_ms"])
                all_stats[name].append(st)

        del flush_buf
        self.empty_cache()

        summary: dict[str, dict[str, Any]] = {}
        for name in names:
            pooled = sorted(pooled_samples[name])
            n_p = len(pooled)
            meds = sorted(per_trial_meds[name])
            med = statistics.median(pooled)
            mean = statistics.fmean(pooled)
            std = statistics.stdev(pooled) if n_p > 1 else 0.0
            p10 = pooled[max(0, int(0.10 * (n_p - 1)))]
            p90 = pooled[min(n_p - 1, int(0.90 * (n_p - 1)))]
            spread_pct = ((p90 - p10) / med * 100.0) if med > 0 else 0.0
            trial_mean = statistics.fmean(meds)
            trial_std = statistics.stdev(meds) if len(meds) > 1 else 0.0
            cv_pct = (trial_std / trial_mean * 100.0) if trial_mean > 0 else 0.0
            summary[name] = {
                "median_ms": med,
                "mean_ms": mean,
                "std_ms": std,
                "min_ms": pooled[0],
                "p10_ms": p10,
                "p90_ms": p90,
                "cv_pct": cv_pct,
                "spread_pct": spread_pct,
                "inner": all_stats[name][0]["inner"],
                "trial_medians_ms": per_trial_meds[name],
                "noisy": spread_pct > 5.0,
            }
        return summary


def inspect_triton_compiled(compiled: Any) -> dict[str, Any]:
    """Defensively extract Triton 3.x register/SMEM/spill counts + ground-truth PTX local ops."""
    meta = getattr(compiled, "metadata", None)
    n_regs = getattr(compiled, "n_regs", None)
    if n_regs is None and meta is not None:
        n_regs = getattr(meta, "n_regs", None)
    n_spills = getattr(compiled, "n_spills", None)
    if n_spills is None and meta is not None:
        n_spills = getattr(meta, "n_spills", None)
    shared = getattr(meta, "shared", None) if meta is not None else None
    if shared is None:
        shared = getattr(compiled, "shared", None)
    ptx = ""
    asm = getattr(compiled, "asm", None)
    if isinstance(asm, dict):
        ptx = str(asm.get("ptx", "") or "")
    local_decl = len(re.findall(r"\.local\b", ptx))
    ld_local = len(re.findall(r"\bld\.local\b", ptx))
    st_local = len(re.findall(r"\bst\.local\b", ptx))
    return {
        "n_regs": int(n_regs) if n_regs is not None else None,
        "n_spills": int(n_spills) if n_spills is not None else None,
        "shared_bytes": int(shared) if shared is not None else None,
        "ptx_local_decl": local_decl,
        "ptx_ld_local": ld_local,
        "ptx_st_local": st_local,
        "ptx_local_ops": ld_local + st_local,
    }


def get_software_versions() -> dict[str, str]:
    info: dict[str, str] = {
        "torch": getattr(torch, "__version__", "unknown"),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
    }
    try:
        import torch_npu

        info["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
    except ImportError:
        info["torch_npu"] = "not_installed"
    try:
        import triton

        info["triton"] = getattr(triton, "__version__", "unknown")
        info["triton_path"] = getattr(triton, "__file__", "")
    except ImportError:
        info["triton"] = "not_installed"

    # CANN version detection from standard Ascend toolkit metadata
    cann_root = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    for cand in (
        os.path.join(cann_root, "version.cfg"),
        os.path.join(cann_root, "aarch64-linux", "ascend_toolkit_install.info"),
        os.path.join(cann_root, "x86_64-linux", "ascend_toolkit_install.info"),
    ):
        if os.path.isfile(cand):
            try:
                with open(cand, encoding="utf-8", errors="ignore") as f:
                    info["cann_info"] = f.read().strip()[:400]
                break
            except OSError:
                pass
    return info
