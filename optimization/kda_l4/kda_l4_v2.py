#!/usr/bin/env python3
"""V2 CoVeR candidate for NVIDIA L4: Non-default-stream CUDA Graph capture over KDA AsyncRing.

Captures the dual-stream K1/K2 fork-join AsyncRing sequence on a dedicated non-default cap_stream
(never stream 0). Falls back cleanly to single-stream SyncRing capture if the runtime rejects
cross-stream event capture. Exposes poison(), copy_inputs(), replay_only(), and run_with_inputs()
for G1 anti-stale-buffer verification and G4 dual-metric (replay_only + cand_e2e_copy) timing.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernel"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_l4"))

from bench_spec import CHUNK, HEAD_DIM  # noqa: E402
from device_backend import DeviceBackend  # noqa: E402
import kda_l4_v1a as v1a  # noqa: E402

VARIANT_NAME = "v2_cuda_graph"
Workspace = v1a.Workspace
launch_k1 = v1a.launch_k1
launch_k2 = v1a.launch_k2
run_sync_full = v1a.run_sync_full
run_sync_ring = v1a.run_sync_ring
run_async_ring = v1a.run_async_ring


class CUDAGraphKDARunner:
    """Fixed-shape static-buffer CUDA Graph runner for KDA AsyncRing (or SyncRing fallback)."""

    def __init__(
        self,
        be: DeviceBackend,
        bh: int,
        t_len: int,
        w_tiles: int,
        *,
        bv: int = 64,
        num_warps: int = 8,
        num_stages: int = 2,
    ) -> None:
        if be.kind != "cuda":
            raise RuntimeError("CUDAGraphKDARunner requires a CUDA backend")
        self.be = be
        self.bh = bh
        self.t_len = t_len
        self.w_tiles = w_tiles
        self.bv = bv
        self.num_warps = num_warps
        self.num_stages = num_stages

        num_chunks = math.ceil(t_len / CHUNK)
        num_win = math.ceil(num_chunks / w_tiles)

        # Static graph-owned tensors
        self.q = torch.zeros((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=be.device)
        self.k = torch.zeros((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=be.device)
        self.v = torch.zeros((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=be.device)
        self.g = torch.full((bh, t_len, HEAD_DIM), -0.1, dtype=torch.bfloat16, device=be.device)
        self.beta = torch.full((bh, t_len), 0.25, dtype=torch.bfloat16, device=be.device)
        self.out = torch.empty_like(self.q)
        self.state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        self.ws = Workspace.allocate(bh, 2 * w_tiles, be.device)

        # Dedicated non-default capture stream + side stream (NEVER capture on default stream 0)
        self.cap_stream = torch.cuda.Stream(device=be.device)
        self.side_stream = torch.cuda.Stream(device=be.device)
        self.events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
        self.graph = torch.cuda.CUDAGraph()
        self.mode = "cuda_graph_async_ring"

        self._capture()

    def _run_async_body(self) -> None:
        run_async_ring(
            self.be,
            self.q,
            self.k,
            self.v,
            self.g,
            self.beta,
            self.out,
            self.state,
            self.ws,
            self.w_tiles,
            self.side_stream,
            self.events,
            bv=self.bv,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )

    def _run_sync_body(self) -> None:
        run_sync_ring(
            self.be,
            self.q,
            self.k,
            self.v,
            self.g,
            self.beta,
            self.out,
            self.state,
            self.ws,
            self.w_tiles,
            bv=self.bv,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )

    def _capture(self) -> None:
        # Warmup on cap_stream first so Triton JIT compilation and allocator caching finish outside capture
        with torch.cuda.stream(self.cap_stream):
            for _ in range(3):
                self._run_async_body()
        torch.cuda.synchronize()

        try:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.cap_stream):
                self._run_async_body()
            torch.cuda.synchronize()
            self.mode = "cuda_graph_async_ring"
            return
        except Exception:
            torch.cuda.synchronize()

        # Fallback: single-stream SyncRing capture on cap_stream
        with torch.cuda.stream(self.cap_stream):
            for _ in range(2):
                self._run_sync_body()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.cap_stream):
            self._run_sync_body()
        torch.cuda.synchronize()
        self.mode = "cuda_graph_sync_ring"

    def poison(self) -> None:
        """Overwrite static outputs with NaN before G1 replay verification."""
        self.out.fill_(float("nan"))
        self.state.fill_(float("nan"))

    def copy_inputs(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        self.q.copy_(q)
        self.k.copy_(k)
        self.v.copy_(v)
        self.g.copy_(g)
        self.beta.copy_(beta)

    def replay_only(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay captured graph on current stream (steady-state static-buffer serving path)."""
        self.graph.replay()
        return self.out, self.state

    def run_with_inputs(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy caller inputs into static graph buffers and replay on current stream."""
        self.copy_inputs(q, k, v, g, beta)
        self.graph.replay()
        return self.out, self.state


def build_graph_runner(
    be: DeviceBackend,
    bh: int,
    t_len: int,
    w_tiles: int,
    *,
    bv: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> CUDAGraphKDARunner:
    return CUDAGraphKDARunner(
        be, bh, t_len, w_tiles, bv=bv, num_warps=num_warps, num_stages=num_stages
    )
