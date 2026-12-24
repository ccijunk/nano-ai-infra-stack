#!/usr/bin/env python3
"""V4 Ascend 910B4 KDA kernel: ACLGraph (torch.npu.NPUGraph) capture over V3 windowed ring.

Single variable changed vs kda_910b4_v3.py (V3):
  - Captures the frozen W=32 windowed execution loop into `torch.npu.NPUGraph` (attempting
    dual-stream async_ring capture first, with logged fallback to single-stream sync_ring
    capture if CANN rejects cross-stream Triton capture).
  - Exposes `build_graph_runner` with explicit NaN buffer poisoning and varying-input replay
    validation in eval_variant.py (reporting both pure replay and copy-inclusive E2E latency).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernel"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_910b4"))

from bench_spec import CHUNK, HEAD_DIM  # noqa: E402
from device_backend import DeviceBackend  # noqa: E402
from kda_910b4_v3 import (  # noqa: E402
    Workspace,
    launch_k1,
    launch_k2,
    run_async_ring,
    run_sync_full,
    run_sync_ring,
)

VARIANT_NAME = "v4_v3_aclgraph"


class ACLGraphKDARunner:
    """Static-buffer NPUGraph / CUDAGraph runner for V3 KDA ring execution."""

    def __init__(
        self,
        be: DeviceBackend,
        bh: int,
        t_len: int,
        w_tiles: int,
        *,
        bv: int = 128,
        multibuffer: bool | None = None,
    ) -> None:
        self.be = be
        self.bh = bh
        self.t_len = t_len
        self.w_tiles = w_tiles
        self.bv = bv
        self.multibuffer = multibuffer

        num_chunks = math.ceil(t_len / CHUNK)
        num_win = math.ceil(num_chunks / w_tiles)
        dev = be.device

        self.q = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.k = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.v = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.g = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.beta = torch.empty((bh, t_len), dtype=torch.bfloat16, device=dev)
        self.out = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=dev)
        self.ws = Workspace.allocate(bh, 2 * w_tiles, dev)
        self.side = be.new_stream()
        self.events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]

        # Initialize static inputs to finite values for warmup & capture
        self.q.zero_()
        self.k.zero_()
        self.v.zero_()
        self.g.fill_(-0.1)
        self.beta.fill_(0.2)

        graph_cls = getattr(be.mod, "NPUGraph" if be.kind == "npu" else "CUDAGraph")

        # 1. Warmup on eager stream before graph capture (ensures Triton JIT is already cached)
        for _ in range(3):
            run_async_ring(
                be,
                self.q,
                self.k,
                self.v,
                self.g,
                self.beta,
                self.out,
                self.state,
                self.ws,
                w_tiles,
                self.side,
                self.events,
                bv=bv,
                multibuffer=multibuffer,
            )
        be.synchronize()

        # 2. Try dual-stream async_ring graph capture first; fallback to single-stream sync_ring
        self.mode = "async_ring_graph"
        try:
            self.graph = graph_cls()
            cap_stream = be.new_stream()
            be.synchronize()
            with be.stream_ctx(cap_stream):
                with be.mod.graph(self.graph, stream=cap_stream):
                    run_async_ring(
                        be,
                        self.q,
                        self.k,
                        self.v,
                        self.g,
                        self.beta,
                        self.out,
                        self.state,
                        self.ws,
                        w_tiles,
                        self.side,
                        self.events,
                        bv=bv,
                        multibuffer=multibuffer,
                    )
            be.synchronize()
        except Exception as exc_async:
            self.mode = f"sync_ring_graph(fallback:{str(exc_async)[:60]})"
            for _ in range(2):
                run_sync_ring(
                    be,
                    self.q,
                    self.k,
                    self.v,
                    self.g,
                    self.beta,
                    self.out,
                    self.state,
                    self.ws,
                    w_tiles,
                    bv=bv,
                    multibuffer=multibuffer,
                )
            be.synchronize()
            self.graph = graph_cls()
            cap_stream = be.new_stream()
            with be.stream_ctx(cap_stream):
                with be.mod.graph(self.graph, stream=cap_stream):
                    run_sync_ring(
                        be,
                        self.q,
                        self.k,
                        self.v,
                        self.g,
                        self.beta,
                        self.out,
                        self.state,
                        self.ws,
                        w_tiles,
                        bv=bv,
                        multibuffer=multibuffer,
                    )
            be.synchronize()

    def poison(self) -> None:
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
        self.copy_inputs(q, k, v, g, beta)
        self.graph.replay()
        return self.out, self.state


def build_graph_runner(
    be: DeviceBackend,
    bh: int,
    t_len: int,
    w_tiles: int,
    *,
    bv: int = 128,
    multibuffer: bool | None = None,
) -> ACLGraphKDARunner:
    return ACLGraphKDARunner(be, bh, t_len, w_tiles, bv=bv, multibuffer=multibuffer)
