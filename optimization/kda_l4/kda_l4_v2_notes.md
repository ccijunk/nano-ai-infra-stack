# V2 Pre-Registered Hypothesis — Dual-Stream CUDA Graph Replay on NVIDIA L4 (`sm_89`)

> Pre-registered before running L4 evaluation (CoVeR single-variable discipline on top of winning V1a/V1b/V1c config).

## 1. Bottleneck Diagnosis

For `AsyncRing` with `W` chunks per window and `num_windows = ceil(num_chunks / W)`:
- Each eager forward call executes a Python loop issuing `2 * num_windows` Triton kernel launches (`K1` on `side_stream`, `K2` on `main_stream`) plus `2 * num_windows + 1` CUDA event `record`/`wait_event` host calls.
- On Colab virtualized CPUs (typically 2–4 vCPUs) + L4, once V1a (`v_split`) accelerates K2 kernel execution, the Python dispatch tax at small shapes (`BH=8, T=8K` where total GPU time is `< 2 ms`, or small `W`) becomes a visible fraction of wall time.
- Step 0 empirically measures `Eager launch latency` vs `CUDAGraph replay latency` on this exact Colab host.

## 2. Single-Variable Change (`V1* → V2`)

- **Changed variable**: Capture the fixed-shape dual-stream `AsyncRing` launch sequence into a `torch.cuda.CUDAGraph` on a **non-default** `cap_stream`, preserving the exact `fork` (`cap_stream → side_stream`) and `join` (`side_stream → cap_stream`) event dependencies inside the graph.
- **Fallback**: If the driver/PyTorch runtime rejects cross-stream event capture, fall back cleanly to capturing `SyncRing` on `cap_stream` and tag `mode = "cuda_graph_sync_ring"` (explicitly visible in `G1` output and JSON).
- **Frozen variables**: Exact K1 & K2 kernels, `BV`, `num_warps`, `num_stages`, `W`, `CHUNK=16`.

## 3. Correctness & Anti-Cheating Discipline

- **Never capture on stream 0**: Always create dedicated `cap_stream` and `side_stream` and run 3 warmup passes on `cap_stream` before `torch.cuda.graph(..., stream=cap_stream)` so Triton JIT and allocator caching never occur during capture.
- **Anti-stale-buffer proof**: `eval_variant.py` calls `runner.poison()` (filling static `out` and `state` with `NaN`), runs input `A` (`seed=42`), clones `(oa, sa)`, calls `runner.poison()` again, runs input `B` (`seed=99`), clones `(ob, sb)`, and verifies BOTH match FP32 token reference AND `(oa - ob).abs().max() > 1e-2`.
- **Dual timing disclosure**: `eval_variant.py` reports BOTH:
  - `cand` (`replay_only`: steady-state static-buffer graph replay, matching static-graph serving engines like vLLM CUDA Graph capture)
  - `cand_e2e_copy` (`copy_inputs + replay`: includes D2D copy cost when caller supplies dynamic input pointers)

## 4. Quantitative Prediction

- Greatest speedup at low-compute / high-launch-ratio shapes (`BH=8, T=8K` and `BH=8, T=32K`): expected `+5%` to `+25%` over eager V1a.
- At compute/bandwidth-dominated large shapes (`BH=32, T=128K`), eager Python dispatch is already hidden behind `~15–30 ms` of GPU work, so `replay_only` should match (`~1.00×–1.03×`, zero regression), while `cand_e2e_copy` will show the exact D2D copy overhead (`5 × BH × T × D × 2 B / BW`).
