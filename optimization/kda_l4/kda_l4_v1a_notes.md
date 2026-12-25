# V1a Pre-Registered Hypothesis — K2 `v_split` (`BV ∈ {64, 32}`) on NVIDIA L4 (`sm_89`)

> Pre-registered before running L4 evaluation (CoVeR single-variable discipline).

## 1. Bottleneck Diagnosis (Mirror of Ascend 910B4)

Unlike Ascend 910B4 (where K1 was scalar-bound at `aiv_scalar_ratio = 90.1%` and K1 launch overhead dominated), NVIDIA L4 (`sm_89`, 58 SMs, 65,536 registers/SM, 48 warps/SM max, 48 MiB L2) exhibits the exact **mirror bottleneck**:
- **K1 (`_k1_prepare_kernel`)** is already healthy Memory-Bound at `70.4%–77.4%` empirical GDDR6 bandwidth.
- **K2 (`_k2_recurrence_kernel`, V0 `BV=128`)** accounts for `64.4%–88.4%` of `K1+K2` kernel time and holds an entire FP32 `[128, 128]` state tile (`64 KiB` = `16,384` FP32 elements) live across the chunk loop.
- On `sm_89` with `num_warps=8` (`256 threads/CTA`), `16,384 / 256 = 64` FP32 registers/thread are consumed by `S` alone before `tl.dot` accumulators (`u`, `v_new`, `o`), `S_bf16`, and loop temporaries, driving register usage to the PTXAS ceiling (`255 regs/thread`).
- At `255 regs/thread × 256 threads = 65,280 regs/CTA` vs `65,536 regs/SM`:
  - Max resident CTAs/SM is hard-capped at **`1 CTA/SM`** (`8 / 48 warps = 16.7%` theoretical warp occupancy).
  - At `BH = 8`, `grid = (8, 1)` activates only **`8 / 58 = 13.8%` of SMs**, leaving `86%` of L4 idle and losing to `fla` (which splits `BV`).
  - Even at `BH = 58`, `1 CTA/SM` lacks inter-CTA latency hiding for GDDR6 loads and Tensor Core pipelines.

## 2. Single-Variable Change (`V0 → V1a`)

- **Changed variable**: Split K2 along the `D_v = 128` dimension with `BV ∈ {64, 32}` and 2D grid `(BH, 128 // BV)`.
- **Frozen variables**: K1 unchanged (`num_warps=4`), `CHUNK=16`, `W=W*`, `num_warps=8`, `num_stages=2`, scalar `int64` + tile `int32` indexing, tail masking, Ring buffer architecture.

## 3. Quantitative Mechanism & Trade-off Prediction

| Config | `grid` at `BH=8` / `BH=32` / `BH=58` | `S` tile (`FP32`) | Target `regs/thread` (`sm_89`, 256 thr) | Max CTAs/SM (reg limit) | Workspace Read Amp (`q_d, w_down, k_decay, inv, mqk`) |
| --- | --- | --- | --- | --- | --- |
| V0 (`BV=128`) | `8` / `32` / `58` | `128×128` (`64 KiB`) | `~255` (spills possible) | `1` (`16.7%` occ) | `1×` |
| **V1a (`BV=64`)** | `16` / `64` / `116` | `128×64` (`32 KiB`) | `≤ 128` | **`2`** (`33.3%` occ) | `2×` (absorbed by 48 MiB L2 when `WS < 24 MiB`) |
| **V1a (`BV=32`)** | `32` / `128` / `232` | `128×32` (`16 KiB`) | `≤ 80` or `≤ 64` | **`3` or `4`** (`50%–66.7%` occ) | `4×` (L2 bandwidth pressure risk at large `BH`) |

**Falsifiable predictions**:
1. `inspect_triton_compiled` will show `compiled_n_regs` dropping from `~255` (`BV=128`) to `≤ 128` (`BV=64`) and `≤ 80` (`BV=32`), with `ptx_local_ops` (`ld.local`/`st.local`) dropping to `0`.
2. At `BH=8` (`T=8K, 32K`) and `BH=16, 32`, `BV=64` (and possibly `BV=32`) should deliver large speedups (`≥ 1.35×` at `BH=8`, `≥ 1.15×` geomean across the 6 headline shapes) by raising both active SMs (`8 → 16/32`) and resident CTAs/SM (`1 → 2/3`).
3. At `BH=58, T=32K` or `BH=32, T=128K`, if `BV=32`'s `4×` workspace read amplification saturates L2 / GDDR6 bandwidth, `BV=64` will outperform `BV=32` (`BV=64` wins the sweet spot).

## 4. Exact Verification Commands (Isolated Triton Cache)

```bash
TRITON_CACHE_DIR=/tmp/triton_cache/v1a_bv64 python3 optimization/kda_l4/eval_variant.py \
  --candidate optimization/kda_l4/kda_l4_v1a.py --device cuda --bv 64 --num-warps 8 --num-stages 2 \
  --flush-l2 --out optimization/kda_l4/v1a_bv64_eval.json

TRITON_CACHE_DIR=/tmp/triton_cache/v1a_bv32 python3 optimization/kda_l4/eval_variant.py \
  --candidate optimization/kda_l4/kda_l4_v1a.py --device cuda --bv 32 --num-warps 8 --num-stages 2 \
  --flush-l2 --out optimization/kda_l4/v1a_bv32_eval.json
```
