# NVIDIA L4 (`sm_89`) KDA Hardware Profile & Full Experimental Ledger (`aad777b`)

> **Hardware**: Single NVIDIA L4 (`sm_89`, 58 SMs, 48 MiB L2, `23,034 MiB` total / `22.03 GiB` usable GDDR6, 72W TDP)  
> **Software Stack**: Driver `580.82.07` | CUDA `13.0` | `torch 2.14.1+cu130` | `triton 3.8.0` | `fla 0.6.2` | `ncu 2025.3.1.0`  
> **Repro Command**: 1-click Google Colab (`L4 GPU`) via `optimization/kda_l4/kda_l4_colab_runner.ipynb` at `HEAD: aad777b` (`QUICK=False`, `--flush-l2`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)  
> **Data Provenance Note**: All 10 cells completed end-to-end (`Packed l4_results_bundle.zip (116.8 KiB)`, 36 `ledger.jsonl` rows); the browser download prompt timed out before ephemeral container reset, so all tables below are recorded verbatim from the completed live cell outputs.

---

## 1. Step 0 — Empirical Hardware Roofline

| Metric | Nominal Datasheet | Empirical Measurement | Notes |
| --- | --- | --- | --- |
| GDDR6 `BW_copy` | `300.0 GB/s` | **`227.9 GB/s`** | `76.0%` of datasheet |
| GDDR6 `BW_triad` (`bw_stream`) | `300.0 GB/s` | **`232.0 GB/s`** | `77.3%` of datasheet |
| BF16 Dense Tensor Core | `121.0 TFLOPS` | **`59.8 TFLOPS`** | Sustained 72W TDP cap (`49.4%` of peak) |
| Roofline Ridge Point $I_{\text{ridge}}$ | `403.3 FLOPs/B` | **`257.9 FLOPs/B`** | Shifts compute boundary closer to K2 |
| L2 Cache Knee | `48 MiB` | **`48 MiB`** | Tail BW `230.8 GB/s` |
| Kernel Launch (Eager vs CUDA Graph) | — | **`9.21 μs/op` vs `0.99 μs/op`** | **`9.3×`** lower launch latency; dual-event RTT `68.15 μs` |

---

## 2. E0 — Two-Tier Numerical Gate & Register/Spill Audit

- **Tier A (`FP32 1e-5`)**: `glast=4.470e-08`, `inv=5.960e-08`, `wdown=2.980e-08` -> **PASS**
- **Tier B (`BF16 5e-3`) + Edge Cases (`T ∈ {1, 15, 17, 256 (B=1,2), 1000}`)**: All 6/6 **PASS** (`SyncRing=0.0`, `AsyncRing=0.0`, `ZeroCopy=0.0` bitwise parity vs `SyncFull`)
- **Causality (`t0=37`)**: `diff=0.0e+00` -> **PASS**

| Kernel / Config (`triton 3.8.0`, `sm_89`) | `n_regs` | `n_spills` | `shared_bytes` | Regs / CTA | Max CTAs/SM (`65,536` regs/SM) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `K1` (`num_warps=4`) | `255` | `10` | `24,576 B` | `32,640` | `2` |
| `K2 V0` (`BV=128, w=8, s=2`) | `255` | **`104`** | `65,536 B` | `65,280` | **`1`** (`16.7%` occ) |
| `K2 V1a` (`BV=64, w=8, s=2`) | `255` | `8` | `32,768 B` | `65,280` | **`1`** (`16.7%` occ) |
| `K2 V1a` (`BV=32, w=8, s=2`) | `206` | **`0`** | `17,920 B` | `52,736` | **`1`** (`16.7%` occ) |
| `K2 V1b` (`BV=64, w=4, s=2`) | `255` | `26` | `27,648 B` | **`32,640`** | **`2`** (`16.7%` warps, **2× CTA concurrency**) |
| `K2 V1c` (`BV=64, w=4, s=3`) | `255` | `26` | `38,912 B` | `32,640` | `2` |
| `K2 V1c` (`BV=64, w=4, s=4`) | `255` | `34` | `50,176 B` | `32,640` | `2` (`smem=100 KiB` tight) |

---

## 3. E1b — CUPTI Concurrency Proof & E2 — 48 MiB L2 Working-Set Knee

### E1b (`T=32768, W=32, BV=128`)

| `BH` (`BH / 58 SMs`) | K1 CUPTI (`μs`) | K2 CUPTI (`μs`) | Hardware Overlap (`μs`) | Overlap (`% of K1`) | CUDA Streams | G2 Zero-Fallback |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `8` (`0.14×`) | `2,197.6` | `16,461.4` | `1,292.3` | **`58.8%`** | `13` / `7` | `PASS` |
| `32` (`0.55×`) | `13,276.3` | `24,368.8` | `9,152.5` | **`68.9%`** | `13` / `7` | `PASS` |
| `58` (`1.00×`) | `17,109.6` | `29,181.8` | `1,406.0` | **`8.2%`** | `13` / `7` | `PASS` |

### E2 (`T=32768`, selected frozen `W* = 16` at `BH=32`)

- `BH=16`: `W=16` (`6.75 MiB`, `0.14× L2`) `+7.02%`; **`W=32` (`13.50 MiB`, `0.28× L2`) `+9.70%`** (`L2 +5.48%`, `Async +4.47%`); `W=64` (`27.00 MiB`) `+3.46%`.
- `BH=32`: `W=4` `-102.40%` (dispatch overhead); `W=8` `-1.60%`; **`W*=16` (`13.50 MiB`, `0.28× L2`) `+10.77%`** (`SyncFull 31.229 -> SyncRing 29.924 -> AsyncRing 27.865 ms`, `L2 +4.18%`, `Async +6.88%`); `W=32` (`27.00 MiB`) `+6.23%`; `W=64` (`54.00 MiB`) `+5.34%`.
- `BH=58`: `W=8` (`12.23 MiB`, `0.25× L2`) `+2.74%`; `W=16` (`24.47 MiB`) `+0.61%`.

---

## 4. E3 — `22.03 GiB` Single-Card Long-Context Scaling (`W=16`, Subprocess-Isolated)

### Lane A: `BH = 32` (`32K → 512K`)

| `T` | `SyncFull` WS | `SyncFull` Alloc / Resv | `AsyncRing` WS | `AsyncRing` Alloc / Resv | `AsyncRing` tok/s | Status (`SF / AR`) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `32,768` | `0.84 GiB` | `2.10 / 2.11 GiB` | `13.50 MiB` | `1.38 / 1.39 GiB` | `1,224,740` | `OK / OK` |
| `65,536` | `1.69 GiB` | `4.19 / 4.20 GiB` | `13.50 MiB` | `2.52 / 2.52 GiB` | `1,159,567` | `OK / OK` |
| `131,072` | `3.38 GiB` | `8.38 / 8.40 GiB` | `13.50 MiB` | `5.02 / 5.04 GiB` | `1,161,862` | `OK / OK` |
| `262,144` | `6.75 GiB` | `16.77 / 16.78 GiB` | `13.50 MiB` | `10.03 / 10.04 GiB` | `1,142,821` | `OK / OK` |
| `327,680` (`320K`) | `8.44 GiB` | `20.96 / 20.98 GiB` | `13.50 MiB` | `12.53 / 12.54 GiB` | `1,123,166` | `OK / OK` |
| `393,216` (`384K`) | `10.12 GiB` | `OOM` | `13.50 MiB` | `15.04 / 15.04 GiB` | `1,142,252` | **`OOM / OK`** |
| `458,752` (`448K`) | `11.81 GiB` | `OOM` | `13.50 MiB` | `17.54 / 17.56 GiB` | `1,168,432` | **`OOM / OK`** |
| **`524,288` (`512K`)** | `13.50 GiB` | `OOM` | **`13.50 MiB`** (`-99.90%`) | **`20.05 / 20.06 GiB`** | **`1,167,894`** | **`OOM / OK`** |

### Lane B: `BH = 16` (`512K → 1M`)

| `T` | `SyncFull` WS | `SyncFull` Alloc / Resv | `AsyncRing` WS | `AsyncRing` Alloc / Resv | `AsyncRing` tok/s | Status (`SF / AR`) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `524,288` (`512K`) | `6.75 GiB` | `16.77 / 16.78 GiB` | `6.75 MiB` | `10.02 / 10.04 GiB` | `1,695,533` | `OK / OK` |
| `786,432` (`768K`) | `10.12 GiB` | `OOM` | `6.75 MiB` | `15.03 / 15.04 GiB` | `1,668,343` | **`OOM / OK`** |
| `917,504` (`896K`) | `11.81 GiB` | `OOM` | `6.75 MiB` | `17.53 / 17.54 GiB` | `1,653,924` | **`OOM / OK`** |
| **`1,048,576` (`1M`)** | `13.50 GiB` | `OOM` | **`6.75 MiB`** (`-99.95%`) | **`20.04 / 20.04 GiB`** | **`1,661,213`** | **`OOM / OK`** |

---

## 5. E4 — Symmetric 3-Scope Fair Comparison vs `fla 0.6.2` (`W=16`)

`[fla 0.6.2] Parity PASS (out_max = 1.497e-03)`

| `BH × T` | `fla` (`A1`) | `V0 (BV=128)` `A1` / `B` | `V1a (BV=64,w=8)` `A1` / `A2` / `B` | `V2 Graph (BV=64,w=4)` `replay` / `copy_e2e` | `V2` vs `fla` (`replay` / `copy`) | Inc. Mem (`fla` vs `AR`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8 × 8K` | `2.424 ms` | `4.594` / `4.490 ms` (`0.53×`) | `4.200` / `2.645` / `4.306 ms` (`0.58×`) | **`1.647`** / `2.21 ms` | **`1.47×`** / `1.10×` | `128.5` vs `19.9 MiB` |
| `8 × 32K` | `11.008 ms` | `19.616` / `19.971 ms` (`0.56×`) | `19.206` / `10.600` / `19.603 ms` (`0.57×`) | **`6.453`** / `8.81 ms` | **`1.71×`** / `1.25×` | `640.5` vs `67.9 MiB` |
| `16 × 32K` | `21.637 ms` | `19.754` / `20.186 ms` (`1.10×`) | `19.130` / `12.633` / `19.633 ms` (`1.13×`) | **`9.119`** / `13.30 ms` | **`2.37×`** / `1.63×` | `1281.0` vs `135.8 MiB` |
| `32 × 32K` | `43.030 ms` | `27.656` / `28.676 ms` (`1.56×`) | `23.614` / `29.433` / `24.524 ms` (`1.82×`) | **`15.382`** / `23.42 ms` | **`2.80×`** / `1.84×` | `2562.0` vs `271.5 MiB` |
| `58 × 32K` | `79.513 ms` | `46.849` / `48.185 ms` (`1.69×`) | `40.731` / `39.813` / `41.997 ms` (`1.95×`) | **`30.395`** / `44.84 ms` | **`2.62×`** / `1.77×` | `4643.6` vs `492.1 MiB` |
| `32 × 128K` | `171.407 ms` | `112.116` / `115.760 ms` (`1.53×`) | `96.245` / `117.015` / `99.297 ms` (`1.78×`) | **`61.064`** / `94.19 ms` | **`2.81×`** / `1.82×` | `10242.0` vs `1039.5 MiB` |

---

## 6. E5 — Single-Variable CoVeR Summary (`36` Ledger Rows, `0.7%` SM Clock Drift)

| Variant | Change | `(8,8K)` | `(8,32K)` | `(16,32K)` | `(32,32K)` | `(58,32K)` | `(32,128K)` | Geomean | Worst Reg | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v1a_bv32` | `BV=32, w=8, s=2` | `1.19×` | `1.15×` | `1.25×` | `1.13×` | `1.04×` | `1.13×` | `1.145×` | `0.00%` | `KEEP` |
| `v1a_bv64` | `BV=64, w=8, s=2` | `1.15×` | `1.11×` | `1.21×` | `1.18×` | `1.16×` | `1.18×` | `1.166×` | `0.00%` | `KEEP` |
| `v1b_bv64_w4` | `num_warps=4` | `1.15×` | `1.11×` | `1.22×` | `1.63×` | `1.49×` | `1.65×` | `1.355×` | `0.00%` | `KEEP` |
| `v1c_bv64_w4_s3` | `num_stages=3` | `1.17×` | `1.12×` | `1.21×` | `1.62×` | `1.48×` | `1.62×` | `1.351×` | `0.00%` | `KEEP` |
| `v1c_bv64_w4_s4` | `num_stages=4` | `1.19×` | `1.15×` | `1.23×` | `1.51×` | `1.44×` | `1.56×` | `1.337×` | `0.00%` | `KEEP` |
| **`v2_graph_bv64_w4_s2`** | **Dual-stream CUDA Graph** | **`2.79×`** | **`2.82×`** | **`2.15×`** | **`1.83×`** | **`1.55×`** | **`1.86×`** | **`2.114×`** | **`0.00%`** | **`KEEP (Best)`** |
