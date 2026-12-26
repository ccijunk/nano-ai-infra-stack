# 008 · NVIDIA L4 KDA 重设计实验、CoVeR 单变量优化（`2.114×` / 1M Context）与 L4 vs 910B4 跨架构 Roofline 对比

> **日期**：2026-12-25｜**分支**：`feat/kda-l4-redesign`｜**设计文档**：`doc/topics/kda_l4_experiment_redesign.md`（DESIGN v3，独立 commit `060c31e`）  
> **硬件与软件栈**：单卡 NVIDIA L4（`sm_89`，58 SMs，48 MiB L2，`22.03 GiB` 可用 GDDR6，72W TDP）｜Driver `580.82.07`｜CUDA `13.0`｜`torch 2.14.1+cu130`｜`triton 3.8.0`｜`fla 0.6.2`｜`ncu 2025.3.1.0`  
> **数据归档**：完整 10 Cell 数据明细见 `optimization/kda_l4/profile.md`（Colab 10/10 Cell 全部完成、`l4_results_bundle.zip` 116.8 KiB 打包成功，因浏览器下载确认超时容器重置，全部指标从实测完成输出逐字转录，可通过 `optimization/kda_l4/kda_l4_colab_runner.ipynb` 一键复现）。

---

## 1. 关键决策

1. **用实测 72W TDP Roofline 替代纸面规格（Step 0）**：实测 `BW_triad = 232.0 GB/s`（纸面 `300` 的 `77.3%`）、持续 `BF16 Dense = 59.8 TFLOPS`（72W 功耗墙下仅纸面 `121` 的 `49.4%`），真实拐点 $I_{\text{ridge}} = 257.9\text{ FLOPs/B}$、L2 拐点精准落在 `48 MiB`，`CUDA Graph` 发射加速 **`9.3×`**（`9.21 → 0.99 μs/op`）。
2. **彻底修复旧版 L4 实验的三处方法论漏洞**：
   - 冻结 `optimization/kda_l4/bench_spec.py` 与 `original_kda_l4.py`（标量 `int64` + tile `int32`、`t < T` 尾块掩码、零拷贝 `[1,T,H,D]` stride），启用同进程配对交替计时 + `--flush-l2` + `nvidia-smi` 频偏监控（全程 `SM Clock Drift = 0.7%`）；
   - **E4 对称 3-Scope 公平对标 `fla 0.6.2`**：`A1`（循环内对称现分配 + `AR_Pre` 预分配诊断）、`A2`（CUPTI 纯 GPU 核耗时总和）、`B`（同 `[1,T,H,D]` 零拷贝输入输出）+ 统一三维度显存；
   - **E3 子进程显存隔离修复**：每次 spawn 极端点位子进程前强制释放父进程 PyTorch 缓存分配器（修复初测父进程捏着 `15.04 GiB` 导致 `448K / 1M` 误报 OOM 的缺陷），并把慢速纯 PyTorch 基线从 70 次配对循环中剥离，E4 全套耗时从 ~22 min 压降至 ~90 s。
3. **硬件证据驱动的单变量 CoVeR（`V0 → V1a → V1b → V1c → V2`）**：每步仅改变 1 个变量，隔离 `TRITON_CACHE_DIR`，所有 6 个变体均通过 G1（Tier A `1e-5` + Tier B `5e-3` + `NaN` 投毒 + Graph `.clone()` 变输入验真）与 G4，最坏回退 **`0.00%`**。

---

## 2. 实测核心发现与硬件归因

### 2.1 打破 `255 regs/thread` 锁死：真正解锁 `2 CTAs/SM` 并消除 Wave Quantization 的是 `V1a (BV=64) + V1b (num_warps=4)`

- **编译期元数据实证（`triton 3.8.0` on `sm_89`，寄存器按 256 regs/warp 粒度对齐）**：
  - `V0 (BV=128, w=8)`：`255 regs (对齐 256), 104 spills, 64 KiB smem` → `65,536 regs/CTA`，在 `65,536 regs/SM` 上锁死 `1 CTA/SM`。
  - `V1a (BV=64, w=8)`：溢出暴跌 `13×`（`104 → 8`），`smem` 减半至 `32 KiB`，Geomean **`1.166×`**（击败 `BV=32` 的 `1.145×`——后者虽达到 `206 regs / 0 spills`，但 `4×` Workspace 读放大在 `BH=58` 仅 `1.04×`）。但 `BV=64, w=8` 仍是 `256 × 256 = 65,536 regs/CTA`，**依旧锁死 `1 CTA/SM`**！
  - **`V1b (BV=64, num_warps=4)`**：将线程数减半至 `128 thr/CTA`，单 CTA 寄存器骤降至 **`32,768 regs/CTA`**（`smem = 27.6 KiB × 2 = 55.3 KiB ≤ 100 KiB`），瞬间解锁 **`2 CTAs/SM`**。尽管总活跃 Warp 占用率仍同为 `8/48 = 16.7%` 且 spill 略增至 `26`，但 **`2 CTAs/SM`（`116` 驻留槽）彻底消除了大 Shape 的 Wave Quantization**（`BH=32, BV=64` 的 `64` 个 CTA 与 `BH=58` 的 `116` 个 CTA 从 **2 Wave 压成 1 Wave**，而 `BH=8/16` 本来就是 1 Wave 故零增益）并实现跨 CTA 依赖解耦！大 Shape 全面爆发：`BH=32, 32K` **`1.63×`**、`BH=58, 32K` **`1.49×`**、`BH=32, 128K` **`1.65×`**（`MFU` 从 `7.9%` 跃升至 **`11.0%`**），Geomean 推升至 **`1.355×`**。
  - `V1c (num_stages=3/4)`：反而因 `smem` 涨至 `38.9/50.2 KiB` 与 spill 增加回落至 `1.351× / 1.337×`，保留 `s=2`。

### 2.2 `V2 双流 CUDA Graph` 一举斩断 Colab CPU 发射气泡：`BH=8` 达 `2.82×`（vs V0），全局 `2.114×`

- E4 中 **`V1a (BV=64, w=8)`** 的 CUPTI (`A2`，未扣双流重叠的核耗时总和上限) 揭示了关键瓶颈：`BH=8, T=32K` 下 `V1a` 的 **`A2` 仅 `10.60 ms`**（已与 `fla` `10.59 ms` 打平），但 Eager 墙钟 `A1` 高达 `19.21 ms`——多出的至少 **`8.6 ms`** 全是 128 个 Window（256 次核发射 + 257 次 Event）在虚机 CPU 上的 Host 调度税（与 Step 0 实测 `dual-event RTT = 68.15 μs` 精确吻合）。
- **`V2 (cuda_graph_async_ring, BV=64, w=4, s=2)`** 在非默认 `cap_stream` 上原生捕获双流 `fork/join` 异步环（通过 `NaN` 投毒 + `.clone()` 变输入校验，`err_a=1.497e-3`, `err_b=1.560e-3`, `changed=True`），一刀切掉全部 Host 发射气泡：
  - Geomean 相对 V0 跃升至 **`2.114×`**（`0.00%` 劣化），`BH=8, 32K` 相对 `V0 (BV=128, w=8)` 的 `18.19 ms` 飙至 **`2.82×`**（`6.45 ms`），`BH=32, 128K` 飙至 **`1.86×`**（`113.67 → 61.06 ms`, `MFU = 12.40%`）。
  - 即使**计入端到端 D2D 输入拷贝（`copy_e2e`）**，仍相对 V0 保持 **`1.05×–2.08×`** 全线正收益。

### 2.3 对标 `fla 0.6.2`（明确口径边界）与单卡 1M 上下文

- **反驳“预分配/布局不公”**：`AR_A1`（循环内现分配）与 `AR_Pre` 差距 `< 0.5%`；零拷贝 `[1,T,H,D]`（`AR_B`）在大 Shape 下仅多 `~3%`；对称 Eager `V1a (BV=64, w=8)` vs `fla 0.6.2`（`scale=1.0, use_qk_l2norm_in_kernel=False`）为 `0.57×–1.95×`（`BH=58, 32K` 达 **`1.95×` (`A1`) / `1.89×` (`B`)**）。
- **静态图 `V2 Graph` vs Eager `fla 0.6.2 (A1)`**：6 个 Shape 全胜 **`1.47× – 2.81×`**（`replay_only`）与 **`1.10× – 1.84×`**（`copy_e2e`；注：此项为静态图 vs Eager 现分配 `fla` 口径），同时 `T ≥ 32K` 增量峰值显存压降 **`9.4× – 9.9×`**（`8×8K` 为 `6.5×`；`128K` 下 `1039.5 MiB` vs `10242.0 MiB`）。
- **单卡 `22.03 GiB` 显存极限（E3）**：`BH=32` 从 `320K` 推至 **`512K`**（`20.05 GiB`, `1.168M tok/s`, WS `-99.90%`）；`BH=16` 从 `512K` 推至 **`1M (1,048,576)`**（`20.04 GiB`, **`1.661M tok/s`**, WS `-99.95%`）。

---

## 3. 跨架构 Roofline 镜像对比：NVIDIA L4 (`sm_89`) vs Ascend 910B4 (`007`)

| 维度 | NVIDIA L4 (`sm_89`, 本记录 `008`) | Ascend 910B4 (`007`, PR #44) | 跨架构第一性原理洞见 |
| --- | --- | --- | --- |
| **实测带宽 / 稠密算力 / 拐点** | `232.0 GB/s` / `59.8 TFLOPS` / `257.9 FLOPs/B` | `614.3 GB/s` / `234.8 TFLOPS` / `382.2 FLOPs/B` | 两者均处于 Memory-Bound 主区，但 L4 受 72W TDP 压顶、`I_ridge` 更低 |
| **L2 实测拐点 & 窗口 `W`** | `48 MiB` → E2 实测最优 **`W*=16`** (`BH=32`, `13.5 MiB = 0.28× L2`, `+10.77%`) | `96 MiB` → 冻结参数 `W=32` (`BH=32` 对应 `27.0 MiB = 0.28× L2`；V0 E2 因发射税偏向 `W=512`) | 排除 Host 发射税后，Ring 工作集落于 **`~0.25–0.30× L2`** 时命中率与窗口数平衡最佳 |
| **双流重叠率（硬件剖析）** | `BH=32`: **`68.9%`** (CUPTI)；`BH=58`: `8.2%` | **`BH=20 (V3)`**: **`67.1%`** (`msprof`) | 核满载前两条硬件均稳定隐藏 **`~67%–69%`** 的 K1 耗时 |
| **主导瓶颈（严格镜像！）** | **K2 寄存器/波次墙**（`255 regs, 104 spills, 1 CTA/SM`）+ Host 发射气泡 | **K1 标量/网格税**（`aiv_scalar=90.1%`, 2D 网格 `block_batching`） | **同一份 Triton 算法在 SIMT 与 DaVinci 上呈现 100% 镜像瓶颈**：L4 治 K2 波次与发射，910B4 治 K1 网格与标量 |
| **最高 ROI 算子优化** | `V1a BV=64` + `V1b w=4`（解锁 `2 CTAs/SM` 消 Wave Quantization, `1.355×`） | `V2 Persistent K1 (1D)` + `V3 标量 int64 基址 + 块内 int32`（`1.728×`） | 必须由硬件计数器（regs/spills vs `msprof`）定位，不可跨卡盲搬 |
| **双流静态图增益** | `V2 CUDA Graph`：**`1.355× → 2.114×`**（`BH=8, 32K` `2.82×`） | `V4 ACLGraph`：**`1.728× → 1.744×`**（`BH=8, 8K` `2.55×`） | 两者均原生支持双流 `fork/join` 静态图捕获，彻底消除小 Shape 发射墙 |
| **单卡 1M 上下文（`BH=16`）** | **`20.04 GiB`** (`22.03 GiB` 可用) / **`1.661M tok/s`** | **`29.00 GiB`** (`29.49 GiB` 可用) / **`581K tok/s`（V0）** | 2-Slot Ring 在双平台均将 Workspace 压降 **`99.95%`**；910B4 1M 测自未优化 K1 的 V0 |

---

## 4. 验证结论

- **LV1**：`optimization/kda_l4/lv1_check.py` 8/8 Python 文件全绿（`ast_ok=true`, `int64_guard=true`, `mask_guard=true`, `scope_ok=true`），Notebook 10 个代码格全部 AST 通过，全分支零敏感信息泄露。
- **LV2（NVIDIA L4 实卡）**：Step 0、E0、E1、E1b（CUPTI G2 零回退）、E2、E3（`BH=32 512K` / `BH=16 1M`）、E4（对称 3-Scope vs `fla 0.6.2`，`V2 Graph` vs Eager `fla` 6/6 全胜）与 E5 CoVeR（`V0 → V2` **`2.114×`**, `0.00%` 最坏回退）全部验证闭环。
