# KDA Triton K1/K2 异步双槽环实验重设计（NVIDIA L4 `sm_89` / Colab 版）

> **状态**：DESIGN v3（2026-12-25，工作分支 `feat/kda-l4-redesign`，已纳入对抗式评审 4 P0 / 4 P1 / 3 P2 修订）  
> **重设计动机**：修复初版 L4 实验（`kernel/kda_async_k1_k2_exp.py`、`kernel/l4_results.json`、`kernel/l4_result_2s.json`）在公平性、显存构造、硬件计数器实证与单变量优化上的 6 处系统缺陷，并与已完成的 **Ascend 910B4** 实测基线（`kernel/910b4_*.json`、`optimization/kda_910b4/profile.md`）建立严格同口径的 **GPU vs NPU 跨架构 Roofline 对照**。  
> **方法论约束**：Roofline 双腿定量归因 + CoVeR（测-判-改）单变量消融 + 配对交替验证（Frozen Spec vs Dynamic Axes）  
> **标注约定**：🔵 **已核实**（附本地源码/实测 JSON 依据）｜🟡 **本仓库推导**（待重测与 NCU/CUPTI 实证）

---

## 1. 为什么重设计初版 L4 实验（旧版 6 处缺陷复盘）

🔵 复盘 `kernel/kda_async_k1_k2_exp.py`（commit `6b85fc1`）与 L4 实测 JSON，初版已验证 **2-Slot Ring 在 `H=32, 384K` 压降 `99.5%` Workspace 并避免 OOM**，但存在 6 项必须修复的方法论与工程漏洞：

| # | 初版 L4 缺陷（源码定位） | 导致的失真 / 风险 | 重设计修复方案 |
|---|---|---|---|
| **D1** | **E4 三处未冻结混淆因子**（`kda_async_k1_k2_exp.py:980–1039`）：① `fla` 用 `[B,T,H,D]` 而自研核用 `[BH,T,D]`；② `fla.ops.kda.chunk_kda` 接口不支持预分配 `out/workspace`（每次调用内分配）而自研核计时外预分配；③ `reset_peak_memory_stats` 在 `bench_fla`（`L992`，`make_inputs` 后）与 `bench_ours`（`L1015`，`make_inputs` 前）错位 | E4 的加速比与峰值显存对比混杂了布局转换税、分配器不对称与统计起点偏差，且同时变动 4 个算法旋钮无法归因 | 承认 `fla` 无 `out=` 接口的客观约束，改用**三套对称公平口径**（**A1 同分配语义热路径** + **A2 CUPTI 纯 GPU 核时间和** + **B 端到端 `[B,T,H,D]`**，且 `B=1` 零拷贝 stride 寻址），`ours_prealloc` 单列附报；统一在 `make_inputs` 后重置显存统计并报三维度显存；建立**逐因子归因阶梯** |
| **D2** | **`make_inputs` 隐性 7× FP32 峰值**（`L432–441`）：先分配 FP32 `q,k,v,g` 与临时张量再转 BF16（🔵 `l4_result_2s.json` 中 `384K` `async_ring` 峰值飙至 `21.01 GiB`，比稳态 `15.05 GiB` 多吃 `6.0 GiB`） | Colab L4 ECC 后 PyTorch 实际可用仅 **`22.03 GiB`**（`23,659,151,360 B`），`512K` 还没跑核就在 `make_inputs` 内 OOM | 改用原地分块 BF16 构造 `make_inputs_inplace_bf16()` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + 极限点独立子进程隔离，探测 `22.03 GiB` 真实物理上限 |
| **D3** | **缺失 Step 0 实测标定与 72 W 功耗墙监控**：直接用纸面 `300 GB/s` 与 `121 TFLOPS`，未采集 `nvidia-smi` 降频状态 | L4 是 **72 W TDP** 低功耗卡，连续 Tensor Core 压测极易触发 `sw_power_cap` 降频，导致前后模式时钟漂移 | 扩展 `device_backend.py` 与 `probe_910b4_hw.py`：实测 `BW_triad`、BF16 稠密峰值、L2 拐点、CUDA Graph 延迟与 `ncu` 权限；每轮前后解析 `nvidia-smi` `clocks.sm / power.draw / power.limit / clocks_throttle_reasons.active` |
| **D4** | **非配对顺序计时与 E2 基线漂移**（`L648–660`, `L804`）：顺序测完一种模式再测下一种，E2 的 `SyncFull` 仅在循环外测一次；无 L2 清刷、无噪声门限 | 受 72 W 热降频与热缓存影响，小 `BH` 带宽与小幅度 `L2Win% (+1.9%)` 置信度不足 | 强制 `num_trials=5` 同进程交替顺序（E2 每个 $W$ 现场配对 `SyncFull`），`warmup=20, iters=50` + `<1 ms` 放大 + `--flush-l2 (96 MiB)`；`bench_paired` 改用合并全样本 `p10/p90`（`≤ 5%` 门限）+ 轮间 `cv_pct`，避免极值包络误杀 |
| **D5** | **缺失 `int64` 偏移、尾部掩码与严格两层 G1 门禁**（`L74–88, L337`）：`pid_bh * stride_in_bh` 为 `int32`（`BH=32, T>512K` 必溢出），无 `t < T` mask（`T=1000` 不支持），无 `NaN` 投毒与因果性校验 | 无法安全扩展至 `T > 512K` 或生产非整除序列长度 | 强制标量 `int64` 基址 + 块内 `int32` 偏移（零 64 位寄存器膨胀）、`t < T` + `g=0/beta=0` 尾部置零掩码、两层精度门禁（Tier A 纯 FP32 `1e-5` + Tier B BF16 `5e-3`）、`NaN` 投毒与因果性 `0.0` |
| **D6** | **缺少硬件计数器实证与第二条腿优化闭环**：L4 的 `255 regs/thread → 1 CTA/SM → 32.8% BW` 仅靠推导未拉 `ncu` / PTX 编译元数据实证，且未落地 `v_split` 补齐 `H=8` 输给 `fla` 的短板 | 停留在“发现瓶颈”而未形成“证据 → 单变量优化 → 翻盘 `fla`”的完整工程闭环 | E1b 采集防御性 Triton 3.x 元数据（`n_regs / n_spills / shared` + **PTX `.local / ld.local / st.local` 计数**）+ CUPTI / `ncu`；按 L4 Roofline ROI 严格单变量执行 **E5（V1a `BV` → V1b `warps` → V1c `stages` → V2 `CUDA Graph` → V3 `CHUNK=32`）** |

---

## 2. 跨架构 Roofline 对照（NVIDIA L4 `sm_89` vs Ascend 910B4 `Da Vinci v2`）

结合已完成的 910B4 实测（🔵 `kernel/910b4_hw_profile.json`、`optimization/kda_910b4/profile.md`），同一套 KDA 数学公式在两代异构硬件上呈现出**完全镜像的瓶颈结构**：

| 维度 | NVIDIA L4 (`sm_89`, Ada) | Ascend 910B4 (`Da Vinci v2`) 🔵 实测 | 架构含义 |
|---|---|---|---|
| **核心与并行单元** | **58 SM**（每 SM 48 warps，256 KiB RF，100 KiB SMEM） | **20 AIC + 40 AIV**（192 KB UB / AIV，AIC/AIV 物理分离） | L4 的 `BH` 满卡拐点在 `~58`，910B4 在 `~20` |
| **显存与带宽** | 24 GB 标称（🔵 **PyTorch 可用 `22.03 GiB`**，`l4_result_2s.json:7`），标称 `300 GB/s`（*Step 0 实测校准*） | 32 GiB 标称（PyTorch 可用 `29.49 GiB`），实测 `BW_triad = 614.3 GB/s` | 910B4 带宽约 L4 的 `2.05×`，可用显存多 `7.46 GiB` |
| **BF16 稠密峰值 & 拐点** | `121 TFLOPS` → **`403.3 FLOPs/B`**（*非稀疏 242*） | `234.8 TFLOPS` → **`382.2 FLOPs/B`** | 拐点几乎重合（均处高拐点 Memory-Bound 区） |
| **L2 Cache** | **48 MiB** | **96 MiB**（实测拐点） | L4 E2 最优窗口 $W^*$ 对应的 `RingMiB` 约为 910B4 一半 |
| **V0 第一瓶颈（镜像反转！）** | **K2 主导全尺度耗时**（🔵 `l4_result_2s.json`, `T=8192`：K2 占 `K1+K2` 的 **`88.4%` (`BH=8`) / `80.9%` (`BH=16`) / `65.8%` (`BH=58`) / `64.4%` (`BH=116`)**；K1 在 `BH=8..32` 已吃到 `73.4%–77.4%` GDDR6 带宽、`BH=58..116` 达 `70.4%–74.7%`；K2 因 `255 regs/thread` 锁 `1 CTA/SM` 卡在 `32.8%` 带宽 / `6.3%` K2 单核 MFU / `4.0%` E2E MFU） | **K1 占 ~68% 耗时**（2D 网格 `(W,BH)` 引发 `aiv_scalar=90.1%` 与 `216 KiB/block` 隐性 CV-Workspace；改持久化 1D 后 K1 提速 `3.16×`） | **L4 最高 ROI 是 K2 `v_split` 破寄存器墙；910B4 最高 ROI 是 K1 持久化 1D 网格** |
| **功耗/稳定性约束** | **72 W TDP**（持续压测易降频） | 310 W（实测稳频 `38°C`） | L4 必须强制 `nvidia-smi` 降频审计、轮间冷却与严格交替配对 |

### 四条可证伪 L4 核心假设（实验前书面锁定，🟡）

- **H1（K2 寄存器墙与 `v_split` 协同 L2 假设）**：在 L4 上，V0 K2（`BV=128`, `num_warps=8` = 256 threads/CTA）单线程寄存器打满 `255 regs/thread`（`65,280 / 65,536 regs/SM` → 锁死 `1 CTA/SM`、`16.7%` occupancy）；通过 **V1a `v_split`（`BV ∈ {64, 32}`）** 将每 CTA 状态 `S` 减半/减至 1/4，可把每线程寄存器压至 **`≤ 128`（2 CTAs/SM, 33.3%）/ `≤ 80`（3 CTAs/SM, 50.0%）/ `≤ 64`（4 CTAs/SM, 66.7%）**，同时将 `H=8` 网格从 `8` 扩至 `16/32` 填满 SM，在 `H=8` 抹平乃至反超 `fla`，并把 `BH ≥ 58` 满卡 K2 有效带宽从 `32.8%` 推升至 **`≥ 55%–65%`**。
- **H2（`v_split` 读放大与 2-Slot Ring 协同假设）**：`v_split` 使每个 `BV` CTA 重复读取 `13,824 B/chunk-head` 的 Workspace（总读放大 `D/BV` 倍）。在 **`SyncFull`（Workspace 溢出 48 MiB L2）** 下会产生显著 GDDR6 读放大惩罚，而在 **`SyncRing / AsyncRing`（`RingMiB < 48 MiB` L2 驻留）** 下额外读命中 L2、带宽惩罚接近零——**L2 驻留放大 `v_split` 的净收益**。
- **H3（`CUDA Graph` 消除小窗发射税假设）**：初版 L4 E2 在 `W=8`（`256` 窗）时出现 `-86.2%` 回退（跨窗 `S` 重载 `16,352 B/chunk` + `512` 次 CUDA kernel/Event 发射税）；在非默认捕获流 `cap_stream` 上用 **V2 `CUDA Graph`** 捕获整段窗口循环（冻结 `W = W*`），可剥离 Host 派发气泡并量化“纯跨窗 `S` 搬运税 vs Host 发射税”的精确占比。
- **H4（`22.03 GiB` 可用 GDDR6 真实物理上限假设）**：修复 `make_inputs` 的 7× FP32 峰值并启用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + 独立子进程后，扣除 CUDA 上下文（约 `~0.8–1.0 GiB`，净可分配约 `~21.0 GiB`）：
  - **`BH=32`**：`SyncFull` 在 **`T = 320K–384K`** 撞破 OOM 墙（`384K` 理论 `25.15 GiB > 22.03 GiB`），而 `AsyncRing` 稳跑 `448K`（`17.56 GiB`）并冲击 **`512K`**（`20.06 GiB`，仅余 `~1.0–1.9 GiB` 余量）；
  - **`BH=16`**：`SyncFull` 在 `768K` OOM（`25.15 GiB`），而 `AsyncRing` 稳跑 **`896K`（`17.54 GiB`）** 并冲击 **`1M (1,048,576)`（`20.05 GiB`）**，与 910B4 `1M` 实测并排对照。

---

## 3. Roofline 定量账本（与 910B4 100% 同口径）

沿用与 `doc/topics/kda_ascend_910b4_experiment_design.md` 完全一致的每 `(chunk=16, head, D=128)` 精确核算（`1 MiB = 1024² B`，`1 GiB = 1024³ B`，带宽 `GB/s = 10⁹ B/s`，算力 `TFLOPS = 10¹² FLOPs/s`）：

- **Workspace 单槽**：`RECORD_BYTES = 13,824 B` 🔵
- **K1**：`26,144 B`、`245,760` FP32 `ieee` dot FLOPs（含逐元素 `~270.3K`）→ **`AI_K1 = 9.40 FLOPs/B`** $\ll I_{\text{ridge,FP32}} (101)$（🔵 L4 `BH=8..32` 实测 `73.4%–77.4%`、`BH=58..116` 达 `70.4%–74.7%` GDDR6 带宽）
- **K2**：`8,224 B`（L2 命中）/ `22,048 B`（HBM 穿透）、`1,703,936` BF16 MMA FLOPs → **`AI_K2 = 77.28 / 207.19 FLOPs/B`** $\ll I_{\text{ridge,BF16}} (403.3)$
- **跨窗 $S$ 重载**：$\Delta B_S(W, N_{\text{win}}) = \frac{(2 - 1/N_{\text{win}}) \times 65{,}536}{W}\text{ B/chunk-head}$ 🟡
- **`v_split` 读放大**：$\Delta B_{\text{vsplit}}(B_V) = 0$（WS 命中 48 MiB L2）或 $(D/B_V - 1) \times 13{,}824\text{ B}$（WS 穿透 GDDR6）🟡
- **端到端 Wall-Clock 带宽双界与 MFU 双口径**：
  $$\text{BW}_{\text{E2E,lower}} = \frac{N_{\text{ch}}(20{,}544 + \Delta B_S)}{t_{\text{med}}}, \quad \text{BW}_{\text{E2E,upper}} = \frac{N_{\text{ch}}(48{,}192 + \Delta B_S + \Delta B_{\text{vsplit}})}{t_{\text{med}}}$$
  $$\text{MFU}_{\text{BF16,K2}} = \frac{N_{\text{ch}} \cdot 1{,}703{,}936}{t_{\text{med}} \cdot \text{Peak}_{\text{BF16,dense}}}, \quad \text{MFU}_{\text{total,dot}} = \frac{N_{\text{ch}} \cdot 1{,}949{,}696}{t_{\text{med}} \cdot \text{Peak}_{\text{BF16,dense}}}$$

> **口径红线**：所有主表报 **端到端 Wall-Clock MFU**（稠密 `Peak_BF16,dense`，禁止使用 2:4 稀疏 `242 TFLOPS`）；K1/K2 单核指标仅作附列诊断并显式标注“单核”。

---

## 4. 公平性契约：冻结尺子 vs 动态变量

### 4.1 冻结项（Frozen Contract — 全实验禁止修改）

1. **只读规格与快照**：`optimization/kda_l4/bench_spec.py` 与 `optimization/kda_l4/original_kda_l4.py` 一经冻结即锁定 SHA256 写入 `ledger.jsonl`；**先 commit 本 DESIGN 文档再启动 CoVeR**，每次变体上机前必过 CPU 侧 `lv1_check.py`（AST / `int64` 指针 / `mask=` / `check_scope.py`）。
2. **配对交替计时、合并分位数与 72 W 热节流门禁**：
   - `num_trials = 5`，每轮正反交替顺序测量被比较路径（**E2 每个 $W$ 现场与 `SyncFull` 配对**）；
   - `warmup = 20`，`iters = 50`，单次 `< 1.0 ms` 自动内循环放大至 `≥ 1.0 ms`；`--flush-l2` 分配 `2 × C_L2`（约 `96 MiB`）缓冲于每次正式计时前清刷 L2；
   - 更新 `kernel/device_backend.py` 中 `bench_paired`：**合并全部 `num_trials × iters_per_trial` 原始样本计算 `p10/p90`**（替代原极值 `min(p10)/max(p90)` 包络，避免 72 W 轻微频率波动误触发 `NOISY`），同时输出轮间 `cv_pct`；**`(p90 - p10) / median > 5%`** 标 `NOISY` 复核重跑；
   - 更新 `kernel/device_backend.py` 的 `hw_snapshot()` 解析 `nvidia-smi --query-gpu=name,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,clocks_throttle_reasons.active --format=csv,noheader` 为结构化字段（`temps_c`, `powers_w`, `power_limit_w`, `clocks_sm_mhz`, `throttle_reasons`）；当阶段间 `power.draw ≥ 70 W` 时插入 `5–10 s` 冷却，若 SM 频率漂移 `> 8%` 则在 `ledger.jsonl` 显式标红披露。
3. **E4 三套对称公平口径 + 三维度显存**：
   - 因 `fla.ops.kda.chunk_kda` 无 `out=` / `workspace=` 预分配接口，严禁把“预分配自研核”直接和“循环内分配 `fla`”混为一谈，改报三套对称口径：
     - **口径 A1（同分配语义纯核热路径）**：双方在计时外备妥各自原生连续输入布局，且**双方均在计时闭包内分配 `out`/`state`/workspace**（另单列 `ours_prealloc` 诊断列，透明量化分配复用带来的纯收益）；
     - **口径 A2（CUPTI 纯 GPU Kernel 时间和）**：通过 `torch.profiler` 汇总双方真实 CUDA Kernel 执行总时间，彻底剥离 Python 包装与分配器开销；
     - **口径 B（端到端同 `[B, T, H, D]` 接口）**：相同 `[B, T, H, D]` 输入/输出均计入计时闭包（注：`B=1` 时 K1/K2 经 `stride_in_bh = q.stride(2), stride_in_t = q.stride(1)` 支持零拷贝原生 `[1, T, H, D]` 寻址，免除 transpose 税！）。
   - 显存统一在 `make_inputs` **之后**调用 `torch.cuda.reset_peak_memory_stats(device)`，并排报告 **`inc_alloc_mib`**、**`total_alloc_mib`**、**`reserved_mib`** 与 **`torch.cuda.mem_get_info()` 物理占用**。
4. **缓存隔离、依赖钉死与 L4 `ledger.jsonl` 全字段 Schema**：
   - 每个变体隔离 `TRITON_CACHE_DIR=/tmp/triton_cache/<variant>`，断言计时循环内 `0` 次 Triton JIT 编译；
   - `optimization/kda_l4/ledger.jsonl` 每行强制包含：`timestamp`, `git_sha`, `bench_spec_sha256`, `original_sha256`, `candidate_sha256`, `variant`, `cuda_version`, `driver_version`, `torch_version`, `triton_version`, `fla_version`, `ncu_available`, `nvidia_smi_before`, `nvidia_smi_after`, `sm_clock_drift_pct`, `throttle_reasons`, `compiled_n_regs`, `compiled_n_spills`, `compiled_shared_bytes`, `ptx_local_ops`, `exact_cmd`, `env_vars`, `shape`, `flush_l2`, `median_ms`, `mean_ms`, `std_ms`, `min_ms`, `p10_ms`, `p90_ms`, `cv_pct`, `spread_pct`, `mem_alloc_inc_mib`, `mem_reserved_mib`, `mem_phys_used_mib`, `g1_pass`, `g2_pass`, `g3_pass`, `g4_pass`, `verdict`, `failure_reason`（保留全部失败与 OOM 记录）。

### 4.2 动态实验轴（每次严格只变一个变量）

| 阶段 | 唯一变化轴 | 固定项 | 核心目标 |
|---|---|---|---|
| **Step 0** | 硬件微基准探针 | Colab 单卡 L4 | 实测 `BW_copy`、`BW_triad`、`Peak_BF16`、`C_L2` 拐点、Launch/Event/Graph 延迟、`ncu_available` 与 72 W 稳态频率 |
| **E0** | V0 规范化升级（标量 `int64`、`t<T` 掩码、原地 BF16） | `E0_EDGE_CASES` | 过两层精度门禁（Tier A 纯 FP32 `1e-5` / Tier B BF16 `5e-3`）、`NaN` 投毒、因果性 `0.0` 与三模 `0.0` 位级一致 |
| **E1 + E1b** | 执行拓扑（`SF` / `SR` / `AR`）× `BH` | `T∈{8K, 32K}, W=32` | 重测配对 58 SM 重叠拐点；采集 Triton 编译 `n_regs / n_spills / ptx_local_ops` + CUPTI / `ncu` 实证 |
| **E2** | 窗口大小 $W$（逐点配对 `SyncFull`） | `BH∈{16, 32, 58}, T=32K` | 定位 48 MiB L2 驻留拐点 $W^*$ 并分离跨窗 $S$ 重载与发射税 |
| **E3** | 序列长度 $T$（原地 BF16 + 独立子进程） | `BH=32` (`32K→512K`) + `BH=16` (`512K→1M`), `W=W*` | 实测 `22.03 GiB` 可用 GDDR6 真实物理 OOM 墙，对标 910B4 `1M` 实测 |
| **E4** | 外部基线对照 + **逐因子归因阶梯** | 冻结 `[B,T,H,D]`、三口径 A1/A2/B、三显存 | 公平对标 `fla.ops.kda.chunk_kda`（+ 向量化 PyTorch CUDA），逐层拆解融合 / Ring / `BV` / Graph 贡献 |
| **E5 (V1a→V3)** | `V1a BV` → `V1b warps` → `V1c stages` → `V2 CUDA Graph` → `V3 CHUNK=32` | 冻结 `bench_spec.py` 6 组 Headline Shape | 严格单变量攻破 K2 `255 regs/thread` 墙，翻盘 `fla` 在 `H=8` 的落后并拉升满卡带宽利用率 |

---

## 5. 详细实验矩阵设计

### Step 0 · L4 实测硬件 Roofline 与 72 W 降频校准

IMPLEMENT 阶段先扩展 `kernel/device_backend.py`（结构化 `nvidia-smi` 解析含 `power.limit` 与 `clocks_throttle_reasons.active` + `bench_paired` 合并全样本 `p10/p90`）与 `kernel/probe_910b4_hw.py`（CUDA 路径调用 `check_ncu_cli()` 输出 `ncu_available` / `ncu_err`，L2 扫描加入 `tensor_mib=2` 对应 `4 MiB` 工作集，并记录 `fla.__version__`），输出 `kernel/l4_hw_profile.json`：
1. `nvidia-smi` 驱动 / CUDA / SM & Mem 频率 / 温度 / 功耗 / `power.limit` / 降频原因快照；
2. **`BW_copy`**（2×`512 MiB`）与 **`BW_triad`**（3×`512 MiB` → 锁定为 `BW_STREAM`）；
3. **`8192³` BF16 稠密 GEMM** 实测 TFLOPS 与实测 $I_{\text{ridge}}$（附 15 s 冷却复测 `post_gemm_hw` 温度与 SM 频率）；
4. **L2 拐点扫描**（`tensor_mib ∈ {2, 4, 8, 16, 24, 32, 48, 64}` → 工作集 `4 → 128 MiB`，核验 48 MiB 拐点）；
5. **Host 派发速率 / 双流 Event RTT / `CUDAGraph` 回放耗时**；
6. **`ncu` 权限自检**：探测 `ncu --metrics launch__registers_per_thread`，受限（`ERR_NVGPUCTRPERM`）时自动降级 Tier 2（PTX/编译元数据 + CUPTI）不阻塞实验。

### E0 · V0 规范化与两层数值门禁

升级 `optimization/kda_l4/original_kda_l4.py`（与 `kernel/kda_async_k1_k2_exp.py` 数学等价，修复工程缺陷）：
- **标量 `int64` 基址 + 块内 `int32` 偏移**：既免疫 `T > 512K` 溢出，又不增 64 位寄存器压力；
- **`t < T` 边界与 `g=0, beta=0` 尾部置零掩码**：全过 `E0_EDGE_CASES`（元组形态 **`(B, H, T)`**）：`[(1,1,1), (1,1,15), (1,1,17), (1,4,256), (2,4,256), (1,4,1000)]`；
- **两层精度门禁 + 投毒 + 因果性**：
  - **Tier A（FP32 完整性）**：纯 FP32 路径（K1 `glast`、`inv`、`w_down` 在转 BF16 前以 FP32 写出对拍，或纯 FP32 K1+K2 参考模式）相对 `kda_token_ref` / `k1_fp32_ref` 满足 **`allclose(rtol=1e-5, atol=1e-5)`**；
  - **Tier B（BF16 端到端）**：`out_max ≤ 5e-3, out_mean ≤ 5e-4, S_max ≤ 5e-3, isfinite`；每次 `out/state` 预填 `NaN` 投毒；`SyncRing/AsyncRing vs SyncFull == 0.0`；`t0=37` 因果性 `0.0`。

### E1 & E1b · 58 SM 重叠拐点与寄存器/硬件计数器实证

- **E1-A（历史 L4 & 910B4 同尺度对照）**：`T = 8192, W = 32`；
- **E1-B（长程主实验）**：`T = 32768, W = 32`；
- **扫描轴**：`BH ∈ {1, 2, 4, 8, 16, 20, 29, 32, 48, 58, 64, 116}`（覆盖 `BH/SM ∈ [0.02×, 2.00×]`，与 910B4 共享 `BH=8, 16, 20, 32, 64` 跨卡对照点）。
- **E1b 两级硬件实证（独立进程，不污染计时）**：
  - **必采防御性编译检查 + CUPTI（100% 兼容 Colab）**：实现 `inspect_triton_compiled(compiled)`，通过 `getattr` 兼容不同 Triton 3.x 字段名读取 `n_regs`、`n_spills`、`metadata.shared` / `shared`，并**直接解析 `compiled.asm.get("ptx", "")` 统计 `.local` / `ld.local` / `st.local` 指令条数**作为寄存器溢出真值证据；同时用 `torch.profiler` CUPTI Chrome Trace 计算 `BH ∈ {8, 32, 58}` 的真实 `overlap_pct_of_k1`、Distinct CUDA Stream ID（防 Stream Aliasing）与零意外 `aten::` 回退断言（G2）。
  - **增强 `ncu` 采集（若 `ncu_available=true`）**：采 `dram__throughput.avg.pct_of_peak_sustained_elapsed`、`lts__t_sector_hit_rate.pct`、`sm__warps_active.avg.pct_of_peak_sustained_active`、`launch__registers_per_thread`、`smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`。

### E2 · 48 MiB L2 驻留窗口扫描（逐点配对 `SyncFull`）

- **负载点**：`BH ∈ {16, 32, 58}`，`T = 32768`，`W ∈ {4, 8, 16, 32, 64, 128, 256}`（`BH=32` 时 `RingMiB` 从 `3.38 MiB` 跨至 `216.0 MiB`，精确横跨 48 MiB L2）；
- 每个 $W$ 均与 `SyncFull` 现场配对交替，消除 72 W 热漂移，锁定最优窗口 $W^*$。

### E3 · `22.03 GiB` 可用 GDDR6 真实物理极限与 OOM 边界

- 开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，使用 `make_inputs_inplace_bf16()`，且极限点（`T ≥ 448K` / `BH=16` 通道）在**干净独立子进程**执行，避免前期实验残留分配器碎片：
  - **主通道 `BH = 32`**：`T ∈ {32K, 64K, 128K, 256K, 320K, 384K, 448K, 512K}`（`SyncFull` 在 `320K–384K` OOM，`AsyncRing` 稳跑 `448K (17.56 GiB)` 并冲击 `512K (20.06 GiB)`）；
  - **超长 `1M` 对标通道 `BH = 16`**：`T ∈ {512K, 768K, 896K, 1024K}`（增加 `896K (17.54 GiB)` 精确夹逼边界，并探测单卡 `22.03 GiB` 能否跑通 `1M (20.05 GiB)`）。
- 每点输出 `alloc_mib`、`reserved_mib`、`phys_used_mib`、`OK/OOM` 与 `tok/s`。

### E4 · 公平外部对照与逐因子归因阶梯（三套对称口径）

冻结 6 组 L4 Headline Shape（元组形态 **`(BH, T)`**，其中 5/6 与 910B4 G4 矩阵重合便于跨架构直比）：
`G4_L4_HEADLINE_SHAPES = [(8, 8K), (8, 32K), (16, 32K), (32, 32K), (58, 32K), (32, 128K)]`

1. **双基线对照**：`fla.ops.kda.chunk_kda`（主业界基线，先过 `E0` 精度对拍）+ 向量化 PyTorch CUDA Chunked（复用 `optimization/kda_910b4/baseline/pytorch_npu_chunked.py` 设备无关实现，辅助对照）。
2. **三套对称口径 + 三显存**：按 §4.1 报 **口径 A1（同分配语义）**、**口径 A2（CUPTI 纯 GPU 核时间和）**、**口径 B（端到端 `[B,T,H,D]`）**，附报 `ours_prealloc` 诊断列与三维度显存。
3. **逐因子归因表（E5 收尾汇总）**：并排对比 `fla` → `V0 SyncFull` → `V0 AsyncRing` → `V1 (v_split + warps/stages)` → `V2 (CUDA Graph)` → `V3 (CHUNK=32)`。

### E5 · Roofline 第二条腿驱动的严格单变量 CoVeR 优化（V0 → V3）

严格按 `.agents/skills/kernel-opt/SKILL.md` 执行（**每次严格只改 1 个变量**，先写假设再实测）：

| 变体 | 唯一变更变量 | 冻结项 | 针对的 L4 瓶颈与可证伪预期 |
|---|---|---|---|
| **V0** | `original_kda_l4.py`（`CHUNK=16, BV=128, num_warps=8, num_stages=2`） | `bench_spec.py` | 建立修复混淆后的 L4 权威基线与 `n_regs / ptx_local_ops` 档案 |
| **V1a** | **仅切 `v_split`（`BV ∈ {64, 32}`）**：K2 网格改为 `(BH, D // BV)` | `num_warps=8, num_stages=2, W=W*, CHUNK=16` | **破除 `255 regs/thread` 墙 + 补齐 `H=8` SM 占用**：检查 `n_regs` 降至 **`≤ 128`（2 CTAs/SM, 33.3%）/ `≤ 80`（3 CTAs/SM, 50.0%）/ `≤ 64`（4 CTAs/SM, 66.7%）** 及 `ptx_local_ops` 归零；`H=8` 预期提速 `≥ 1.6×–2.2×` 抹平对 `fla` 落后；同步检验 `D/BV` 读放大在 L2 命中 vs `SyncFull` 穿透下差异（若不同 `BH` 最优 `BV` 反向，允许经 `dispatch.md` 分桶） |
| **V1b** | **仅调 `num_warps ∈ {4, 8}`** | 锁定 V1a 最优 `BV`、`num_stages=2, W=W*, CHUNK=16` | 在寄存器压力解除后单变量优化每 CTA Warp 并发与寄存器分摊 |
| **V1c** | **仅调 `num_stages ∈ {2, 3, 4}`** | 锁定 V1b 最优 `(BV, num_warps)`、`W=W*, CHUNK=16` | 单变量优化 `cp.async` 异步搬运流水深度与 SMEM 占用平衡 |
| **V2** | **仅引入 `CUDA Graph` 捕获窗口循环** | 锁定 V1 最优核、**冻结 `W = W*`** | 在**非默认捕获流 `cap_stream`** 上预热并严格完成 `side_stream` fork/join 捕获（避免 `cudaErrorStreamCaptureUnsupported / Unjoined`），分别测试双流 `AsyncRing` 与单流 `SyncRing` 捕获；必过 `NaN` 投毒 + `.clone()` 变输入回放断言（同时要求 `max|out_B - out_A| > 1e-2` 且 `max|out_B - ref_B| ≤ 5e-3`），同报纯回放与含静态拷贝 E2E 时延 |
| **V3** | **仅切 `CHUNK = 32`（块内有界重缩放）** | **保持 `W_tokens = W × CHUNK` 恒定（`W = W*/2`）** | 拉高 K2 算术强度逼近 L4 `403 FLOPs/B` 拐点；预登记 `RECORD_BYTES = 29,184 B` 与 K1 `8× 32×32` 逆矩阵开销，并用 `n_regs / ptx_local_ops` 监控是否重新溢出 |

---

## 6. 形态保真（C7）、两级验证（C5）与 Colab 执行规范

### 6.1 Production Mapping（C7）

| 本实验机制 | 生产源码参照 | 宿主与语言形态 | 降级声明（① 裁了什么 / ② 为何安全 / ③ 失效边界） |
|---|---|---|---|
| K1/K2 2-Slot Async Ring | `FlashInfer` `b12x` 双缓冲规划；`fla/ops/kda` `chunk_kda_fwd` | Python + Triton CUDA JIT（`sm_89`） | ① 裁掉 `cu_seqlens` varlen 打包与反向传播；② 聚焦单序列 prefill Roofline 与 22.03 GiB 显存墙；③ Continuous Batching 变长混批需补 `cu_seqlens` |
| `v_split` 寄存器解耦 | `fla` `chunk_gated_delta_rule_fwd_h` (`BV=64`) | Triton 2D 网格 `(BH, D // BV)` | ① 仅单卡内切分 `D_v`；② 单卡 58 SM / 22.03 GiB 内闭环；③ `BH=32, T > 512K` 需多卡 Context Parallel |
| `CUDA Graph` 窗口捕获 | `vLLM` / `SGLang` CUDAGraph 静态图回放 | `torch.cuda.CUDAGraph` | ① 仅捕获离散固定 shape；② 冻结评测矩阵有限；③ 线上动态长度需分桶 padding 或回退 eager |

### 6.2 两级验证与 Google Colab 一键执行流（C5）

- **LV1（本地 CPU 零卡门禁）**：`optimization/kda_l4/lv1_check.py`（AST / `int64` 指针 / `mask=` / `check_scope.py`）输出 `VERIFY_JSON {"level":"LV1","ast_ok":true,"int64_guard":true,"mask_guard":true,"scope_ok":true,"pass":true}`。
- **LV2（Google Colab L4 实机执行）**：各阶段输出机器可解析 `VERIFY_JSON {"level":"LV2","hw":"NVIDIA_L4","e0_pass":true,"g2_dispatch_ok":true,"pass":true}`，任一失败返回非零退出码：

```bash
# 在 Google Colab (Runtime: L4 GPU) 单 Cell 执行（确保 feat/kda-l4-redesign 已推至远端）
git clone -b feat/kda-l4-redesign https://github.com/ccijunk/nano-ai-infra-stack.git
cd nano-ai-infra-stack

# 安装 flash-linear-attention（--upgrade-strategy only-if-needed 避免覆盖 Colab 预装 PyTorch/Triton）
python3 -c "import torch, triton; print('BEFORE:', torch.__version__, triton.__version__)"
pip -q install --upgrade-strategy only-if-needed flash-linear-attention
python3 -c "import torch, triton, fla; from fla.ops.kda import chunk_kda; print('AFTER:', torch.__version__, triton.__version__, fla.__version__)"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Step 0: L4 实测硬件 Roofline + 72W 稳态与 ncu 权限探针
TRITON_CACHE_DIR=/tmp/triton_cache/probe python3 -u kernel/probe_910b4_hw.py \
  --device cuda --out kernel/l4_hw_profile.json

# E0: 迁移规范化、两层精度、NaN 投毒与边界门禁
TRITON_CACHE_DIR=/tmp/triton_cache/v0 python3 -u optimization/kda_l4/original_kda_l4.py \
  --device cuda --out optimization/kda_l4/e0_report.json

# E1–E4 + E1b(CUPTI/ncu/PTX): 全量配对基线与公平 fla 对照（E3 极限点由脚本拉起干净子进程）
TRITON_CACHE_DIR=/tmp/triton_cache/v0 python3 -u optimization/kda_l4/run_kda_l4_exp.py \
  --device cuda --hw-profile kernel/l4_hw_profile.json --flush-l2 \
  --out kernel/l4_v2_results.json

# E5: 按变体隔离 TRITON_CACHE_DIR 依次评测 V1a/V1b/V1c/V2/V3 并写入 ledger.jsonl
TRITON_CACHE_DIR=/tmp/triton_cache/v1a python3 -u optimization/kda_l4/eval_variant.py \
  --candidate optimization/kda_l4/kda_l4_v1a.py --device cuda \
  --hw-profile kernel/l4_hw_profile.json --flush-l2 \
  --out optimization/kda_l4/v1a_eval.json --ledger optimization/kda_l4/ledger.jsonl
```

---

## 7. 晋级门禁、停止条件与计划交付物

### 7.1 四条硬护栏（G1–G4）
- **G1 数值正确性**：Tier A（纯 FP32 `glast / inv / w_down` `allclose 1e-5`）+ Tier B（BF16 `out/S max ≤ 5e-3, mean ≤ 5e-4`, `isfinite`）+ `NaN` 投毒 + 因果性 `0.0` + `T∈{1,15,17,1000}` + `SyncRing/AsyncRing vs SyncFull == 0.0` + Graph `.clone()` 变输入回放（`out_B != out_A` 且 `≤ 5e-3`）。
- **G2 分派与硬件实证**：CUPTI / `ncu` 确认 Triton CUDA 核执行、零意外 `aten::` 回退、计时循环内零 JIT 编译、双流 CUDA Stream 互异、输出 `compiled_n_regs / n_spills / ptx_local_ops`。
- **G3 反作弊与噪声控制**：`bench_spec.py` 与 `original_kda_l4.py` SHA256 锁定；合并样本 `(p90-p10)/median ≤ 5%`；记录 `nvidia-smi` 72 W 频率/降频状态；全部失败与 OOM 留存 `ledger.jsonl`。
- **G4 性能收益**：在 6 组 `G4_L4_HEADLINE_SHAPES` 上几何平均 **`≥ 1.05×`** 且单 shape 劣化 **`≤ 5%`**（如不同 `BH` 区间存在反向最优 `BV`，须经 `dispatch.md` 冻结分桶阈值）。

### 7.2 停止条件（任一即停）
- 连续 2 个变体无有效提升；达到 V3 预定消融上限（或 `max_variants = 8`）；K2 满卡实测带宽达 **`≥ 70%` 实测 `BW_STREAM`**，或实测进入 Tensor Core 计算受限区（`ncu_available=true` 时 `sm__pipe_tensor_op_hmma_cycles_active ≥ 60%`；Colab `ncu_available=false` 时降级判据为 **K2 单核 BF16 MFU `≥ 60%`**）。

### 7.3 本分支（`feat/kda-l4-redesign`）计划交付物

```text
doc/topics/kda_l4_experiment_redesign.md           # 本文（DESIGN v3，先独立 commit 再进入 IMPLEMENT）
impl-record/variants/008_kda_l4_redesign.md        # 决策与意外记录（先写记录、后 git commit）
kernel/
├── device_backend.py                              # 扩展：nvidia-smi 全字段结构化解析 + bench_paired 合并分位数
├── probe_910b4_hw.py                              # 扩展：check_ncu_cli() + CUDA 2 MiB L2 探针 + fla 版本记录
├── l4_hw_profile.json                             # L4 Step 0 实测硬件 Roofline 标定
└── l4_v2_results.json                             # 修复混淆后的 L4 E1–E4 完整结构化实测结果
optimization/kda_l4/
├── bench_spec.py                                  # 只读冻结测速规格（SHA256 锁定）
├── original_kda_l4.py                             # 只读 V0 规范化基线快照（SHA256 锁定）
├── lv1_check.py                                   # 本地 CPU 静态 AST / int64 / mask / 作用域检查
├── run_kda_l4_exp.py                              # E1–E4（含复用 PyTorch Chunked 基线与 E3 子进程隔离）+ E1b(PTX/CUPTI/ncu)
├── eval_variant.py                                # 同进程 G1–G4 评估器与 JSONL 账本写入器
├── kda_l4_colab_runner.ipynb                      # 一键 Colab L4 复现 Notebook
├── dispatch.md                                    # 按需：若小/大 BH 存在反向最优 BV 时的分桶依据
├── profile.md                                     # Step 0 + V0 基线与 V1–V3 演进档案（只追加）
├── ledger.jsonl                                   # 全量结构化 JSONL 账本（含失败/降频/OOM）
├── kda_l4_v{1a,1b,1c,2,3}.py                      # 单变量优化变体代码
└── kda_l4_v{1a,1b,1c,2,3}_notes.md                # 先假设、后测量、带 PTX/CUPTI/ncu 证据的变体笔记
```
