# KDA Triton K1/K2 异步双槽环实验设计（Ascend 910B4）

> **状态**：DESIGN v2（2026-12-24，工作分支 `feat/kda-910b4-exp`，已纳入对抗式评审 6 P0 / 5 P1 / 3 P2 修订）  
> **前置基线**：`kernel/kda_async_k1_k2_exp.py`（NVIDIA L4 `sm_89` 实测基线：`kernel/l4_results.json`、`kernel/l4_result_2s.json`）  
> **方法论约束**：Roofline 定量归因 + CoVeR（测-判-改）单变量消融 + 配对交替验证（Frozen Spec vs Dynamic Axes）  
> **目标硬件**：单卡昇腾 **Ascend 910B4**（ARM64 / Da Vinci v2 架构，20 AI Core / 32 GiB HBM2e）  
> **标注约定**：🔵 **已核实**（附仓库内源码/实测 JSON 依据）｜🟡 **本仓库推导**（由公式/架构模型推得，待 Step 0 / E0–E5 实测验证）

---

## 1. 实验动机与跨架构核心假设（Why 910B4）

🔵 在 NVIDIA L4（`sm_89`，58 SM，48 MiB L2，300 GB/s GDDR6，121 TFLOPS BF16 稠密，Roofline 拐点 `403.3 FLOPs/B`）上的受控实测（`kernel/l4_results.json`、`kernel/l4_result_2s.json`）表明：

- **第一条腿（压 HBM 字节）有效**：K1+K2 融合与状态 $S$ 片上常驻消除多核 HBM 往返，在 `H=32, T=128K` 下相对 6-kernel `fla` 提速 `1.58×`、峰值显存减半；2-Slot Ring 将 Workspace 压降 `99.5%`（`384K` 显存由 OOM 变为可运行）。
- **第二条腿（打满并行度与带宽）成为核心边界**：K2 因 `S[128,128]` FP32 常驻导致 `255 regs/thread` 锁死 `1 CTA/SM`（仅 `16.7%` Warp Occupancy），在 `H=8` 下仅占用 `14%` SM（K2 带宽 `8.1%`）；即便 `BH = 116` 满卡（`T=8192`），**K2 单核**仍卡在 `32.8%` 带宽 / `6.3%` BF16 MFU（`k2_ms = 13.320 ms`），对应 **端到端 E2E Wall-Clock MFU = `4.0%`**（`SyncFull = 20.85 ms`）。

将同一套 KDA K1/K2 异步双槽环实验迁移到 **Ascend 910B4**，核心价值是检验 **SIMT GPU（共享寄存器/SMEM）→ 达芬奇 NPU（AIC/AIV 物理分离 + 192 KB UB 显式片上存储）** 下的四个本质架构差异：

| 架构维度 | NVIDIA L4 (`sm_89`) 🔵 | Ascend 910B4 (`Da Vinci v2`) 🟡 | 对 KDA K1/K2 实验的直接影响 |
|---|---|---|---|
| **计算核心拓扑** | 58 SM（SIMT 统一调度） | **20 AIC (Cube) + 40 AIV (Vector)**（1:2 物理分离） | ① `BH` 满核拐点从 `~58` 骤降至 **`~20`**；② K1（Vector 重）与 K2（Cube 重）均属 Mix-Kernel，核间经共享 L2/GM 同步（CV Sync） |
| **片上缓冲约束** | 64 KB SMEM + 255 regs/thread（溢出走 Local Memory） | **192 KB UB / AIV**（硬上限，超限直接编译报 `ub overflow`）；512 KB L1 / AIC；L0A/B 64 KB，L0C 128 KB | K2 若整块持有 `S_fp32 (64 KB) + S_bf16 (32 KB) + tiles + multibuffer` 极易触发 **UB 溢出**，`v_split` 成为**硬生存门槛 + 并行度解锁器** |
| **存储与带宽** | 24 GiB GDDR6，`300 GB/s` | **32 GiB HBM2e**，标称 `~800 GB/s`（*须 Step 0 AIV Triad 实测校准*） | 32 GiB 容量推高 `E3` 长上下文 OOM 边界；更高 HBM 带宽放大 Host 派发与 Event 同步占比 |
| **L2 Cache** | 48 MiB 共享 L2 | 片上共享 L2（*有效容量须 Step 0 拐点扫描校准*） | `E2` 窗口大小 $W$ 的 L2 驻留拐点相对 L4 发生迁移 |
| **BF16 稠密峰值 & 拐点** | `121 TFLOPS` → **`403.3 FLOPs/B`** | **`~280 TFLOPS`** → **`~350.0 FLOPs/B`**（按 800 GB/s 计，*以 Step 0 实测为准*） | 仍在高拐点区：K1 (`AI ≈ 9.4`) 与 K2 (`AI = 77.3 / 207.2`) 均处 **Memory-Bound**，Roofline 双腿框架完全适用 |
| **Host 派发与多流机制** | CUDA Stream / Event / CUDA Graph | `torch.npu.Stream` / `Event` / **ACLGraph (`NPUGraph`)** | Ascend Host→TS 派发延迟敏感，小窗口 $W$ 下 `for w in range(num_windows)` 的 Python 派发空泡预计显著高于 L4 |

### 四条可证伪核心假设（实验前书面锁定，🟡）

- **H1（UB 与 `v_split` 双刃剑假设）**：在 910B4 上，`BV=128` 整块常驻 $S$ 的 K2 在开启默认 `multibuffer` 时将触发 `ub overflow` 或退化为单缓冲高 `MTE2` 等待；引入 **`v_split`（`BV ∈ {64, 32}`）** 一方面降低 UB 状态占用并将 `H=8` 网格从 `8` 扩至 `16/32` 填满 20 AIC，另一方面引入 **`D/BV` 倍 Workspace 重复读放大**（仅在 Workspace 命中 L2 时无 HBM 带宽惩罚），需经 V1a/V1b 拆解实证净收益。
- **H2（满核拐点左移与双流重叠假设）**：由于 910B4 仅 20 AIC，E1 的 `AsyncRing` 跨流并发收益窗口将从 L4 的 `BH < 48` 左移至 **`BH < 16–20`**；且须用 `msprof` `op_summary_*.csv` 验证 CANN Task Scheduler 对两个 Mix-Kernel（K1/K2）是否真实分配不同 `Stream Id` 并实现 AIC/AIV 级并发，还是退化为核组串行。
- **H3（小窗口派发空泡与 ACLGraph 假设）**：在 `W ≤ 16` 时，窗口循环中 `2 × num_windows` 次 Host 算子派发与 `Event` 同步叠加跨窗 $S$ 写回/重载，会导致 `SyncRing/AsyncRing` 相对 `SyncFull` 显著回退；在冻结 `W = W*` 下使用 **ACLGraph（`torch.npu.NPUGraph`）** 捕获窗口循环可剥离 Host 派发空泡（单流/双流分别验证）。
- **H4（长上下文 32 GiB HBM2e 物理边界假设）**：消除基线 `make_inputs()` 的 FP32 峰值后，在 `BH=32` 下 5 个稳态 BF16 张量（`q, k, v, g, out`）本身占用 `40,960 × T` B：`SyncFull`（`O(T)` Workspace）将在 **`T = 448K–512K`** 处撞破 32 GiB OOM 墙（`512K` 理论 `33.53 GiB`），而 `AsyncRing`（`O(2W)` Workspace 压降 `> 99%`）可将单卡可运行上限推进至 **`T = 640K–704K`**（稳态 `25.1–27.6 GiB`）；并在独立 **`BH=16`** 通道上验证 `T = 1M`（`SyncFull 33.53 GiB` OOM vs `AsyncRing 20.05 GiB` 可运行）。

---

## 2. Roofline 定量账本（每 Chunk×Head 固定核算）

保持与 `kernel/kda_async_k1_k2_exp.py`（🔵）完全一致的数学定义（`CHUNK = 16`, `D = 128`，三步 DPLR 顺序不可换：对角衰减 → 衰减后状态 Rank-1 纠偏 → KV 写入）。单位约定：`1 KiB = 1024 B`，`1 MiB = 1024² B`，`1 GiB = 1024³ B`；带宽 `GB/s = 10⁹ B/s`、算力 `TFLOPS = 10¹² FLOPs/s`（与硬件指标统一）。

### 2.1 符号表与每 `(chunk, head)` 精确字节/算力（🔵 源码核验 + 🟡 推导）

| 符号 | 含义 | 数值与单位（`CHUNK=16, D=128`） |
|---|---|---|
| $B_{\text{WS}}$ (`RECORD_BYTES`) | 单槽 Workspace 字节数（`q_d, w_down, k_decay` 各 `16×128` BF16；`inv, mqk` 各 `16×16` BF16；`decay_last` `128` FP32） | `4096×3 + 512×3 = 13,824 B` 🔵 |
| $B_{\text{K1}}$ | K1 访存：读 `q,k,g` (`12,288 B`) + `beta` (`32 B`) + 写 WS (`13,824 B`) | **`26,144 B`** 🔵 |
| $F_{\text{K1,dot}}$ | K1 FP32 `ieee` 点积：`kkt` (`65,536`) + `qkt` (`65,536`) + 6 次 `16×16` 下三角逆 (`49,152`) + `w_down` (`65,536`) | **`245,760` FLOPs**（含 `cumsum/exp` 约 `270.3K`）🔵 |
| $B_{\text{K2,hit}}$ / $B_{\text{K2,miss}}$ | K2 访存：读 `v` (`4,096 B`) + `beta` (`32 B`) + 写 `out` (`4,096 B`) = **`8,224 B`**（WS 命中 L2）；WS 穿透 HBM 再加 `13,824 B` = **`22,048 B`** | `8,224 B` / `22,048 B` 🔵 |
| $F_{\text{K2,bf16}}$ | K2 5 次 BF16 `tl.dot`（`u`, `w_down@S`, `q_d@S`, `mqk@v_new`, `k_decay^T@v_new`） | **`1,703,936` FLOPs** 🔵 |
| $\Delta B_S(W, N_{\text{win}})$ | 跨窗口边界 $S[128,128]$ FP32（`65,536 B`）写回+重载均摊到每 chunk（首窗 `init_zero=True` 无初始读） | $\frac{(2 - 1/N_{\text{win}}) \times 65{,}536}{W}\text{ B}$ 🟡 |
| $\Delta B_{\text{vsplit}}(B_V)$ | V1 `v_split` 引入的额外 WS 重复读（共 $D/B_V$ 个 CTA 各自读 `q_d, w_down, k_decay, inv, mqk, decay_last`） | L2 命中 `0 B`；L2 穿透 $(D/B_V - 1) \times 13{,}824\text{ B}$ 🟡 |

- **单核算术强度（🟡）**：
  - $\text{AI}_{\text{K1}} = 245{,}760 / 26{,}144 = \mathbf{9.40\text{ FLOPs/B}}$（含逐元素 `10.34 FLOPs/B`）$\ll I_{\text{ridge}}$；
  - $\text{AI}_{\text{K2,miss}} = 1{,}703{,}936 / 22{,}048 = \mathbf{77.28\text{ FLOPs/B}}$；$\text{AI}_{\text{K2,hit}} = 1{,}703{,}936 / 8{,}224 = \mathbf{207.19\text{ FLOPs/B}}$。

### 2.2 明确区分「单核口径」与「端到端 Wall-Clock 口径」（🟡）

设总块头数 $N_{\text{ch}} = B \cdot H \cdot \lceil T / \text{CHUNK} \rceil$，实测中位耗时为 $t_{\text{med}}$（秒），Step 0 实测 AIV Triad 带宽屋顶为 $\text{BW}_{\text{STREAM}}$（GB/s）、BF16 稠密算力屋顶为 $\text{Peak}_{\text{BF16,dense}}$（TFLOPS）：

1. **端到端 HBM 有效带宽双界（避免 L2 命中率未知导致歧义）**：
   $$\text{BW}_{\text{E2E,lower}} = \frac{N_{\text{ch}} \cdot \bigl(20{,}544 + \Delta B_S\bigr)}{t_{\text{med}}} \quad (\text{理想 WS 100\% 命中 L2})$$
   $$\text{BW}_{\text{E2E,upper}} = \frac{N_{\text{ch}} \cdot \bigl(48{,}192 + \Delta B_S\bigr)}{t_{\text{med}}} \quad (\text{WS 100\% 穿透 HBM})$$
2. **端到端 Wall-Clock MFU 双口径**：
   $$\text{MFU}_{\text{BF16,K2}} = \frac{N_{\text{ch}} \cdot F_{\text{K2,bf16}}}{t_{\text{med}} \cdot \text{Peak}_{\text{BF16,dense}}}, \qquad \text{MFU}_{\text{total,dot}} = \frac{N_{\text{ch}} \cdot (F_{\text{K1,dot}} + F_{\text{K2,bf16}})}{t_{\text{med}} \cdot \text{Peak}_{\text{BF16,dense}}}$$
3. **Roofline 实测拐点**：$I_{\text{ridge}} = \text{Peak}_{\text{BF16,dense}} / \text{BW}_{\text{STREAM}}$。所有汇报表格**主栏固定报端到端 Wall-Clock 口径**，单核（K1/K2 独立计时）仅作诊断附列并显式标注“单核”。

---

## 3. 实验公平性契约：冻结尺子 vs 动态变量（配对验证规则）

🔵 复盘 L4 版 `run_e4_compare_fla`（`kernel/kda_async_k1_k2_exp.py:980–1039`）存在三处未冻结混淆因子：① 输入布局 `[B,T,H,D]` vs `[BH,T,D]` 不同；② `fla` 在计时闭包内分配中间/输出张量而自研核在计时外预分配；③ `reset_peak_memory_stats` 在 `bench_fla`（`L992`）与 `bench_ours`（`L1015`）调用位置错位。910B4 实验从一开始实施**硬冻结 + 配对交替验证契约**：

### 3.1 冻结项（Frozen Contract — 全实验禁止修改）

1. **只读尺子与防篡改哈希**：
   - `optimization/kda_910b4/bench_spec.py`（只读尺子）与 `optimization/kda_910b4/original_kda_910b4.py`（V0 只读快照）一经冻结即锁定 **SHA256** 并写入 `ledger.jsonl` 每条记录；**必须先 `git commit` 本 DESIGN 文档再跑 `scripts/check_scope.py`**，防止 `doc/` 触发越界误报。
   - 任何优化变体上机前必过 **Step B CPU 静态门禁**（AST 解析、禁止 `torch.nn.functional` 兜底、禁止 Python `for t in range(T)` 递归、强制 `tl.program_id().to(tl.int64)` 与尾部 mask 存在）。
2. **统一配对交替计时与噪声门限**：
   - **同进程配对交替**：`num_trials = 5`，每轮按确定性交替顺序测量被比较路径（例如 Trial 奇数 `SF → SR → AR` / `v0 → vN`，偶数反向 `AR → SR → SF` / `vN → v0`；**E2 中每个 $W$ 都必须与 `SyncFull` 现场配对交替**，禁止循环外单测 `SyncFull` 造成温频漂移）。
   - **预热、重复与短核放大**：`warmup = 20`，`iters = 50`；当单次调用耗时 `< 1.0 ms`（如 `BH = 1..4`）时，自动启用内循环放大 `inner = ceil(1.0 / single_ms)` 并除以 `inner`，抑制 Event 计时量化误差。
   - **完整分布与噪声重跑门禁**：统一使用 `torch.npu.Event(enable_timing=True)` + `torch.npu.synchronize()`，输出 `median / mean / std / min / p10 / p90 / cv_pct`；若 `(p90 - p10) / median > 5%`，标记 `NOISY` 并排查温度/频率/背景进程后重跑。
   - **L2 Cache 清刷策略**：在每次正式计时迭代前，可选对一块 `2 × C_L2` 的独立脏缓冲执行写入清刷（`--flush-l2`，E1/E2 带宽标定默认开启；同步留存不刷 L2 的热缓存对照，避免小 `BH` 输入常驻 L2 扭曲带宽结论）。
   - **温频与独占校验**：每次实验前后采集 `npu-smi info`（AICore 频率、芯片温度、功耗、零竞争进程）写入 `ledger.jsonl`；同步记录编译缓存隔离 `TRITON_CACHE_DIR=/tmp/triton_cache/<variant>`，并断言**计时循环内发生 0 次 Triton JIT 编译**。
3. **统一布局与三维度显存口径**：
   - 内部消融（E1 / E2 / E3 / E5）：统一 `[BH, T, D]` 连续布局 + 计时外预分配。
   - 外部对照（E4）：统一 `[B, T, H, D]` 输入，并排报告 **口径 A（纯核热路径，双方计时外备妥布局与输出缓冲）** 与 **口径 B（端到端调用路径，若需 transpose 或 workspace 分配均计入计时闭包）**。
   - 显存统一报告三项指标：**`max_memory_allocated`（增量峰值，统一在 `make_inputs` 后调用 `reset_peak_memory_stats`）**、**`max_memory_reserved`（覆盖 `expandable_segments` 预留碎片）**、以及 **物理显存占用 `torch.npu.mem_get_info()`**（同步记录含输入总峰值）。
4. **结构化 JSONL 溯源账本（保留全部失败与 OOM 记录）**：
   - `optimization/kda_910b4/ledger.jsonl` 每条记录强制包含：`timestamp`, `git_sha`, `bench_spec_sha256`, `original_sha256`, `candidate_sha256`, `variant`, `image_digest`, `cann_version`, `driver_version`, `torch_npu_version`, `triton_ascend_commit`, `npu_state_before`, `npu_state_after`, `exact_cmd`, `env_vars`, `shape`, `flush_l2`, `median_ms`, `mean_ms`, `std_ms`, `min_ms`, `p10_ms`, `p90_ms`, `cv_pct`, `mem_alloc_inc_mib`, `mem_reserved_mib`, `mem_phys_used_mib`, `g1_pass`, `g2_pass`, `g3_pass`, `g4_pass`, `verdict`, `failure_reason`。

### 3.2 动态实验轴（Dynamic Axes — 每次只变一个变量）

| 阶段 | 唯一变化轴 | 固定项 | 回答的核心工程问题 |
|---|---|---|---|
| **Step 0** | 硬件微基准探针 | 单卡 910B4 独占环境 | 标定 AIV `BW_triad`、SDMA `BW_copy`、BF16 峰值、`C_L2` 拐点、Host 派发/Event 延迟及 `msprof` CLI |
| **E0** | 后端迁移（CUDA→NPU）、`int64` 偏移与尾部掩码 | 冻结测试集（含 `T=1,15,17,256,1000`） | 验证 UB 编译、两层精度门禁、NaN 投毒、因果性与三模 `0.0` 位级一致 |
| **E1 + E1b** | 执行拓扑（`SF` / `SR` / `AR`）× `BH` | 同套 K1/K2 核，`T∈{8K, 32K}, W=32` | 定位 20 AIC 拐点（`T=8K` 对齐 L4），并用 `msprof` 实证真实重叠与 Stream-ID 防混叠 |
| **E2** | 窗口大小 $W$（与 `SyncFull` 逐点配对交替） | `BH∈{16, 20}, T=32K` | 量化 910B4 L2 驻留收益 vs 跨窗 $S$ 重载 + Event 派发税拐点 $W^*$ |
| **E3** | 序列长度 $T$（原地 BF16 构造） | `BH=32` (`32K→704K`) + `BH=16` (`512K→1M`), `W=W*` | 量化 32 GiB HBM2e 上 `O(T)` vs `O(2W)` 真实显存与 OOM 边界 |
| **E4** | 外部基线（Tier 1 向量化 PyTorch NPU / Tier 2 `fla`） | 冻结 `[B,T,H,D]`、双口径 A/B、三显存指标 | 在无稻草人、无混淆因子的尺子下给出带尺度的加速比与显存节省 |
| **E5 (V1a→V3)** | 单变量核优化：`V1a BV` → `V1b multibuffer` → `V2 ACLGraph` → `V3 CHUNK=32` | 冻结 `bench_spec.py` 与 G4 矩阵 | 按 Roofline ROI 逐项消融，每步留存假设、数字、`msprof` 计数器与裁决 |

---

## 4. 详细实验矩阵设计

### Step 0 · 910B4 硬件与软件栈实测校准（先校准，再画 Roofline）

运行 `kernel/probe_910b4_hw.py`，结果写入 `kernel/910b4_hw_profile.json`：

1. **环境指纹与 CLI 校验**：采集 `npu-smi info`、驱动/固件、CANN、`torch` / `torch_npu` / `triton-ascend` 版本与 commit；先执行 `msprof --help` 核验 `--application` 与 `--aic-metrics` 参数形态。
2. **HBM 带宽双标定（区分 SDMA 与 AIV）**：
   - `BW_copy`：2 × `512 MiB` FP32 张量 `y.copy_(x)`（可能走 SDMA 引擎）；
   - **`BW_triad`（锁定为 Roofline 带宽屋顶 `BW_STREAM`）**：3 × `512 MiB` FP32 张量执行 `z = x + alpha * y`（`1.5 GiB` 总流量，强制走 AI Core AIV `MTE2/MTE3` 通道，与 KDA 核访存路径一致）。
3. **BF16 Cube 峰值算力（`Peak_BF16`）**：运行 `M=N=K=8192` 的 BF16 `torch.matmul`，反算稠密 TFLOPS 与实测 $I_{\text{ridge}}$；**GEMM 结束后静置 15 s 并复检 `npu-smi` 温度/频率**，避免余热影响后续实验。
4. **L2 Cache 有效拐点探测**：对 `size ∈ {4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256} MiB` 执行重复 AIV 读/写扫描，定位带宽跌落拐点 $C_{\text{L2}}$。
5. **Host 派发与双流 Event 基线延迟**：分别测量 ① 1000 次空小核循环外单次 `synchronize()`（**流水派发速率**，μs/launch）与 ② 逐次 `record_event`/`wait_event` + `synchronize()`（**同步往返 RTT**），并对比 `NPUGraph` 回放耗时。

### E0 · 迁移适配、INT64/UB 门禁与两层精度契约

将 `kernel/kda_async_k1_k2_exp.py` 中的设备调用抽离到 `kernel/device_backend.py`（自动适配 `cuda`/`npu` 的 `Stream`、`Event`、`synchronize`、显存接口，并**将 CUDA 专属启动参数 `num_warps` / `num_stages` 与 `triton-ascend` 专属选项 `multibuffer` 彻底隔离**；所有 `AsyncRing` 同步 Event 强制设置 `enable_timing=False`）：

| 检查项 | 风险点 | 验证方法与硬门限 |
|---|---|---|
| **E0-1 编译与 UB 检查** | K2 `S[128,128]` FP32 在 192 KB UB 可能 `ub overflow` | 分别编译 `BV=128`（`multibuffer=False/True`）、`BV=64`、`BV=32`；记录是否通过及 UB 字节数。若 `BV=128` 溢出，以最小合法 `BV=64, multibuffer=False` 作为 910B4 `V0` 基线 |
| **E0-2 INT64 指针防溢出** | 🔵 基线 `pid_bh * stride_in_bh` 为 `int32`，`BH=32, T>512K` 必溢出 `INT32_MAX` | K1/K2 内 `pid_bh / pid_c / chunk_start / slot_base` 全部 `.to(tl.int64)`（Step B AST 静态强检），并在 `BH=32, T=640K` 抽样验证尾头读写无错位 |
| **E0-3 两层数值精度门禁** | 防 `triton-ascend` 将 K1 `ieee` 静默降级为 Cube HF32/BF16 | **Tier A（FP32 / K1 完整性）**：纯 FP32 路径（或 K1 中间张量 `inv, w_down`）vs `kda_token_ref` 满足 `rtol=1e-5, atol=1e-5`（并日志记录 Cube 实际精度）；**Tier B（BF16 端到端）**：收紧至 `out max|diff| ≤ 5e-3`、`mean|diff| ≤ 5e-4`、`S max|diff| ≤ 5e-3`（对照 L4 实测 `1.13e-3 / 7.34e-5 / 1.01e-3`），且 `isfinite(out) & isfinite(S)` 全真 |
| **E0-4 投毒、因果性与位级一致** | 防跳过执行、脏缓冲复用、数据竞争 | 每次校验前强制 `out.fill_(nan)`、`state.fill_(nan)`；验证 `max|sync_ring - sync_full| == 0.0` 与 `max|async_ring - sync_full| == 0.0`；扰动 `t > t0` 输入确认 `out[:, :t0+1]` 位级不变 |
| **E0-5 边界与尾部掩码** | 🔵 基线 `T // CHUNK` 无 `t < T` mask，直接跑 `T=1000` 会越界并污染 `S` | 修改 K1/K2 接受 `T`，对 `t >= T` 加载置零、存储屏蔽，且**强制将越界槽 `g = 0.0, beta = 0.0`**（防止 `decay_last = exp(sum(g))` 污染终态 `S`）；全过 `BH=1`、`B=2,H=4`、`T ∈ {1, 15, 17, 256, 1000}` |

### E1 & E1b · AI Core 并发拐点扫描与 `msprof` 硬件实证

- **固定参数（双序列长度对齐跨卡与长程）**：
  - **E1-A（L4 严格同尺度对照）**：`T = 8192`（对齐 `kernel/l4_result_2s.json`），`W = 32`；
  - **E1-B（长程主实验）**：`T = 32768`（`2048 chunks`），`W = 32`；
  - 其余固定：`D = 128`, `CHUNK = 16`, `num_trials = 5`, `warmup = 20`, `iters = 50`（短核自动内循环放大至 `≥ 1 ms`），配对交替测量 + `--flush-l2`。
- **扫描轴**：`BH ∈ {1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 64}`（`BH / AIC ∈ [0.05×, 3.20×]`）。
- **每点输出**：`K1/K2` 单核诊断耗时、`SyncFull / SyncRing / AsyncRing` 完整统计分布（median/p10/p90/cv）、`L2Win%`、`AsyncGain%`、`TotalGain%`、**E2E `BW_lower / BW_upper` (% `BW_STREAM`)** 与 **E2E Wall-Clock `MFU_BF16_K2 / MFU_total_dot` (%)**。
- **E1b 硬件实证（独立于计时进程执行，禁止与 `torch_npu.profiler` 双重插桩）**：
  - 选取 3 个代表点：**`BH=8`（40% AIC）**、**`BH=20`（100% AIC）**、**`BH=40`（200% AIC）**。
  - 通过 `msprof --aic-metrics=PipeUtilization --application="..."`（关闭 Python 内 `torch_npu.profiler`）采集 `op_summary_*.csv`：
    1. **真实重叠率与防 Stream Aliasing**：解析 `Task Start Time(us)`、`Task Duration(us)`、`Stream Id`，断言 K1 与 K2 落在不同 `Stream Id` 上并计算真实 `overlap_pct_of_k1`。
    2. **G2 程序化分派断言**：校验计时区间内执行的是 `_k1_prepare_kernel` / `_k2_recurrence_kernel`（`Task Type` 为 `MIX_AIV` / `MIX_AIC` / `AI_VECTOR_CORE`），且**零意外 `aclnnMatMul` / `aclnnCumsum` 回退算子**。
    3. **Da Vinci 流水线计数器**：提取 `Block Dim`、`aic_mac_ratio`、`aiv_vec_ratio`、`aic_mte2_ratio`、`aiv_mte2_ratio`、`aic_fixpipe_ratio`、`task_wait_time`。

### E2 · L2 Cache 驻留窗口与跨窗重载权衡扫描

- **固定参数**：`T = 32768`，分别在 `BH = 16`（对标 L4 E2）与 `BH = 20`（910B4 满 AIC 拐点）运行；**每个 $W$ 均与 `SyncFull` 在同轮内配对交替测量**（消除热漂移）。
- **扫描轴**：`W ∈ {4, 8, 16, 32, 64, 128, 256, 512}`。
  - `RingMiB = BH × 2W × 13,824 / 1024²`（`BH=20` 时跨 `2.11 MiB → 270.00 MiB`，覆盖 Step 0 标定的 $C_{\text{L2}}$）。
  - 精确跨窗 $S$ 搬运均摊：$\Delta B_S = (2 - 1/N_{\text{win}}) \times 65{,}536 / W$ B/chunk-head（如 `W=4, N_win=512` 时约 `32,736 B`，达 K2 L2-hit 载荷 4 倍）。
- **必看指标**：`RingMiB / C_L2`、`L2Win%`、`AsyncGain%`、`TotalGain%`、`num_windows`、`msprof` 中的 `task_wait_time`，由此锁定最优窗口 $W^*$。

### E3 · 长上下文 32 GiB HBM2e 显存扩展与 OOM 边界（修正物理预算）

- **前置改造（必做）**：重写 E3 的 `make_inputs_inplace_bf16()`，直接在 NPU 上以 `torch.bfloat16` 原地分块初始化 `q, k, v, g, beta`，消除基线脚本 FP32 中间态导致的 `7×` 显存尖峰（🔵 基线 `l4_result_2s.json` 中 `384K` 峰值因此多吃 `6.0 GiB`）。
- **双通道扫描（`W = W*`，默认 `32`）**：
  - **主通道 `BH = 32`**：`T ∈ {32K, 64K, 128K, 256K, 384K, 448K, 512K, 640K, 704K}`；
  - **超长 `1M` 验证通道 `BH = 16`**：`T ∈ {512K, 768K, 1024K}`。
- **精确理论预算（单位 `GiB` / `MiB`，🟡）**：
  - `BH=32, T=128K`：稳态 I/O `5.01 GiB`；`SyncFull WS = 3.38 GiB`（总 `~8.39 GiB`）vs `AsyncRing WS = 27.00 MiB`（**-99.2%**）。
  - `BH=32, T=448K`：稳态 I/O `17.53 GiB`；`SyncFull WS = 11.81 GiB`（总 `~29.34 GiB`，叠加 CANN 运行时进入 32 GiB OOM 临界区）。
  - `BH=32, T=512K`：稳态 I/O `20.03 GiB`；`SyncFull WS = 13.50 GiB`（总 **`33.53 GiB > 32 GiB` 必 OOM**）vs `AsyncRing` 总计 `~20.06 GiB`（**可运行**）。
  - `BH=32, T=640K–704K`：稳态 I/O `25.04–27.54 GiB`（探测 `AsyncRing` 自身贴近 32 GiB 的上限；`BH=32, T=1M` 稳态 I/O 即 `40.06 GiB > 32 GiB`，物理不可行，故转由 `BH=16` 通道验证 `1M`：`20.03 GiB` 稳态 vs `SyncFull 33.53 GiB` OOM）。
- **每点记录**：`SyncFull` / `AsyncRing` 的理论 WS (`MiB/GiB`)、`max_memory_allocated`、`max_memory_reserved`、`mem_get_info` 物理已用、状态（`OK/OOM`）与吞吐（tok/s）。

### E4 · 公平外部基线对照（防稻草人 + 双口径 + 三显存指标）

冻结测试矩阵（与 `bench_spec.py` G4 矩阵一致）：`{(BH=8, T=8K), (BH=8, T=32K), (BH=16, T=32K), (BH=20, T=32K), (BH=32, T=32K), (BH=32, T=128K)}`：

1. **Tier 1（必跑，防稻草人冻结基线）**：`optimization/kda_910b4/baseline/pytorch_npu_chunked.py`——纯 `torch_npu` 向量化批量 `bmm`/`matmul` 分块实现（无逐 token Python 循环），离线在 `CHUNK ∈ {16, 64}` 中取较优配置作为强基线，且在口径 A 下采用对称预分配输出 ABI。
2. **Tier 2（可选，视镜像兼容性）**：`fla.ops.kda.chunk_kda`。先过 `triton-ascend` 编译与 E0-3 数值对齐门禁；若部分子核不兼容，如实记录报错边界并终止 Tier 2，不强行绕过。
3. **严格公平双口径**：统一 `[B, T, H, D]` 输入，同进程配对交替计时，并排输出 **口径 A（纯核热路径）** 与 **口径 B（含布局转换/分配端到端）**，以及三维度显存（`allocated` 增量 + `reserved` + `mem_get_info` 物理占用）。

### E5 · Roofline 驱动的严格单变量优化闭环（CoVeR V0 → V3）

严格遵循 `.agents/skills/kernel-opt/SKILL.md` 五步循环，**每次严格只改 1 个变量，先写书面假设再实测，每步执行 Step B 静态检查 → Step C 配对测速 → Step D 按需 `msprof` → Step E 裁决**：

| 变体 | 唯一变更变量 | 冻结项 | 针对的 910B4 瓶颈与 Roofline 假设 |
|---|---|---|---|
| **V0** | `original_kda_910b4.py`（NPU 移植基线，`CHUNK=16`，最小可编译 `BV` + `multibuffer=False`） | 冻结 `bench_spec.py` | 建立 `profile.md` 全矩阵基线与 `msprof` 流水占比 |
| **V1a** | **仅切 `v_split`（`BV ∈ {64, 32}`）**：K2 网格改为 `(BH, D // BV)` | `multibuffer` 保持与 V0 相同、`W=W*`、`CHUNK=16` | 解锁 `H=8/16` AIC 并行度并降低 UB 状态占用，同时量化 `D/BV` 倍 Workspace 重复读放大对大 `BH` 的影响（若小/大 `BH` 最优 `BV` 冲突，允许经 `dispatch.md` 引入分桶派发） |
| **V1b** | **仅切 `multibuffer`（`False → True`）** | 锁定 V1a 最优 `BV`、`W=W*`、`CHUNK=16` | 检验降低 UB 后开启片上双缓冲能否压低 `aiv_mte2_ratio` / `aic_mte2_ratio` 且不触发 `ub overflow` |
| **V2** | **仅引入 `ACLGraph`（`torch.npu.NPUGraph`）捕获窗口循环** | 锁定 V1 最优核、**冻结 `W = W*`** | 分别测试单流 `SyncRing` 与双流 `AsyncRing` 捕获（若 CANN 拒绝跨流 Triton 捕获则优雅降级并记录）；必过 `NaN` 投毒 + 变输入回放校验，同报纯回放与含静态拷贝 E2E 时延（任何 $W$ 再扫仅作附表诊断，不计入 V2 晋级门禁） |
| **V3** | **仅切 `CHUNK = 32`（块内有界重缩放防 `exp` 溢出）** | **保持 `W_tokens = W × CHUNK` 恒定（`W` 减半至 `W*/2`）** | 预登记 Roofline 权衡：`RECORD_BYTES` 由 `13,824 B` 升至 `29,184 B`（`W` 减半后 `RingMiB` 仅 `+5.6%`），K2 复用翻倍，但 K1 `32×32` 逆矩阵由 `6` 次 `16×16` 点积（`49K` FLOPs）增至 `8` 次 `32×32` 点积（`524K` FLOPs，`10.7×`）；实测净收益与 UB 容限 |

---

## 5. 形态保真映射（C7）与两级验证分层（C5）

### 5.1 Production Mapping（C7 必填）

| 本实验机制 | 生产源码参照 | 宿主与语言形态 | 降级声明（① 裁了什么 / ② 为何当前安全 / ③ 何种负载会失效） |
|---|---|---|---|
| K1/K2 融合 + 2-Slot Ring 异步流水 | `FlashInfer` `b12x` / `kda.py` 双缓冲规划；`fla/ops/kda` `chunk_kda_fwd` | 单卡 Python + `triton-ascend` JIT（同进程 NPU 调度） | ① 裁掉 varlen `cu_seqlens` 打包、反向传播与 `D ≠ 128` 泛型；② 本实验聚焦单序列 prefill 算子 Roofline 与显存墙机制；③ 变长混合批（Continuous Batching）或训练反向时需补齐 `cu_seqlens` 与反向核 |
| `v_split` 网格扩展与 UB 适配 | `fla` `chunk_gated_delta_rule_fwd_h` `BV` 切分；`vLLM-Ascend` Triton/AscendC 分块 | Triton NPU kernel 网格 `(BH, D // BV)` | ① 未做跨卡 TP/CP 状态切分；② 单卡算子微基准边界在单卡 20 AIC / 32 GiB 内闭环；③ 单序列超 `704K`（`BH=32`）需多卡 Context Parallel |
| `ACLGraph` 窗口循环捕获 | `vLLM-Ascend` `FULL_DECODE_ONLY` ACLGraph 捕获 | `torch.npu.NPUGraph` 静态图回放 | ① 仅捕获固定 shape 窗口循环；② 基准矩阵 shape 离散有限；③ 动态变长线上请求需配合桶化 padding 或回退 eager |

### 5.2 两级验证分层（C5）

- **LV1（本地 CPU 零卡快速门禁，每次代码改动必跑）**：
  - 执行 `scripts/check_scope.py`（核验只读文件未改）+ Step B 静态 AST 检查（`int64` 偏移、禁用项、掩码存在）+ 逻辑单测；
  - 机器可解析输出 `VERIFY_JSON {"level":"LV1","scope_ok":true,"ast_ok":true,"int64_guard":true,"pass":true}`，任意失败返回非零退出码。
- **LV2（远程单卡 Ascend 910B4 K8s Pod 硬件扩展验证）**：
  - 在独占单卡 910B4 Pod 内依次跑通 Step 0 → E0（G1 全部门禁）→ E1–E4 → `msprof` E1b（G2 程序化分派验证）；
  - 机器可解析输出 `VERIFY_JSON {"level":"LV2","hw":"Ascend910B4","e0_pass":true,"g2_dispatch_ok":true,"pass":true}`，任意失败返回非零退出码。

---

## 6. 910B4 Kubernetes 单卡独占执行规范

### 6.1 脱敏通用 Pod 清单模板（归属 `optimization/kda_910b4/pod_910b4.yaml`，不触碰 `deploy/` platform 写域）

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: kda-910b4-exp
  labels:
    app: kda-910b4-exp
spec:
  restartPolicy: Never
  nodeSelector:
    kubernetes.io/arch: arm64
    # 执行前请通过 kubectl get nodes --show-labels 核对集群实际 910B4 节点标签
    node.kubernetes.io/npu.chip.name: 910B4
  containers:
    - name: kda-bench
      image: <your-arm64-ascend-triton-image>  # 含 CANN + torch_npu + triton-ascend 的 ARM64 镜像
      command: ["sleep", "infinity"]
      resources:
        requests:
          cpu: "16"
          memory: "64Gi"
          huawei.com/ascend-1980: "1"
        limits:
          cpu: "16"
          memory: "64Gi"
          huawei.com/ascend-1980: "1"
      env:
        - name: ASCEND_LAUNCH_BLOCKING
          value: "0"
        - name: PYTORCH_NPU_ALLOC_CONF
          value: "expandable_segments:True"
      volumeMounts:
        - name: dshm
          mountPath: /dev/shm
        - name: workspace
          mountPath: /workspace
  volumes:
    - name: dshm
      emptyDir:
        medium: Memory
        sizeLimit: 16Gi
    - name: workspace
      emptyDir: {}
```

### 6.2 标准执行命令流

```bash
export KUBECONFIG=<path-to-your-kubeconfig>

# 1. 拉起单卡 910B4 Pod，初始化目录并同步 kernel/ 与 optimization/kda_910b4/
kubectl apply -f optimization/kda_910b4/pod_910b4.yaml
kubectl wait --for=condition=Ready pod/kda-910b4-exp --timeout=300s
kubectl exec kda-910b4-exp -- mkdir -p /workspace/kernel /workspace/optimization/kda_910b4 /workspace/results
kubectl cp kernel/. kda-910b4-exp:/workspace/kernel
kubectl cp optimization/kda_910b4/. kda-910b4-exp:/workspace/optimization/kda_910b4

# 2. Step 0：硬件 Roofline 标定 + msprof CLI 校验
kubectl exec kda-910b4-exp -- sh -c 'msprof --help >/dev/null && \
  TRITON_CACHE_DIR=/tmp/triton_cache/probe \
  python3 -u /workspace/kernel/probe_910b4_hw.py \
    --out /workspace/results/910b4_hw_profile.json'

# 3. E0–E4：纯计时受控基线（严禁同时挂载 profiler）
kubectl exec kda-910b4-exp -- sh -c 'TRITON_CACHE_DIR=/tmp/triton_cache/v0 \
  python3 -u /workspace/kernel/kda_async_k1_k2_exp.py \
    --device npu --preset 910b4 --flush-l2 --compare-baseline \
    --out /workspace/results/910b4_v0_results.json'

# 4. E1b：独立进程 msprof 硬件流水线与双流重叠实证（使用 --application 语法，关闭 torch_npu.profiler）
kubectl exec kda-910b4-exp -- sh -c 'TRITON_CACHE_DIR=/tmp/triton_cache/v0 \
  msprof --output=/workspace/results/msprof_e1b \
    --aic-metrics=PipeUtilization \
    --application="python3 -u /workspace/kernel/kda_async_k1_k2_exp.py --device npu --preset 910b4 --only e1b --no-torch-profiler"'

# 5. 回传结构化 JSON/摘要 CSV 到本地 worktree（大体积 trace 二进制不入库）
kubectl cp kda-910b4-exp:/workspace/results/910b4_hw_profile.json kernel/910b4_hw_profile.json
kubectl cp kda-910b4-exp:/workspace/results/910b4_v0_results.json kernel/910b4_v0_results.json
```

---

## 7. 晋级门禁、停止条件与交付物清单

### 7.1 四条硬护栏（任一不过即淘汰）

| 护栏 | 判据 |
|---|---|
| **G1 数值正确性** | Tier A（FP32 / K1 中间产物 `1e-5`）+ Tier B（BF16 `out/S max ≤ 5e-3, mean ≤ 5e-4`, `isfinite`）+ `NaN` 投毒 + 因果性 + 非整除边界（`T∈{1,15,17,1000}`）+ `sync-ring`/`async-ring` 与 `sync-full` 严格 `0.0` 位级一致 |
| **G2 分派与契约** | `msprof` `op_summary_*.csv` 程序化断言 Triton NPU 核执行、零意外 `aclnn` 回退、计时循环内零 JIT 编译、双流 `Stream Id` 互异；state `S` 与输出布局契约不变 |
| **G3 反作弊与尺子冻结** | `scripts/check_scope.py` 全绿；`bench_spec.py` 与 `original_kda_910b4.py` SHA256 零变动；噪声 `(p90-p10)/median ≤ 5%`；保留全部失败/OOM 记录于 `ledger.jsonl` |
| **G4 性能收益** | 在 `bench_spec.py` 冻结的 6 组 headline shape 矩阵上几何平均提速 **`≥ 1.05×`**，且单 shape 劣化 **`≤ 5%`**（强制披露负收益边界；如不同 `BH` 区间存在反向 `BV` 最优值，须经 `dispatch.md` 证明并冻结分桶阈值） |

### 7.2 停止条件（任一即停）

- 连续 2 个变体无有效提升（收益递减）；
- 达到 V3 预定消融上限（或 `max_variants = 8`）；
- K2 在 910B4 满卡场景下达到 **`achieved_BW ≥ 70% BW_STREAM`** 或 **`aic_mac_ratio ≥ 60%`**（真实进入 Cube 计算瓶颈）。

### 7.3 本分支（`feat/kda-910b4-exp`）计划交付物与提交流程

```text
doc/topics/kda_ascend_910b4_experiment_design.md   # 本文（DESIGN v2，须先独立 commit 再启动 CoVeR）
impl-record/variants/<n>_kda_910b4.md              # 构建与实验决策记录（先写记录、后 git commit）
optimization/kda_910b4/
├── pod_910b4.yaml                                 # 单卡 910B4 脱敏 Pod 清单
├── bench_spec.py                                  # 只读冻结测速规格（SHA256 锁定）
├── original_kda_910b4.py                          # 只读 V0 基线快照（SHA256 锁定）
├── baseline/pytorch_npu_chunked.py                # 冻结 Tier 1 强基线（向量化 bmm/matmul）
├── profile.md                                     # Step 0 校准 + V0 基线档案（只追加不重写）
├── ledger.jsonl                                   # 全量结构化 JSONL 账本（含失败与 OOM）
├── dispatch.md                                    # 按需：若存在小/大 BH 反向最优 BV 时的分桶依据
├── kda_910b4_v{1a,1b,2,3}.py                      # 单变量优化变体代码
└── kda_910b4_v{1a,1b,2,3}_notes.md                # 先假设、后测量、带 msprof 证据的变体笔记
kernel/
├── device_backend.py                              # CUDA / NPU 设备与编译选项隔离层
├── probe_910b4_hw.py                              # Step 0 硬件 Roofline 标定脚本
├── 910b4_hw_profile.json                          # 910B4 实测硬件标定数据
└── 910b4_v0_results.json                          # E0–E4 完整结构化实测结果
```

---

## 8. 待裁决项（IMPLEMENT 启动前确认）

1. **容器镜像选型**：优先选用已验证支持 ARM64 + CANN + `torch_npu` + `triton-ascend` 的镜像，并在 Step 0 实测确认 `triton-ascend` 对 `tl.dot(..., input_precision="ieee")`、`tl.cumsum` 与 `tl.bfloat16` 的编译支持度。
2. **E4 Tier 2（`fla`）取舍**：若目标镜像内 `flash-linear-attention` 尚未完整适配当前 `triton-ascend` 版本，E4 以 **Tier 1（冻结向量化 PyTorch NPU Chunked）+ 内部三模消融**为主交付，并客观记录兼容性边界。
3. **跨卡对照口径**：收尾时将 **NVIDIA L4（`kernel/l4_result_2s.json`，`T=8192`）与 Ascend 910B4（`kernel/910b4_v0_results.json`，同尺度 `T=8192` + 长程 `T=32768`）** 并排绘制跨架构 Roofline 对照表（`AI`、E2E `%BW_STREAM`、E2E `Wall-Clock MFU`、`BH_cross / Cores`、`L2 驻留拐点`、32 GiB OOM 长度边界），形成完整的 GPU vs NPU 算子系统分析证据。
