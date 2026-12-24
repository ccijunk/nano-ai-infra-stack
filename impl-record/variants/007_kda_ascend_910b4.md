# 007 · Ascend 910B4 KDA Triton 异步双槽环实验与 CoVeR 单变量优化记录

> **日期**：2026-12-24｜**分支**：`feat/kda-910b4-exp`｜**设计文档**：`doc/topics/kda_ascend_910b4_experiment_design.md`（DESIGN v2，独立 commit `a745024`）  
> **硬件与软件栈**：单卡 Ascend 910B4（20 AIC + 40 AIV，32 GiB HBM2e，PyTorch 可用 `29.49 GiB`）｜`Python 3.12.13`｜`CANN 9.3.0.P036`｜`torch 2.13.0`｜`torch_npu 2.13.0.post1`｜`triton 3.6.0`

---

## 1. 关键决策

1. **先实测标定再画 Roofline（Step 0）**：放弃纸面 800 GB/s / 280 TFLOPS 估算，改用 AIV `Triad`（`614.3 GB/s`）与 `8192³` BF16 稠密 GEMM（`234.8 TFLOPS`）标定出实测拐点 $I_{\text{ridge}} = 382.2\text{ FLOPs/B}$ 与 L2 有效拐点 $C_{\text{L2}} = 96\text{ MiB}$，并实测 `NPUGraph` 派发加速 `17.5×`（`18.43 → 1.05 μs/op`）。
2. **修复 L4 E4 三处公平性混淆因子**：冻结 `optimization/kda_910b4/bench_spec.py` 与 `original_kda_910b4.py`（SHA256 锁定），采用同进程 5 轮配对交替计时 + `--flush-l2`，E4 同时报告口径 A（纯核预分配）与口径 B（含 `[B,T,H,D]` 布局转换与分配）以及三维度显存；E3 改用原地 BF16 构造消除基线 `7×` FP32 峰值，并强制 `int64` 偏移防 `T > 512K` 指针溢出。
3. **坚持 `msprof` 硬件证据驱动的单变量 CoVeR（V1 → V5）**：先写假设再实测，保留所有淘汰变体（V1、V5）及完整 30 行 `ledger.jsonl`。

---

## 2. 实测意外与架构反直觉发现

1. **意外 1：`triton-ascend` Mix-Kernel 隐性 CV-Workspace 爆炸（`~216 KiB/block`）**
   - `SyncFull` 在 `BH=32, T=64K` 仅调用 `_k1_prepare_kernel` 即在 `triton::ascend::allocate` 内部申请 **`27.00 GiB` OOM**（`128K` 飙至 `54 GiB`）；2-Slot Ring（`W=32`）把逻辑块数缩减 64×–2048×，直接在单卡 32 GiB 910B4 上将 `BH=32` 可运行长度推进 **22×（`32K → 704K`, `28.87 GiB`）**，并在 `BH=16` 跑通 **`T = 1,048,576 (1M)`（`29.00 GiB`, `581K tok/s`）**。
2. **意外 2：与 NVIDIA L4 完全反转的瓶颈 + V1 负结果揪出 `aiv_scalar_ratio = 90.1%`**
   - L4 上瓶颈在 K2，910B4 上反转为 K1 占 68% 耗时（仅 ~2.4% 带宽）。V1 把 K1 中 6 次 `16×16` `tl.dot` 改为 AIV 广播乘加后加速比仅 `1.001×`（`REJECT_G4`）；深挖 `msprof` 全列与 10 秒微消融才定位真正元凶：**2D 细粒度网格 `(W, BH)` 引发 `block_batching` 调度与 CV-Workspace 分配税（`2.27×`）** + **2D `tl.arange().to(tl.int64)` 标量化（`1.59×`）**。
3. **意外 3：V2（持久化 K1 1D 网格）+ V3（标量 `int64` / 块内 `int32`）+ V4（双流 `ACLGraph`）连过 G4，零劣化**
   - **V2**：Geomean **`1.667×`**（K1 最高 `3.07×`，`wait_us` 暴降 **11.3×**，`aiv_mte2` 翻倍至 `43.5%`，双流重叠 `66.5%`）；
   - **V3**：Geomean **`1.728×`**（K1 `3.16×`，`aiv_mte2 = 45.3%`，重叠 **`67.1%`**）；
   - **V4**：`torch.npu.NPUGraph` 成功原生捕获**双流 `async_ring_graph`**（通过 `NaN` 投毒 + 变输入回放门禁），Geomean **`1.744×`**，`BH=8` 达 **`2.46×–2.55×`**（含静态拷贝 `2.36×–2.42×`），并将 `BH=16` 抖动从 `8.5%` 压至 `0.6%`。
4. **意外 4：达芬奇 192 KB UB 上“双核异步环（V3/V4）”反杀“零 Workspace 单核融合（V5）”**
   - V5 虽将 Workspace 压至 `0 B`、1 次发射、0 Event，但在 `BH=20/32` 反而比 V3 慢 **`1.30×–1.39×`**（`53.9 vs 41.5 ms`、`103.3 vs 74.5 ms`），`msprof` 证实根因是丧失 `67.1%` 双流并发重叠 + UB 换出（`aiv_mte3=21.5%`, `aiv_scalar=47.0%`）。
5. **评估脚本自检抓包**：初版 `eval_variant.py` 在变输入回放校验中未对静态图复用输出 `self.out` 做 `.clone()`，导致误报 `changed=False`；修正后确认双流 `ACLGraph` 两次变输入均严格对齐参考实现（`1.54e-3 / 1.44e-3`）。

---

## 3. 验证结论

- **LV1**：全部 10 个 Python 文件通过 `lv1_check.py`（`ast_ok=true`, `int64_guard=true`, `mask_guard=true`, `scope_ok=true`），全仓脱敏扫描零违禁字符串。
- **LV2（Ascend 910B4 实机）**：Step 0、E0、E1（`T=8K/32K`）、E1b（`msprof` G2 零 `aclnn` 回退）、E2、E3（`704K`/`1M`）、E4（相对 Tier 1 向量化 PyTorch NPU `chunk=64` 提速 **`8.80×–18.47×`**）及 E5 V1–V5 全部留存结构化 JSON 与 `ledger.jsonl`。

> 本 Topic（Ascend 910B4 KDA 实验与 V0→V5 CoVeR 闭环）完成，待按需合入主线并回写甘特图。
