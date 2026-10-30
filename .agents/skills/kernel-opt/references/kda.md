# KDA 事实卡（优化时直接引用）

本页只收录**优化时会用到的、可核对的 KDA 事实**。不含通用策略（见 `optimization-strategies.md`）。

**标注约定（务必遵守）**：
- 🔵 **已核实** —— 附本地 `文件:行` 或 arXiv 编号，可直接引用
- 🟡 **本仓库推导** —— 由公式直接推得，未在外部文献中找到同款表述，引用时须注明"推导"
- ⚪ **待核实** —— 未验证，**不得写进 NOTICE / 面试材料 / 对外文档**

---

## 1. 三步 DPLR（顺序不可换）

```
① 对角衰减   S' = Diag(α_t) · S_{t−1}
② Rank-1 纠偏（读衰减后的 S'）   S'' = S' − β_t k_t (k_tᵀ S')
③ KV 写入    S_t = S'' + β_t k_t v_tᵀ
```

🔵 依据：[kda_attention.md §3.4](file:///home/laeq/code/harness/training-ai-infra/notes/ai-ml/linear-attention/kda_attention.md)（与 Kimi Linear 技术报告 arXiv:2510.26692 对齐），并与 T1d 实现一致（K1 断言 `max|d|=2.38e-07`）。

**易错点**：② 必须在 ① **之后**。先纠偏再衰减是 Gated DeltaNet 的顺序，两者结果不同。
**KDA 相对 Gated DeltaNet 的两处升级**：α 是**向量**（逐通道）而非标量；纠偏读取衰减**后**的状态。

## 2. 状态规模 → 瓶颈判据

```
单层单序列状态字节数 = H × d_k × d_v × dtype_bytes
                     = 64 × 128 × 128 × 4           （H=64, d_k=d_v=128, fp32）
                     = 4 MiB
```

🟡 推导：decode 每生成一个 token 必须完整读一遍状态（无法只读一部分）。
理论下限 = `4 MiB / 有效带宽`；3050 Ti（约 192 GB/s）≈ **21 μs / 层 / 序列**。
→ **decode 是 memory-bound，不是 compute-bound**。判据用这个公式，不靠直觉。

若算出实测与下限差一个数量级，说明瓶颈不是带宽，回到 `optimization-strategies.md` §1 重新分类。

## 3. chunk 内并行 / chunk 间串行

```
chunk0 ──► chunk1 ──► chunk2 ──► chunk3       ← 块间串行：靠 h0/ht 传状态
  ↑ BT 个 token 并行    ↑ 每块等前一块的 S

串行链长度 = ceil(T / BT)     例：T=1024, BT=16 → 64 步
```

🔵 依据：vLLM 内置的 fla 实现显式传递 chunk 状态 ——
[`kda.py:79`](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/third_party/flash_linear_attention/ops/kda.py#L79) `h0=initial_state, ht=final_state`；
chunk 内并行由三个 kernel 分工：`chunk_kda_scaled_dot_kkt_fwd`（intra）、`recompute_w_u_fwd`（W/U 变换）、`fused_kda_gate_chunk_cumsum`（衰减累积）。

**所以「chunked 并行」只在块内成立**，块间仍是串行链。这是与「全序列并行」的分界线。

## 4. split state + 合并（全序列并行）

### 4.1 为什么可行：对 S 仿射

🟡 推导 × 🔵 公式：把第 1 节三步合成一次映射，`S_t` 对 `S_{t−1}` 是**仿射**的：

```
S_t = A_t · S_{t−1} + B_t
  A_t = (I − β_t k_t k_tᵀ) · Diag(α_t)
  B_t = β_t k_t v_tᵀ                  （与 S 无关）
```

仿射映射可复合 → 段间可以并行扫描（parallel scan over affine transitions）。

### 4.2 关键修正：块转移矩阵是「对角 + 低秩」，不是物化的 d_k×d_k

单 token 的 `A_t` 含 `k_t k_tᵀ`，但**一整块的转移不需要按 token 连乘**。chunkwise 形式把块内纠偏折进 W/U 因子，块的转移写成：

```
S_out = (Diag(γ_c) − K_cᵀ W_c) · S_in + K_cᵀ U_c        γ_c = exp(累计衰减)
                 └── 单位阵 + BT 秩修正 ──┘
```

- 存储代价：`K_c, W_c, U_c` 各为 `BT × d`，而非 `d_k × d_k`
- 合并两段：`(D₂ − K₂ᵀW₂)(D₁ − K₁ᵀW₁)` → 秩增到 `2·BT`；合并 N 段 → `N·BT`
  → BT=16、N=4 时秩 ≈ 64，远小于 d_k=128/4096，合并代价可控
- **结论**：合并走 WY/UT 因子，不是矩阵乘法物化。这是 WY 表示的深层用途。

🔵 依据：fla 的 chunk 实现把块内纠偏收到 `recompute_w_u_fwd`（W/U），输出走 `chunk_gla_fwd_kernel_o`。

### 4.3 真实成本是「传状态」，不是「算矩阵」

🔵 flashinfer `ptx` 血缘的集成说明原文：

> Remove approximate split planning and expected-norm substitution. **Splits exchange the complete FP32 recurrent state.**

（[ptx/README.md:21](file:///home/laeq/code/harness/training-ai-infra/repos/flashinfer/csrc/kda/ptx/README.md#L21)）

两点据此更正：
1. split 是**生产实现里真实存在**的机制，不是理论玩具
2. flashinfer 删掉的是**近似** split planning，不是 split 本身；精确 split 的代价是**搬运完整 fp32 状态**（第 2 节那个 4 MiB/层/序列）

**此前一次表述需修正**：不能说"删掉 split 省了计算"，准确说是"删掉近似规划（省误差与额外规划计算），保留精确 split，代价转为状态搬运"。

## 5. 精度契约

| 项 | 值 | 依据 |
|---|---|---|
| 状态 dtype | fp32（与 `initial_state` 必须一致） | 🔵 [kda.py:374](file:///home/laeq/code/harness/training-ai-infra/repos/flashinfer/flashinfer/kda.py#L374) |
| `tl.dot` | 参考为 fp32 时用 `input_precision="ieee"` | 🟡 项目约定（`templates/kernel_triton.py`） |
| 对拍阈值 | fp32 `allclose 1e-5` | 🔵 T1d K1–K9 既有判据 |
| 确定性 | 固定归约顺序、不用 atomic（训练 fwd/bwd 位级一致） | 🔵 cake_kda_train README |

## 6. 架构白名单（决定策略能不能用）

| 实现 | 可用 CC | 备注 |
|---|---|---|
| flashinfer `ptx` | **仅 10.3a** | H64/H96、D128、seq≤16384、≥32 token |
| flashinfer `cake` | 10.0 / 10.3 / 10.7 | 训练 chunk=64 |
| flashinfer `cute-dsl` 系 | 10.x / 12.0 | prefill 主力 |
| flashinfer `cudnn` | 10.0 | 单序列 BF16 prefill |
| fla / vLLM Triton | 8.0+ | **SM86 唯一可行路线** |
| nano-model naive | 任意 | 纯 PyTorch 串行环 |

→ 目标为 SM86 时，`optimization-strategies.md` §0 里 TMA / cluster / tcgen05 / wgmma 四类策略**全部跳过**。

## 7. 来源清单

**论文**
- arXiv:2510.26692 —— Kimi Linear 技术报告（KDA 定义、有界衰减、结构）
- arXiv:2406.06484 —— DeltaNet（WY 表示、chunkwise 并行）
- arXiv:2412.06464 —— Gated DeltaNet（标量门控前身、过渡形式）

**本地实现（可直接读）**
- [flashinfer/kda.py](file:///home/laeq/code/harness/training-ai-infra/repos/flashinfer/flashinfer/kda.py) —— 门面与 `auto` 判据
- [flashinfer/kda_kernels/](file:///home/laeq/code/harness/training-ai-infra/repos/flashinfer/flashinfer/kda_kernels) —— 7 prefill / 6 decode / cake train
- [vllm: third_party fla kda.py](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/third_party/flash_linear_attention/ops/kda.py) —— chunk + recurrent 的 Triton 参考
- [vllm: fused_kda_decode_kernel.cu](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/csrc/libtorch_stable/kimi_k3/fused_kda_decode_kernel.cu) —— CUDA decode 实现
- [vllm: tests/models/kimi_k3/test_kda.py](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/tests/models/kimi_k3/test_kda.py) —— 正确性判据
- [sglang: kda_backend.py](file:///home/laeq/code/harness/training-ai-infra/repos/sglang/python/sglang/srt/layers/attention/linear/kda_backend.py) —— 后端 dispatcher

**本项目**
- [nano_model/kda.py](file:///home/laeq/code/harness/training-ai-infra/nano-ai-infra-stack/nano-model/src/nano_model/kda.py) —— T1d 语义基线（`(S, k_hist)`、in-place）
- [kda_attention.md](file:///home/laeq/code/harness/training-ai-infra/notes/ai-ml/linear-attention/kda_attention.md) —— 公式与结构推导

## 8. 待核实（⚪ 不得对外引用）

1. 第 4.2 节的 `Diag(γ) − KᵀW` 形式：本仓库推导，**未逐行核对 fla 源码**确认符号与 γ 的定义位置
2. 合并 N 段后秩仍为 `N·BT` 且不含额外稠密项：仅对小 N 手工验算过
3. `k_hist` 短卷积（k=4）在 split 场景下的切分方式：拆分点处的 3 个 token 历史从哪来，未设计
4. 21 μs/层/序列 的下限是**算出来的**，未在 3050 Ti 上实测验证
5. cake 的 `BT=16` 与 fla 的 chunk 大小是否语义等价（块内纠偏口径是否一致），未比对
