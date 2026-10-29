# T1d+ · KDA Triton kernel 后端（学习向扩展）设计

状态：DESIGN v1（2026-10-29，变体线）｜实现：`nano-model/src/nano_model/kda_triton.py`（新文件）+ `kda.py` 增 `attn_impl` 分派
上游消费：T1d KDA 层（`doc/topics/t1d_kda.md`）。**纯增量**：不改 K1–K9 判据、不改 state 契约、不改 `kv_org` 声明。
执行方式：IMPLEMENT 阶段按 `.agents/skills/kernel-opt/SKILL.md`（CoVeR 循环 + 文件分权）推进，变体记入 `optimization/kda/`。
机制依据：`repos/flashinfer/flashinfer/kda.py`（后端矩阵与门面形态）、`repos/flashinfer/flashinfer/kda_decode.py`、`repos/flashinfer/flashinfer/experimental/cake_kda_train/README.md`（chunked 分块）。
公开仓库边界：`repos/` 与 harness `notes/` 对本仓库外部读者不可见——本文自带公式与结论，不依赖外部文件可读。

## 1. what / why

**what**：给 T1d 的 KDA 增加第二条实现路径 `attn_impl="triton"`，用一个编译后的 kernel 取代 `for t in range(T)` 的逐 token Python 递归。

**为什么做**（三条独立动机，按优先级）：

1. **学习**：Triton 是当前唯一能在 SM86（本机 RTX 3050 Ti）上跑、且能表达 tile 级并行的前端。CuTe / CUDA C++ / PTX 三条路线在 SM86 上需要换 atom 集合或重写，留作后续阶段。
2. **尺度边界证据**：nano 尺度（H=8, d=32, T≤1024）下 kernel 版**很可能不比 PyTorch 快**——grid 太小、launch 开销占主导。本 Topic 的目的之一是把这个边界量化出来，而不是假定加速。
3. **上游铺路**：flashinfer 的 KDA 已存在 7 个 prefill 后端 + 6 个 decode 入口，但**没有 Triton 实现**，且全部锁 SM100+/SM103a。若本 Topic 的 kernel 形态成立，它是唯一可移植的那条路。

**为什么不是"替换"**：T1d 当前只有 `naive`（`kda.py` 对其它值抛 `NotImplementedError`），本 Topic 是**新增第三条路径**，不是替换既有实现。

## 2. 范围与结构

三阶段，逐阶段独立可验证（每阶段结束即可停）：

| 阶段 | 内容 | 关键学习点 | 是否改变性能量级 |
|---|---|---|---|
| A | decode 单步 kernel（T=1），grid = H | warp/head 映射、state 读写、fp32 精度 | 否（消除 launch，收益在 B） |
| B | chunked prefill（BT=16/64 + WY 表示） | 串行环 → 块内矩阵乘的等价变换 | 是（算法级） |
| C | 接入 `attn_impl="triton"` | 接口契约、state 生命周期 | — |

明确**不做**：fp8/fp4、TMA、cluster/DSMEM、autotune（nano 只有一种 shape）、训练反向、cuDNN 对照。

### 2.1 必须守住的契约（来自 T1d，不可让步）

```
state = (S, k_hist)  FP32 裸张量二元组，forward 内 in-place 写回
  S      ∈ [B, H, d_k, d_v]      每头递归状态（nano: [B,8,32,32] = 32KB/层/序列）
  k_hist ∈ [B, kernel−1, H·d_k]  短卷积 k=4 的滚动历史（S 表达不了这段局部历史）
更新顺序（三步 DPLR，顺序不可换）：
  ① 对角衰减   S̃ = Diag(α_t)·S_{t-1}
  ② Rank-1 纠偏 S̃ ← S̃ − β_t·k_t·(k_tᵀ·S̃)      ← 读的是「衰减后」状态
  ③ KV 写入    S_t = S̃ + β_t·k_t·v_tᵀ
读取：o_t = q_tᵀ·S_t
```

kernel 版必须逐条复现上述语义；尤其中间值不得升/降精度（fp32 进、fp32 出，`tl.dot` 用 `input_precision="ieee"`）。

### 2.2 chunked 分块的等价性（阶段 B 的算法核心）

块内不逐 token 递推，而是先算块内 WY 表示（下三角逆），再一次性更新：

```
块大小 BT：S 在块内保持常量 → 块内各 token 的 o 可并行
块间：只传一次 S（完整 fp32 状态，不做 split 近似）
```

块间顺序仍严格串行（S 依赖前一块的输出），因此 B 阶段仍是 `grid = H`（每头一个 block 沿 T 方向串行），并行度来自块内 token 维度。这是「用并行度换 launch 次数」的最小改动版本；真正的多块并行（split state + 合并）不在本 Topic 范围。

### 2.3 两条路径的启动形态对比

```
naive  : T 次 forward 调用 → 每次若干 torch op → T × k 个 kernel launch
triton : 1 次 launch（grid=H）→ 块内 BT 个 token 并行 → 块间 BT 步串行循环
```

## 3. 接口签名

```python
# nano-model/src/nano_model/kda_triton.py（新文件）
def kda_prefill_triton(q, k, v, alpha, beta, state: tuple[Tensor, Tensor],
                       d_k: int, d_v: int, bt: int = 16) -> Tensor:
    """整段 T 一次算完；state 内 S/k_hist in-place 更新；返回 o [B,T,H·d_v]。"""

def kda_decode_triton(q, k, v, alpha, beta, state: tuple[Tensor, Tensor],
                      d_k: int, d_v: int) -> Tensor:
    """T=1 单步；语义与 naive 的 T=1 完全一致。"""

@triton.jit
def _kda_prefill_kernel(S_ptr, kh_ptr, q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, o_ptr,
                        T, H: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
                        BT: tl.constexpr, KH_WIN: tl.constexpr): ...
```

```python
# nano-model/src/nano_model/kda.py（改造）
class KDAAttention(AttentionLayer):
    def forward(self, positions, hidden_states, attn_impl: str = "naive", *,
                state: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        impl = {"naive": self._forward_naive, "triton": self._forward_triton}
        if attn_impl not in impl:
            raise NotImplementedError(f"attn_impl={attn_impl} not supported; use {sorted(impl)}")
        return impl[attn_impl](positions, hidden_states, state=state)
```

签名不变、默认值不变 → GQA/MLA/SWA 路径与既有调用零影响。

## 4. 验证标准（X 系 = 本 Topic；全部 LV1）

镜像：`nano-stack/base:torch-cu13-py312`（torch 2.9.1+cu130 已带 triton，不新增依赖）。
统一命令形态（C5 R1：以 `docker run` 开头）：

```
docker run --rm --gpus all --network none -v "$PWD":/w -w /w \
  -e PYTHONPATH=/w/nano-model/src nano-stack/base:torch-cu13-py312 \
  python3 -u -m nano_model.selftest --impl triton
```

| # | 断言 | 类型 | 方法 |
|---|---|---|---|
| X1 | 单步 decode 对拍 | 等价 | triton T=1 vs naive T=1，fp32 allclose 1e-5；随机 20 组 (B,H,d) |
| X2 | 整段 prefill 对拍 | 等价 | triton 一次调用 vs naive 逐 token，T∈{16,64,128}，allclose 1e-5 |
| X3 | chunk 边界正确性 | 等价 | T 不是 BT 整数倍（如 T=17/65）时尾部处理正确，allclose 1e-5 |
| X4 | T1d K1–K9 全过 | 回归 | 切换 `attn_impl="triton"` 跑既有 K 系，全绿 |
| X5 | state 契约 | 结构 | in-place：调用前后 `data_ptr()` 不变；`k_hist` 与 naive bitwise 相同（共用同一卷积实现） |
| X6 | 因果性 | 独立语义 | 改 t>t₀ 的输入，位置 ≤t₀ 输出 bitwise 不变 |
| X7 | launch 次数 | 结构 | `torch.profiler` 统计：整段 T 的 CUDA kernel 数 ≤ 常数（与 T 无关），naive 为 O(T) |
| X8 | 尺度边界报告 | 记录（非断言） | 两个尺度跑 baseline vs triton：nano(H=8,d=32,T=64) 与 reference(H=64,d=128,T=2048)；输出 `X8_JSON {shape, naive_us, triton_us, speedup}`；**允许 nano 尺度 <1.0**，禁止只报大尺度 |

X8 是本 Topic 的核心产出之一：**任何"加速"结论必须带尺度**（项目既有教训：benchmark 结论携带尺度边界）。

## 5. 源码映射

| 本 Topic 机制 | 生产参照 | 备注 |
|---|---|---|
| 门面 + 多后端分派形态 | `repos/flashinfer/flashinfer/kda.py`（`backend` 字面量：`cute-dsl` / `cute-dsl-persistent` / `small-bh` / `tirx` / `ptx` / `cake` / `cudnn` / `auto`） | 本 Topic 只实现 `triton` + `naive` 两个值，形态对齐 |
| decode 单步入口 | `repos/flashinfer/flashinfer/kda_decode.py`（`_RELEASED_DECODE_BACKEND = "cute-dsl"`） | 对应阶段 A |
| chunked 分块（BT / WY） | `repos/flashinfer/flashinfer/experimental/cake_kda_train/README.md`（BT=16 两阶段） | 对应阶段 B |
| Triton tile 编程惯例 | `repos/flashinfer/flashinfer/triton/norm.py`、`gemm.py`、`page.py` | 本仓库内 Triton 算子的既有写法 |
| 三步 DPLR / state 二元组 | `doc/topics/t1d_kda.md` §1、§3 | 语义唯一真源 |
| LV1 验证形态 | `doc/topics/c5_verify_contract.md` §2 | 命令以 `docker run` 开头 |

## 6. 代码归属：不 fork flashinfer（决策）

**决策：本 Topic 的 kernel 放在 `nano-model/src/nano_model/kda_triton.py`，不 fork flashinfer、不建顶层 ops 包。**

理由：

1. **契约不匹配才是主要成本**：flashinfer 的门面要求 workspace、plan cache、`cu_seqlens` 打包与白名单校验；nano 的 state 是 `(S, k_hist)` 二元组且必须 in-place 回传。适配这层**比写 kernel 本身更贵**，且适配完得到的仍是"在 flashinfer 里跑 nano 的奇怪形状"。
2. **依赖代价**：fork 会把 CUTLASS / csrc 构建 / JIT 缓存 / 8 个后端的白名单一并拖进来，而本 Topic 只需要一个 Triton kernel。nano-model 现在是纯 Python 包，`torch` 已自带 triton。
3. **有消费者原则**：`nano-kernels/` 这类顶层包目前只有 KDA 一个消费者，不建；等第二个消费者出现（如 attention 的 flash 变体），再抽公共包。

**触发 fork 的条件**（写下来以防将来拍脑袋）：

- 本 Topic 的 Triton kernel 在大尺度上证明有竞争力（X8 中 speedup ≥ 1.5 且不劣于手写 PyTorch 分块），**且**
- 需要向 flashinfer 提交 `backend="triton"`（此时 fork 形态 = 只加一个文件 + 注册，patch 极小），**且**
- 有能跑 SM100+ 的硬件做回归（否则 CI 覆盖不了既有 7 个后端）。

未满足时，任何"为了学习 kernel 而 fork flashinfer"的路线都应被否决：学习目标是 kernel 本身，不是大型项目的构建系统。

## 7. 待裁决项（IMPLEMENT 前定稿）

① **块大小 BT**：16（对齐 `cake` 的两阶段形态，教学对比方便）vs 64（对齐 `cake_kda_train` 的 chunk=64，长序列吞吐更好）。
② **阶段 B 是否做**：仅阶段 A + C（最小闭环，够验证契约与 launch 次数）vs A+B+C（拿到算法级收益）。
③ **X8 的 reference 尺度**：H=64/d=128/T=2048（贴近真实模型）vs 再加一档 T=8192（拉长序列，暴露 O(T) 差距）。
④ **是否保留 naive 路径**：保留（对照与回退）vs 仅在 selftest 内保留。建议保留——K2/K3 的等价性验证依赖它作为独立实现。
