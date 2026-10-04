# T1d · KDA（Kimi Delta Attention / linear attention）设计

状态：DESIGN v1（2026-10-04，变体线）｜实现：`nano-model/src/nano_model/kda.py`（新文件，C3 注册挂载）
上游消费：T3 block manager（KDA 状态矩阵 = 恒定 O(1)，PLAN L144 stretch 观察）；不参与训练（随机权重验证正确性，PLAN L127）。
机制依据：notes/ai-ml/linear-attention/kda_attention.md（Kimi K3 技术报告 arXiv:2510.26692 转述整理）；PLAN L113/L117/L122/L124/L144。
公开仓库边界：harness 内部 notes/scratch 资产（kda_attention.md、deltanet_demo.py、linear_attention_demo.py）对本仓库外部读者不可见——本文自带全部公式，不依赖外部笔记可读。

## 1. what / why

T1 变体线的第四条正交轴：**MLA 压通道**（T1b，存得少）、**SWA 压位置 / CSA 压时间**（T1c，读得近/远）、**KDA 压记忆本体**——根本不存 per-token KV，把历史增量写进一张**恒定大小**的每头状态矩阵 S，记忆 O(1) 不随序列增长。这是三条「省 KV」路线之外的第一条「无 KV」路线（notes 三路线表：压缩维度 / 稀疏化 / 线性化）。

演进链（每站解决上站局限）：Linear（纯累加，干扰）→ DeltaNet（Delta Rule 精确覆盖）→ Gated DeltaNet（标量 α 整体衰减，粒度粗）→ **KDA（逐通道 α，选择性遗忘）**。

**核心递归公式**（引自 notes §3.4，源 = Kimi K3 技术报告；实现统一为列向量约定，符号首现标注）：

```
S_t = (I − β_t·k_t·k_tᵀ) · Diag(α_t) · S_{t-1} + β_t·k_t·v_tᵀ

S_t ∈ R^{d_k×d_v}   每头状态矩阵（行 = key 通道；每头独立一张，H 张互不共享）
k_t ∈ R^{d_k}       当前 key（L2 归一化后单位范数——Delta Rule 精确擦除前提）
q_t ∈ R^{d_k}       当前 query（读取用；检索旧值用 k，两个读取别混）
v_t ∈ R^{d_v}       当前 value
α_t ∈ (0,1)^{d_k}   逐通道遗忘门（输入生成，非独立参数；Diag(α) 左乘 = 按行缩放）
β_t ∈ (0,1)         标量写入门（输入生成）
I   ∈ R^{d_k×d_k}   单位阵；(I − βkkᵀ) 是左乘擦除算子（擦除是左乘，矩阵乘不交换）
```

读取：`o_t = q_tᵀ·S_t ∈ R^{d_v}`。展开后即官方**三步 DPLR**（对角 + 低秩结构避开 O(d_k²d_v) 矩阵乘）：

```
① 对角衰减    S̃ = Diag(α_t)·S_{t-1}            O(d_k·d_v)
② Rank-1 纠偏 S̃ ← S̃ − β_t·k_t·(k_tᵀ·S̃)         O(d_k·d_v)   ← 读的是「衰减后」状态（先衰减再纠偏，顺序不可换）
③ KV 写入     S_t = S̃ + β_t·k_t·v_tᵀ           O(d_k·d_v)
```

三步 DPLR ≡ 朴素公式（朴素版 `(I−βkkᵀ)·Diag(α)·S` 需显式构造 d_k×d_k 矩阵，O(d_k²d_v)）——等价性是 K2 的验证对象。d_k=4096 时约 2000× 加速（notes §4.2①）。

## 2. 结构与 nano 简化（显式声明）

完整流水线（notes §4.1 官方数据流）：

```
x_t ──► QKV 投影 ──► q_raw ────────────────► L2 norm ──► q_t
              └──► k_raw ──► 短卷积(kernel=4, depthwise 因果) ──► L2 norm ──► k_t
              └──► v_proj ──► v_t
x_t ──► 低秩瓶颈(SiLU(W_α x)→d_g→z) ──► g = g_min·sigmoid(e^A·z) ∈ (g_min,0) ──► α_t = exp(g)   【裁决①②】
x_t ──► sigmoid(Linear(x)) ──► β_t                                                                             【裁决③】
逐 token：三步 DPLR 更新 S ──► o_t = q_tᵀ·S_t ──► RMSNorm + 输出门控(sigmoid(W_g·x) ⊙) ──► o_proj
```

参数（PLAN L122 定死 head_dim=32，其余为本设计补充）：

```
d_k = d_v = head_dim = 32（v_dim=head_dim，GQA/MLA 同惯例）
H = 8（沿用 config）；d_model=256
短卷积 kernel = 4（depthwise 因果，只作用于 key——q/v 不卷积）
有界衰减 g_min = −5（K3 同款：α = exp(g) ∈ (e^{−5},1) ≈ (0.0067,1)，log 域有界防溢出）
低秩瓶颈 d_g = 64（K3 同款；nano 下 d_g>d_k 无参数节省意义，保结构锚点）            【裁决②】
A = 每层一个可学习标量（e^A 缩放 z 的锐度）
```

config.py 增字段（带默认值，GQA/MLA/SWA 路径零影响）：`kda_d_g=64`、`kda_g_min=-5.0`、`kda_conv_kernel=4`。

**NoPE**：KDA 层无 RoPE——位置信息隐式在门控衰减中（K3 的 Gated MLA 层也因此用 NoPE，位置由 KDA 层承担；nano 单层变体只体现「本层不旋转」）。`positions` 参数仅作 C3 接口兼容保留，不参与计算。

nano 有意偏差（全部显式声明）：

1. **逐 token 递归，无 chunked 并行**：WY 表示 / UT 变换 / FlashKDA 是训练效率机制（块内并行喂饱 GPU），非语义机制；PLAN L113 范围 = 「递归状态」。T≤1024 递归足够。mask 结合律易错点（notes）随 chunked 一起不适用。
2. **无 3:1 KDA:MLA 交错**：混合比例是模型配置（K3 93 层 = 69 KDA + 24 Gated MLA），registry 变体按层独立挂载，backbone 不动。
3. **输出门控逐通道**（sigmoid(W_g·x) ∈ R^{H·d_v} ⊙ RMSNorm 后的 o）——fla/KDA 实现惯例。
4. fp32 验证；有界衰减的数值稳定性收益在 fp32 下不单列断言。

## 3. 接口签名

```python
# nano-model/src/nano_model/kda.py（新文件；__init__.py 增一行 import）
@register_attention("kda")
class KDAAttention(AttentionLayer):
    kv_org = KVOrganization(
        pools=1,
        per_token_bytes=lambda cfg: 0,   # 恒定状态：不随序列增长（C3 表达力缺口，见下）
        layout="recurrent_state",        # 语义：H 张 d_k×d_v 状态，每层恒定 H·head_dim²·4B = 32KB（fp32）
    )
    def __init__(self, config): ...
    def forward(self, positions, hidden_states, attn_impl="naive", *,
                state: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        ...  # 仅收 "naive"（递归即唯一实现）；state=(S, k_hist)，见下
```

state 语义（裸张量，selftest 手搓——T1b/T1c cache 惯例的递归版）：

```
state = (S, k_hist)  裸张量二元组
  S      ∈ [B, H, d_k, d_v]              每头递归状态
  k_hist ∈ [B, kernel−1, H·d_k]          短卷积的 k_raw 滚动历史（前 kernel−1=3 帧）
                                         ——decode 步卷积窗口需要 t−3..t 的原始 key 投影，
                                           递归态 S 表达不了这段局部历史，故 state 必须二元组
  None      = 零状态起步（prefill，T>1 时内部逐 token 循环；卷积整段向量化后进递归环）
  非 None   = 既有状态续写（decode T=1；prefill 传零张量同样成立）
  回传方式  = forward 内部 in-place 更新（copy_ 写回两个张量）——递归态必须回流调用方
             （SWA cache 可由调用方从 k/v 重算，S/k_hist 不能），调用方复用同一 buffer
```

append 一致性由此自动成立：状态转移是 forward 的纯函数（S_t = f(S_{t-1}, x_t)），逐 token 续写 ≡ 一次性全量 prefill（K4 验证）。

**C3 表达力缺口**（root 线输入，T1c 先例同款）：`per_token_bytes` 字段语义 = 每 token 每层字节数，无法表达「每层恒定 H·head_dim² 状态」——`0` 是现行字段下最诚实的声明（每 token 增量为零），恒定量以 layout 字符串 + 注释承载。T3 block manager 做 KDA 状态矩阵 stretch 观察时（PLAN L144）触发 C3 演进。【裁决④：声明形态认可否】

## 4. 验证标准（K 系 = KDA 系；先例 V=T1a / M=T1b / S=T1c）

三类检查覆盖（T1c 教训：等价性/独立语义/结构检查各有盲区，共享错误互相免疫）：

| # | 断言 | 类型 | 方法 |
|---|---|---|---|
| K1 | 注册与 KV 声明 | 结构 | `"kda" ∈ registered()`；per_token_bytes(cfg)=0；layout="recurrent_state" |
| K2 | 三步 DPLR ≡ 朴素公式 | 等价 | 逐步三步 DPLR vs 朴素 `(I−βkkᵀ)Diag(α)S+βkvᵀ`（显式构造矩阵）allclose 1e-6 |
| K3 | causal 前向 vs 独立参考实现（PLAN L124①） | 等价 | 实现流水线 vs 独立手写逐步递归参考（不同代码路径）allclose 1e-5 |
| K4 | append decode ≡ full forward（PLAN L124②） | 等价 | 零张量起步逐步续写 decode ≡ 一次性 prefill allclose 1e-5 |
| K5 | Delta Rule 精确覆盖 | 独立语义 | 同 key 二次写入后 kᵀS ≈ v_new（单位范数 k，容差 1e-5）——「检索干净」而非历史叠加 |
| K6 | 逐通道 vs 标量门控差异 | 独立语义（演示） | notes §6 双话题切换场景：标量 α 全删 vs 逐通道 α 选择性保留（打印对比，不作断言） |
| K7 | 先衰减再纠偏顺序敏感性 | 独立语义（演示） | 交换②③（纠偏读未衰减状态）输出差异显著非零（打印，不作断言）——易错点复现 |
| K8 | O(1) 状态账面 | 结构 | N=64 vs N=256 的 state shape/numel/字节 bitwise 相同；per_token_bytes=0 自洽（decode 读取量与 N 无关的账面证据） |
| K9 | 短卷积因果性 | 独立语义 | 改 t>t₀ 的输入 token，位置 ≤t₀ 输出 bitwise 不变（depthwise 因果 padding 核对） |

全部 fp32（随机权重）；device 跟随 `torch.cuda.is_available()`。K5 用手造 key/value（非随机，可控覆盖关系）；K3/K4 用 T=128；K8 用 N∈{64,256}。

## 5. 源码映射与范围边界

| nano 机制 | 生产参照（锚点引自 notes kda_attention.md；一手源 = Kimi K3 技术报告 arXiv:2510.26692） | 备注 |
|---|---|---|
| 递归状态 + Delta Rule | notes §3（Linear→DeltaNet→Gated→KDA 演进链；Delta Rule 源自 Widrow-Hoff 1960） | scratch/deltanet_demo.py、linear_attention_demo.py（harness 内部资产，公开仓库不可见） |
| 三步 DPLR | notes §4.2①（官方实现拆解；d_k=4096 时 ~2000×） | K2 验证等价 |
| 有界衰减 g_min=−5 缩放 sigmoid | notes §3.4💡 + §6.1（K3 技术报告 Figure 3：有界 → chunkwise 对角块全稠密 Tensor Core——硬件反向塑造算法） | 【裁决①】K3 有界版 vs Kimi Linear 无界 −softplus 版 |
| 低秩瓶颈 α 生成 | notes §4.2②（d_g≈64，参数量 d_model×d_k → (d_model+d_k)×64） | 【裁决②】nano 保 64 |
| key 短卷积 kernel=4 | notes §4.2③（depthwise 可分离因果卷积，key 局部语境） | K9 验证因果性 |
| WY/UT 分块并行（FlashKDA） | notes §6.1（Prefill 比基线快 1.72–2.22×） | **不做**（偏差①） |
| 3:1 KDA:MLA 交错 / AttnRes / SiTU-GLU / MoE | notes §5（K3 93 层结构） | **不做**（偏差②——层间混合是模型配置；MoE 归 T1e） |
| 推理侧 KDA 状态管理 | 无 repos/ 锚点（vllm/sglang/aibrix 均无 KDA 支持）；fla 库 KDA 实现为概念参照 | T3 stretch（PLAN L144）：状态矩阵 = 恒定块，非 per-token 块 |

**待裁决项汇总**（IMPLEMENT 前定稿）：
① 衰减形态：K3 有界（g=g_min·sigmoid(e^A·z)，推荐——教学点=硬件反向塑造算法）vs Kimi Linear 无界（−softplus）；
② 低秩瓶颈 d_g：保 K3 同款 64（推荐，结构锚点）vs 缩到 ≤d_k=32（诚实反映 nano 比例）；
③ β 粒度：每头标量 [B,T,H]（推荐，fla 惯例，多头独立写速）vs 全层单标量（Gated DeltaNet 原味）；
④ kv_org 声明形态：pools=1 + per_token_bytes=0 + layout="recurrent_state"（现行 C3 字段下最大声明，§3）。
