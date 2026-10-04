# T1c · SWA + CSA2（滑动窗口 + 压缩稀疏注意力 + 跨层分摊）设计

状态：DESIGN v2（2026-10-03，变体线）｜实现：`nano-model/src/nano_model/swa_csa.py`（新文件，C3 注册挂载）
v2 修订：纳入 CSA2 三模式（用户裁决 2026-10-03，PLAN L107/L116/L119 标题原文为准）；原「单层 CSA 是 PLAN 范围」论断撤回——PLAN 正文只写了单层机制，标题是 CSA2，歧义应交裁决而非静默缩窄。
上游消费：T3 block manager（双池：滑窗块可回收 + 压缩池只读）；不参与训练（随机权重验证正确性）。
机制依据：notes/ai-ml/transformer/swa_csa_mechanism.md（一手源码核对 @2026-09-13）；PLAN L107/L116 参数定死（行号 @ commit c2f49ff 后的工作树，哈希经 root/013 历史改写）。

## 1. what / why

三个正交维度（笔记核心图式）：**MLA 压通道**（存得少，T1b 已做）、**SWA 压位置**（读得近，O(N·W)）、**CSA 压时间**（读得远，长程便宜）。DeepSeek-V4 单层 = 近端全看（SWA）+ 远端精选（CSA top-k）+ 单次 softmax 双源合并：

```
K̃ = [ K_swa（窗口内 W 个原始 KV） ‖ K_cmp（indexer 从压缩池选中的 top-k 条目） ]
O = softmax(Q·K̃ᵀ·scale)·Ṽ          ← 一次 softmax，近端远端同场竞技
```

「一次 softmax」是本变体的第一教学点：两次子 softmax 各自归一后相加是错的（分母不是对整个可见集合，分布被扭曲）；正确的分块算法是 flash decoding 式 log-sum-exp 重缩放合并——这正是验证 S4 的参考实现。

decode 读取量 = W + topk = **常数，与上下文长度无关**（V4 把 1M 上下文 KV 从 ~61GB 压到 ~9.7GB 的结构基础）。

CSA2（V4.1，报告 2.3 节）**不是新单层机制，是把稀疏检索成本跨层分摊**：

```
Full    : 自己全量打分（= 上述单层 CSA，基线）
Reindex : 复用前层 cmp 条目（含 indexer 打分用的 K），自己的 Q 只在候选池内重打分 → 深层省重复全量打分
Reuse   : 复用前层 top-k 索引，不算不打分 → 省整个 indexer

分层索引器：第一个 Full 层全量打分建候选池（V4.1 = 16,384，128K ctx 尺度的产物），
后续层只在池内打分 → 深层 indexer 单 query 打分量 O(N/ratio) → O(pool)。
nano 取 pool = topk×4 = 64：保机制不保规模。
```

## 2. 结构与 nano 简化（显式声明）

**底座：GQA（非 MLA）**。V4 是 MLA latent 底座；nano 版砍掉 latent 还原，让教学焦点落在 SWA/CSA 正交性与双源 softmax 上。MLA+CSA 叠加留 T1e/future work。

```
参数（PLAN L117 定死 + 本设计补充）：
  W（swa_window）= 32      压缩池：compress_ratio = 4      topk = 16
  compress_dim = 64（compressor 输出向量维度）
  头几何沿用 config：H=8, n_kv=2, head_dim=32

单层前向（query 位置 i）：
  普通 token：q_proj→q_norm→RoPE（GQA 同款）；k_proj/v_proj 写 SWA 池
  压缩：每 ratio=4 个 token 产出 1 条压缩条目（块满才产出，块级因果）
         c_b = RMSNorm( Σ_{t∈block} σ(W_g·h_t) ⊙ (W_v·h_t) )      ← 独立权重，块内顺序无关 → append 一致性自动成立
         条目 K/V = k_cmp_proj(c_b)/v_cmp_proj(c_b)，RoPE 用块尾位置 4b+3（"截至此块"，V4 同构）
  indexer：score_b = (RoPE_i(W_iq·h_i))·K_cmp_b / sqrt(head_dim) → 全候选 top-k（短序列自然截断）
           （indexer query 同样施 RoPE@i，与块尾旋转的 K_cmp 构成相对位置打分——V4 indexer 位置感知同构；
             indexer 独立性 = 独立 query 投影 W_iq；条目侧直接复用压缩 K，免缓存 index 向量——与 V4 独立 index 缓存的有意偏差，见 §5）
  合并：K̃ = [K_swa(i-W+1..i) ‖ K_cmp(top-k)]，单次 softmax（prefill 用合并池+行级 mask，
        decode 用 gather 后 concat——mask 列选择 ≡ gather，数学同构）
```

config.py 增字段（带默认值，GQA/MLA 路径零影响）：`swa_window=32`、`compress_ratio=4`、`csa_topk=16`、`compress_dim=64`、`csa_pool_mult=4`（候选池 = topk×pool_mult = 64，仅 CSA2 消费）。

CSA2 跨层接线（C3 合规：全部自包含于本变体文件，不动 block.py/backbone 共享代码）：

```python
class CSA2Pool:
    """layer-1 Full 填充、layer-2 消费的跨层共享对象；cmp 条目在 cmp_cache 只读共享，不复制。"""
    pool_indices   # layer-1 全量打分的 top-64 条目索引（layer-1 自己的 top-16 ⊆ pool）
    topk_indices   # layer-1 的 top-16（Reuse 直接复用）
```

`SWACSAAttention` 构造期增 `mode ∈ {full, reindex, reuse}` 与 `pool: CSA2Pool | None`，默认 `mode="full"`（backbone 路径 = 单层语义，forward 签名不变）；CSA2 在 selftest 直接构建两个实例手工接线。SWA 半边是每层自己的 swa_cache，不参与分摊——CSA2 只分摊 cmp/indexer 侧。

## 3. 接口签名

```python
# nano-model/src/nano_model/swa_csa.py（新文件；__init__.py 增一行 import）
@register_attention("swa_csa")
class SWACSAAttention(AttentionLayer):
    kv_org = KVOrganization(
        pools=2,
        per_token_bytes=lambda cfg: 2 * cfg.n_kv_heads * cfg.head_dim * 2      # SWA 池 256B
                                   + (2 * cfg.n_kv_heads * cfg.head_dim * 2) // cfg.compress_ratio,  # cmp 池折算 64B
        layout="swa_window+cmp_block",   # 池 0：滑窗原始 KV（可回收，总量 O(W)）；池 1：压缩条目（块级追加）
    )
    def __init__(self, config, mode="full", pool=None): ...   # mode ∈ {full, reindex, reuse}
    def forward(self, positions, hidden_states, attn_impl="naive", *,
                swa_cache=None, cmp_cache=None) -> torch.Tensor:
        ...  # 仅收 "naive"（合并路径即唯一实现）；cache 语义同 T1b：裸张量，selftest 手搓
```

C3 表达力缺口（记入 §5，root 线输入）：KVOrganization 无法表达「SWA 池总量有界 O(W)」与「cmp 池按块追加」——pools=2 + layout 字符串是现行机制下的最大声明，T3 block manager 需要更多语义时触发 C3 演进。

cache 语义（同 T1b：裸张量，selftest 手搓维护；forward 收历史、内部拼当前步）：

```
swa_cache = (k [B,S,KV,Dh], v [B,S,KV,Dh])    滚动窗口，S ≤ W（超 W 弃头 = 物理删除）
                                              None = prefill；非 None = decode（t=0 传空张量走 decode 分派）
cmp_cache = (k_cmp [B,Nb,KV,Dh], v_cmp [B,Nb,KV,Dh])    压缩池，块级追加
                                              full prefill 拒绝（自算）；reindex/reuse prefill 必传
                                              （前层全量共享条目，只读）；decode 可为 None（尚无完整块）
```

压缩条目由调用方「块满即算」产出（调 `_compress_blocks`，即偏差③的无状态化）：块边界对齐绝对位置网格（块 b 覆盖 [4b, 4b+3]），块内顺序无关 → 任意块对齐的 chunk 切分结果一致，append 一致性自动成立。indexer 对外语义 = **块索引**：dbg `cmp_idx` / `pool_indices` / `topk_indices` 均为块索引（reindex 池内打分后经「池列下标 → 块索引」映射，S7① 结构检查验证）。

## 4. 验证标准（S = SWA/CSA 系，避开契约名 C1-C3）

| # | 断言 | 方法 |
|---|---|---|
| S1 | 注册与 KV 声明 | `"swa_csa" ∈ registered()`；kv_org：pools=2、per_token_bytes(cfg)=320、layout="swa_window+cmp_block" |
| S2 | SWA 窗口语义 | 构造 topk=0 变体（自然截断=纯 SWA）：改窗口外 token → 前缀 query 输出 bitwise 不变；改窗口内 → 变化 |
| S3 | indexer top-k 正确 | 实现分数 vs 参考实现（同源 einsum 分数 + torch.topk）选中索引集合一致；块数 < topk 时自然截断 |
| S4 | **双源单 softmax ≡ LSE 分块合并**（核心） | 实现（SDPA 合并池 + 行级 mask）vs 参考实现（SWA 子集局部 softmax + cmp 子集局部 softmax → log-sum-exp 重缩放合并）allclose 1e-5；并打印「两次子 softmax 直接相加」的错误实现差异（易错点演示，不作断言） |
| S5 | append decode 一致性 | 滚动窗口 cache（超 W 弃头）+ 每 ratio token 产出压缩条目 + decode indexer 全池打分 → 逐步输出 ≡ full forward（T1a V4/T1b M5 惯例） |
| S6 | decode 读取量常数 | N=64 与 N=128 的 decode 步参与 key 数相同 = min(i+1,W) + min(topk, blocks) = 32+16（总量与 N 无关的账面证据） |
| S7 | CSA2 Reindex 池内重打分 | ① 结构：layer-1 topk ⊆ pool、Reindex 选中 ⊆ pool；② 数值：池内打分+gather 注意力 vs 同语义参考实现 allclose 1e-5；③ 账面：打分矩阵 [pool] vs [blocks]（O(N)→O(pool)）；④ 近似性演示（打印不断言）：layer-2 全局 topk 与 pool 的重叠数——候选池是近似过滤，召回取决于跨层分数相关性，这正是 V4.1 取 32× 大池的原因 |
| S8 | CSA2 Reuse 复用索引 | Reuse indices == layer-1 topk_indices（bitwise）；输出 ≡ 同索引直接 gather 的注意力 allclose；零打分账面（无 score matmul） |

全部 fp32（随机权重）；device 跟随 `torch.cuda.is_available()`。S2–S6 prefill 用 T=128（32 块 > topk=16，选择才真正生效）；S7/S8 用 T=512（128 块 > pool=64 > topk=16，池筛选才真正生效）；CSA2 在 prefill 侧演示（分摊机制与 decode 同构，decode 侧不单列）。

## 5. 源码映射与范围边界

| nano 机制 | 生产参照（锚点引自笔记 swa_csa_mechanism.md，①=一手核对） | 备注 |
|---|---|---|
| 三档压缩 ratio ∈ {1,4,128} | `repos/vllm vllm/v1/attention/backends/mla/sparse_swa.py:34-53` | nano 单档 ratio=4 |
| 调度层生成索引（K̃ 列号清单） | 同上 `sparse_swa.py`（gather_len L322） | nano prefill 用行级 mask（列选择 ≡ gather） |
| decode gather + kernel | `repos/vllm vllm/models/deepseek_v4/nvidia/flashmla.py:231-247`（swa_cache+swa_indices 与 extra_k_cache+topk_indices 两半） | nano gather 后 concat |
| compressor 独立权重（非 mean pooling） | `repos/vllm vllm/models/deepseek_v4/compressor.py`（fused_wkv_wgate [kv,score] + CompressorStateCache） | nano：σ(gate)⊙value 块内求和 + RMSNorm，块内顺序无关 |
| K̃ = [ori ‖ top-k] 单次 softmax | 笔记 §「两副面孔」：两次 softmax 相加是错的 | S4 的 LSE 分块参考 = flash decoding 重缩放 |
| 压缩条目 RoPE 位置 | V4：RMSNorm+RoPE 后写缓存 | nano 用块尾位置 4b+3 |
| CSA2 跨层分摊（Full/Reindex/Reuse + 候选池） | V4.1 报告 2.3 节（笔记 swa_csa_mechanism.md L173-185；deepseek_v41_flash.md）；候选池 16,384 | nano：2 层手工接线，pool=topk×4=64，保机制不保规模（v2 纳入） |
| **不做**（future work） | C128A 档（nano ctx 下 ≤8 块退化，机制被 S3 自然截断覆盖）、FP4 量化（需 C1 dtype 演进，无归属 Topic）、MLA 底座叠加（正交轴已由 T1b 通道维 / T1c 位置时间维分开演示，无归属 Topic） | 「单层 CSA 是 PLAN 范围」论断已撤回（2026-10-03 裁决） |

**与 V4 的有意偏差清单**：① GQA 底座非 MLA latent；② indexer 复用压缩条目 K 打分（免独立 index 缓存池）；③ 无状态缓存 CompressorStateCache（块满即算）；④ 压缩有损性不量化（fp32）。
